# Architecture

Inkwell runs Mixture-of-Experts models whose weights do not fit in memory.
The always-needed weights (attention, embeddings, shared experts, dense
blocks) stay resident. The routed experts stay on disk and are read for the
tokens that select them.

This page explains how the crates fit together, what each trait promises,
and what happens to one token.

## Crates

```
                  inkwell-cli  (REPL, HTTP server)
                      │
        ┌─────────────┴──────────────┐
  inkwell-model-*               inkwell-chat
  (one crate per model)         (session, history, templates)
        │
        ├── inkwell-core      traits, KV cache, expert GPU cache, shared math
        ├── inkwell-gguf      GGUF parsing, dequantization, disk-to-RAM cache
        └── inkwell-tokenizer-bpe
                      │
  inkwell-backend-{metal,cpu,cuda,rocm}  implement ComputeBackend
  inkwell-bytes                          page-aligned buffers for zero-copy upload
  inkwell-telemetry                      counters and per-span timing
```

A model crate never depends on a backend crate, and a backend crate never
depends on a model crate. They meet only through the traits in
`inkwell-core`, and the CLI picks one of each.

## The two traits

### `ModelArchitecture`

Describes a model. It has seven required methods and no defaults:

| Method | Returns |
| --- | --- |
| `from_gguf(&GgufFile)` | the model, built from the GGUF header |
| `num_layers()` | layer count |
| `dense_tensors()` | tensors that are always resident |
| `expert_tensors(layer)` | per-expert tensors of one layer |
| `num_experts_per_layer()` | routed expert count |
| `active_experts_per_token()` | `(routed, shared)` experts used per token |
| `route(hidden_state, layer)` | a `RoutingDecision`: expert ids and weights |

The trait describes a model, it does not run one. The forward pass (layer
loop, attention, weight loading, logits) lives in each model crate and
calls `ComputeBackend` directly. `Engine` in `inkwell-core` only pairs a
model with a backend today. Moving the decode loop into it is open work.

### `ComputeBackend`

Executes tensor math on one device. Four methods are required: `name`,
`upload`, `matvec` and `align_requirements`. The base contract is:

```rust
fn upload(&mut self, weights: &[f32]) -> Result<DeviceHandle, BackendError>;
fn matvec(&self, weights: DeviceHandle, input: &[f32]) -> Result<Vec<f32>, BackendError>;
```

Weights are always `[N, K]` row-major, and `matvec` returns
`y[n] = dot(input, row n)`. Every backend agrees on this layout, which is
what makes them interchangeable.

The other methods have defaults of three kinds. Know which kind you are
calling:

| Kind of default | Examples | Meaning |
| --- | --- | --- |
| Correct fallback | `matmul`, `matvec_multi`, `upload_quantized`, `qkv_with_rope`, `causal_self_attention_int8kv` | Built from the required methods. Slower, same result. |
| Optional fusion | `moe_experts_fused_weighted`, `attention_block_device_cached`, `moe_routed_batch` | Returns `Ok(None)`: the backend cannot do it, so the caller takes another path. `Err` always means a malformed call. |
| Device-resident state | `alloc_kv_cache_device`, `matmul_device`, `read_activation` | Returns `Err(BackendError::Unavailable)`. The caller must not use the device-resident path on this backend. |

A backend that implements only the four required methods is correct but
cannot run the streaming decode path at useful speed. See
[Adding a backend](adding-a-backend.md).

## One decoded token

The shape is the same for every model. The details (normalization, routing
function, shared experts, short convolutions) belong to the model crate.

```
token id
  │
  ├─ embed: dequantize one row of the embedding table
  │
  ├─ for each layer:
  │    ├─ norm
  │    ├─ attention ─────────────► GPU, committed without waiting
  │    │    QKV, positional encoding, KV append, causal attention, O-projection
  │    ├─ route (CPU)            ─┐
  │    ├─ resolve experts         │ runs while attention executes on the GPU
  │    │    GPU cache → RAM cache → disk
  │    ├─ fused MoE ─────────────►│ GPU: gate/up, SwiGLU, down, weighted sum
  │    └─ residual sum
  │
  └─ logits: norm, output projection (quantized), sampling
```

Attention is committed asynchronously when the model allows it. In
North-Mini the router and the MoE read the hidden state from before
attention, so attention output is needed only at the residual sum. Routing
and disk reads then overlap with GPU work.

The two models differ in:

| | North-Mini-Code-1.0 | Inkling-Small |
| --- | --- | --- |
| Positional encoding | RoPE, per-layer sliding window | none: relative attention bias |
| Attention | grouped-query | per-head QK-norm |
| Other mixing | none | short convolution layers |
| Router | sigmoid, top-k | sigmoid with selection bias, top-k |
| Shared experts | none | resident, never streamed |

## Streaming experts

Routed experts move through two caches. Both use the key
`(tensor name, expert index)`, which carries nothing model-specific, so
every model crate shares them.

**`ByteQuotaCache`** (`inkwell-gguf`) holds raw quantized bytes, disk to
RAM. Misses in one batch are read in parallel with positioned reads on one
shared file descriptor. Reader threads only fill buffers. Every cache
change and every upload happens on the decode thread. Eviction takes the
coldest entry from an ordered set, so it costs `O(log n)` and is
deterministic.

**`ExpertGpuCache`** (`inkwell-core`) holds registered device buffers, RAM
to GPU. Eviction ranks by a decaying count of how often an expert was
*selected*, including misses. Ranking by hits would punish an expert that
is selected often but evicted before its second hit. A model can mark keys
as resident with `mark_resident`, and those keys are never evicted.
`residency_view` gives worker threads a read-only answer to "is this expert
already on the GPU?", which a prefetcher needs.

Both caches are budgeted in bytes, not entries, because expert sizes differ
across formats. Budgets come from physical RAM. In the North-Mini session a watcher
also shrinks them at run time under memory pressure. See [Performance](performance.md) for the defaults and the
variables that override them.

## Quantized weights stay quantized

`inkwell-gguf` reads expert slices as raw quantized blocks. On a backend
with a fused kernel for that format, `upload_quantized` registers the
bytes for the GPU without a copy, and the kernel decodes the blocks inside
the dot product. The default implementation dequantizes on the CPU and
uploads `f32`, so formats without a kernel still work. See
[Quantization](quantization.md).

## Memory

`inkwell-bytes` provides page-aligned, page-sized buffers. Metal needs that
alignment to register memory without copying. `GpuBytesPool` reuses
buffers by exact length, because allocating them on every call is costly.

## Correctness

`inkwell-backend-cpu` is the reference. GPU kernels are tested against it
on the same inputs. Optimizations must keep the model output unchanged:
anything that changes generated tokens is rejected, whatever its speed.
