# Adding a model

A model is one crate, `inkwell-model-<name>`, plus a few lines in
`inkwell-cli`. No other crate changes.

Read [Architecture](architecture.md) first. Two crates serve as examples:

- `inkwell-model-northmini` is the conventional case: RoPE, grouped-query
  attention, sliding window, top-k routing. Start from this one.
- `inkwell-model-inkling` shows what a model that breaks the conventions
  needs: no RoPE, short convolutions, a biased router, shared experts kept
  resident.

The forward pass is not shared yet. A new model writes its own layer loop,
attention block and logits, calling `ComputeBackend` methods directly.
Copying North-Mini's and changing what differs is the practical route.

## Crate layout

North-Mini splits its crate like this. Following the same split keeps
reviews simple:

| File | Contents |
| --- | --- |
| `lib.rs` | config struct, `ModelArchitecture` impl, tensor bucketing |
| `weights.rs` | loaders for attention, router and embedding weights |
| `routing.rs` | the routing function |
| `attention.rs` | the attention block |
| `ffn.rs` | MoE forward: resolve experts, run the fused expert call |
| `forward.rs` | layer loop and logits |
| `chat_template.rs` | the chat template |

Dependencies: `inkwell-core` and `inkwell-gguf`, plus
`inkwell-tokenizer-bpe` for a BPE tokenizer and `inkwell-chat` for a chat
template.

## 1. Read the config from the GGUF header

Implement `ModelArchitecture::from_gguf`. Read every hyperparameter from the
header, under the architecture prefix (for example `cohere2moe.block_count`).
Do not copy values from the model card.

Fail with `ModelError::MissingMetadata` when a required key is missing.
Never fall back to a guessed default without a comment saying which file
the constant comes from and why the key is absent.

Keys you will usually need: `block_count`, `embedding_length`,
`expert_count`, `expert_used_count`, `expert_feed_forward_length`,
`attention.head_count`, `attention.head_count_kv`, `attention.key_length`,
`attention.layer_norm_rms_epsilon`, and the RoPE keys if the model uses
RoPE.

## 2. Sort tensors into resident and streamed

Parse the layer index from the `blk.N.` prefix once, at load time. Put
every tensor whose name contains `_exps.` into the per-layer expert list
returned by `expert_tensors(layer)`. Everything else goes into
`dense_tensors()`.

Shared experts in llama.cpp naming are `ffn_*_shexp.weight`. They do not
match `_exps.`, so they stay resident. That is the right default: a shared
expert runs on every token.

## 3. Load the resident weights

Three classes of weight, three treatments:

- **Attention projections.** Upload the raw quantized bytes with
  `ComputeBackend::upload_quantized` and keep the `DeviceHandle`. Norm
  weights stay as `f32` on the host.
- **Router.** Dequantize to `f32` on the host. The router runs on the CPU.
- **Embedding and output projection.** Keep the embedding table quantized
  and dequantize one row per token. Upload the output projection
  quantized, so the fused kernel reads it without an `f32` copy.

## 4. Stream the experts

Do not load experts up front. For each layer, after routing:

1. Look up each selected expert in `ExpertGpuCache`.
2. Read the misses together with `ByteQuotaCache`. The reads run in
   parallel.
3. Upload each miss with `upload_quantized` and insert it into the GPU
   cache. Uploads run one at a time: backend calls are not thread-safe.
4. Call `moe_experts_fused_weighted` with the handles and the routing
   weights.

The cache key is `(tensor name, expert index)`. Use the tensor's GGUF name
as it is.

## 5. Write the forward pass

Call backend methods in order, preferring fused ones and falling back:

```rust
match backend.attention_block_device_cached(/* … */)? {
    Some(out) => out,
    None => {
        // backend cannot fuse this block: use the separate calls
    }
}
```

`Ok(None)` means the backend does not support this operation, so take
the fallback. `Err` means the call was wrong: return it. Never treat an
error as "unsupported".

Keep the KV cache on the device when the backend supports it
(`alloc_kv_cache_device`), and fall back to `KvCache` from `inkwell-core`
when it returns `BackendError::Unavailable`.

## 6. Add the chat template

Implement `inkwell_chat::ChatTemplate`:

```rust
fn wrap_turn(&self, history: &[Turn], user_message: &str) -> String;
fn stop_strings(&self) -> &[&str];
```

Translate the GGUF's `tokenizer.chat_template` by hand. Inkwell does not
include a template engine.

## 7. Wire it into the CLI

In `crates/inkwell-cli`:

- `Cargo.toml`: add the crate as an optional dependency, a
  `model-<name>` feature, and add that feature to `models-all`.
- `src/command.rs`: add a `ModelKind` variant and its label, so `/model`,
  `/save` and `/sessions` know it.
- `src/<name>.rs`: the session (load, prefill, decode, stats). Use
  `northmini.rs` or `inkling.rs` as a template.
- `src/main.rs`: add the load arm for the new `ModelKind`.

## Verify before you measure

1. **Reference output.** Compare the top logits for a fixed prompt with
   llama.cpp on the same GGUF file. North-Mini's
   `generates_one_real_token_from_real_text` test does this.
2. **Small oracle.** If the real file is large, generate a tiny GGUF with
   the same architecture and compare against reference vectors. Inkling
   does this in `src/tiny.rs` and `tests/tiny_oracle.rs`, so its forward
   pass is tested without the 75 GB file.
3. **Bit-exact under optimization.** Any later speed change must leave
   these outputs identical.
4. **GPU suite.** Run `scripts/metal-suite.sh`. It runs the ignored Metal
   tests one at a time. Never run GPU tests in parallel.

Tests that need a real model file are `#[ignore]` and expect the file under
`models/`.
