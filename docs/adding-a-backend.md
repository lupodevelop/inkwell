# Adding a backend

A backend is one crate, `inkwell-backend-<name>`, that implements
`ComputeBackend` from `inkwell-core`. It knows nothing about models. Read
the trait section of [Architecture](architecture.md) first.

## Status of the existing backends

| Backend | State |
| --- | --- |
| `inkwell-backend-metal` | Complete. The reference for a full backend. |
| `inkwell-backend-cpu` | Dense `f32`, no `unsafe`. The correctness reference for every other backend. |
| `inkwell-backend-cuda` | Started: dense `f32` GEMV through NVRTC. Cannot run a model. |
| `inkwell-backend-rocm` | Placeholder: every method returns `Unavailable`. |

CUDA and ROCm stay in the workspace and must keep compiling. They show
when a trait change only makes sense for Metal.

## Steps

Each step leaves a backend that is correct. Later steps make it fast
enough to use.

1. **Required methods.** `name`, `upload`, `matvec`,
   `align_requirements`. Test `matvec` against `inkwell-backend-cpu` on
   the same inputs. With these four, every method with a fallback default
   works, slowly.
2. **Quantized upload.** Override `upload_quantized` so it keeps the raw
   quantized bytes on the device, and add fused dequantize-and-multiply
   kernels for the formats your target files use (see
   [Quantization](quantization.md)). Without this, every quantized
   weight is expanded to `f32` on the CPU.
3. **Fused MoE.** Override `moe_experts_fused_weighted`: gate and up
   projections, SwiGLU, down projection and the weighted sum for all
   selected experts, in one submission. This is most of the decode time.
4. **Device KV cache and attention.** Override `alloc_kv_cache_device`,
   `kv_cache_append_device`, `free_kv_cache_device` and
   `attention_block_device_cached`. Without them the KV cache stays on the
   host and attention runs through the fallback path.
5. **Asynchronous submission.** Override the `_begin`/`_finish` pairs
   (`attention_block_device_cached_begin`,
   `moe_experts_fused_weighted_begin`) so the model can route and read
   experts from disk while the device works.

## Rules

- Weights are `[N, K]` row-major. Do not change the layout inside the
  backend in a way callers can see.
- For an optional fused method, return `Ok(None)` when the backend cannot
  handle that input, for example an unsupported format. Return `Err` only
  for a malformed call. Models fall back on `None` and stop on `Err`.
- For a device-resident method you do not implement, keep the default
  `Err(BackendError::Unavailable)`.
- Every override must produce the same result as the CPU reference,
  within floating-point tolerance. Test each one against
  `inkwell-backend-cpu` on the same bytes.
- Do not run GPU tests in parallel. Use `--test-threads=1`.
