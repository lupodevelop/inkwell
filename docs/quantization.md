# Quantization

Inkwell reads quantized GGUF files and does not quantize models itself.
Where a backend has a fused kernel for a format, the weights are never
dequantized on the CPU: the raw blocks are registered for the GPU and
decoded inside the dot product.

This matters most for streamed experts. An `f32` expert is about 13 times
the bytes of an `IQ2_XXS` one, and those bytes cross disk, RAM and GPU
every time a token selects it.

## Supported formats

| Format | Bits/weight | CPU dequantization | Fused Metal kernel |
| --- | --- | --- | --- |
| `F32`, `F16` | 32, 16 | yes | n/a |
| `Q8_0` | 8.50 | yes | yes |
| `Q6_K` | 6.56 | yes | yes |
| `Q5_K` | 5.50 | yes | yes |
| `Q4_K` | 4.50 | yes | yes |
| `Q3_K` | 3.44 | yes | yes |
| `Q2_K` | 2.63 | yes | yes |
| `IQ4_XS` | 4.25 | yes | yes |
| `IQ3_XXS` | 3.06 | yes | yes |
| `IQ2_S` | 2.50 | yes | yes |
| `IQ2_XXS` | 2.06 | yes | yes |
| `IQ1_S` | 1.56 | yes | yes |

Any other GGML type is parsed from the header but cannot be loaded.

A format with CPU dequantization but no fused kernel on the active backend
still runs: `upload_quantized` dequantizes on the CPU and uploads `f32`.
The result is the same, but the GPU then reads 4 to 20 times more bytes
than with the quantized blocks, so expect such layers to dominate decode
time.

## Choosing a file

Routed experts make up most of an MoE file and each one matters less than
attention or the embeddings. The usual recipe quantizes routed experts
hard and keeps everything else at higher precision. Unsloth's dynamic
(`UD-*`) GGUF files follow this pattern, and both supported models use
them:

| Model | File | Routed experts | Rest |
| --- | --- | --- | --- |
| North-Mini-Code-1.0 | `UD-IQ2_XXS`, 9.78 GB | `IQ2_XXS` gate/up, `IQ3_XXS` down; two layers `IQ2_S`/`IQ4_XS` | `Q4_K` and up |
| Inkling-Small | `UD-IQ1_S`, 74.8 GB | mostly `IQ1_S` | higher precision |

To check a file before downloading it, `inkwell_gguf::check_ds4_recipe`
classifies tensors by role (routed gate/up, routed down, everything else)
and lists where the file departs from that pattern. It needs only the
header.

## Measuring quantization error

`inkwell_gguf::quant_metrics` compares a dequantized tensor with a
reference. It reports relative L2 error and cosine similarity, for the
whole tensor (`QuantReport::measure`) and per row
(`RowErrorSummary::from_rows`). Use it to decide whether a more aggressive
format is acceptable before you requantize a whole model.

Produce candidate files with llama.cpp's `llama-quantize`, with an
importance matrix, then measure them here.

## Adding a format

No model crate is involved.

1. **CPU dequantization.** Add a function and a match arm in
   `crates/inkwell-gguf/src/dequant.rs`. Port the block layout from GGML's
   `dequantize_row_*` for that type: the GGUF spec alone does not define
   it. Test it against values computed by hand or by GGML.
2. **Fused kernel (optional).** For Metal: a `.metal` shader in
   `crates/inkwell-backend-metal/src/`, plus the format in
   `upload_quantized`, `quantized_n` and the `matvec`/`matmul` dispatch.
   Test the kernel against the CPU dequantization of the same bytes.
