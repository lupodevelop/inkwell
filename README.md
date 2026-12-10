<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/inkwell-dark.svg">
    <img src="assets/logo/inkwell-light.svg" alt="Inkwell logo" width="160">
  </picture>
</p>

<h1 align="center">Inkwell</h1>

<p align="center">
  Run Mixture-of-Experts models that do not fit in memory, on a laptop.
</p>

Inkwell is an LLM inference engine in Rust. It keeps only the always-used
weights in memory and streams the routed experts from disk, token by token,
through a RAM cache and a GPU cache. Quantized weights stay quantized all
the way to the GPU kernels.

## Models

Measured on an M1 Pro with 16 GB of RAM, greedy decoding:

| Model | Parameters | File on disk | In memory | Decode |
| --- | --- | --- | --- | --- |
| [Inkling-Small](https://huggingface.co/unsloth/Inkling-Small-GGUF) | 276B | 74.8 GB (`UD-IQ1_S`) | ~5 GB | ~4 tok/s |
| [North-Mini-Code-1.0](https://huggingface.co/unsloth/North-Mini-Code-1.0-GGUF) | 30B, 3B active | 9.78 GB (`UD-IQ2_XXS`) | ~1.5 GB plus caches | ~14 tok/s |

Inkling-Small is almost five times the size of the machine's RAM: 70.6 GB
of its experts stay on disk until a token selects them.

## Quick start

Requires macOS on Apple Silicon, Rust 1.86 or later, and the model on the
internal SSD.

```sh
scripts/fetch-inkling.sh                  # Inkling-Small, ~75 GB
scripts/download-model.sh north-mini      # North-Mini, ~9.8 GB
cargo run --release -p inkwell-cli
```

This opens a chat REPL. `/model inkling` or `/model northmini` switches
model, `/help` lists the commands. An OpenAI-compatible HTTP server is also
included.

## Documentation

- [Usage](docs/usage.md): REPL, HTTP server, configuration
- [Architecture](docs/architecture.md): crates, traits, how a token is computed
- [Performance](docs/performance.md): what limits speed, tuning, measuring
- [Quantization](docs/quantization.md): supported formats
- [Adding a model](docs/adding-a-model.md) · [Adding a backend](docs/adding-a-backend.md)
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## Status

Metal on Apple Silicon is the supported backend. A CPU backend serves as the
correctness reference. The CUDA backend is experimental: it runs Inkling-Small
with fused quantized GEMV kernels, but its output has not yet been checked
against Metal. The ROCm backend is started but cannot run a model yet.

## License

Apache 2.0, see [LICENSE](LICENSE). Some Metal kernels follow the structure
of llama.cpp's (MIT); the attribution is in the source.
