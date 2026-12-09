# Usage

## Models

| Model | File | Download |
| --- | --- | --- |
| Inkling-Small | `UD-IQ1_S`, 74.8 GB in three shards | `scripts/fetch-inkling.sh` |
| North-Mini-Code-1.0 | `UD-IQ2_XXS`, 9.78 GB | `scripts/download-model.sh north-mini` |

Both scripts save into `models/`. `fetch-inkling.sh` resumes an interrupted
download and verifies each shard with SHA-256. `download-model.sh` needs the
Hugging Face CLI (`hf`).

Keep the files on the internal SSD. Experts are read from disk on every
token, and an external drive is too slow.

## The REPL

```sh
cargo run --release -p inkwell-cli
```

Both models are built in, and `/model` switches between them. To build only
one:

```sh
cargo run --release -p inkwell-cli --no-default-features --features model-inkling
cargo run --release -p inkwell-cli --no-default-features --features model-northmini
```

### Commands

| Command | Effect |
| --- | --- |
| `/model inkling` \| `northmini` | Load a model. The previous one is unloaded first, and RSS is printed before and after |
| `/tokens N` \| `off` | Limit new tokens per reply (default: no limit) |
| `/save <name>` | Save the session to `sessions/<model>-<name>.iws` |
| `/load <name>` | Resume a saved session. Inkling resumes without prefilling again: the file holds the KV cache, the short-convolution state and the position. North-Mini prefills the history again |
| `/sessions` | List saved sessions |
| `/stats` | Print the last reply's statistics again |
| `/clear` | Reset the conversation and the KV cache |
| `/help`, `/quit` | Help, and exit (`exit` and Ctrl-D also exit) |

Type `/` at the start of a line for a completion menu; Tab cycles through
it, and arguments, including saved session names, complete too. History is
kept in `$HOME/.inkwell/history` (Ctrl-R searches it). Ctrl-C stops the
current reply without exiting.

After each reply the REPL prints one line of statistics:

```
⏱ prefill 12 tok / 3.9s (3.08 tok/s) · decode 40 tok / 17.8s (2.25 tok/s) · pos 52/4096 · RSS 5.42 GB (peak 5.61)
```

`INKWELL_NO_SPLASH=1` or `NO_COLOR` turn off the start-up banner. When
stdin is not a terminal, the banner is a single line.

## HTTP server

An OpenAI-compatible chat endpoint, with and without streaming:

```sh
cargo run --release -p inkwell-cli --no-default-features \
  --features model-northmini --bin inkwell-server
```

```sh
curl http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

Limits:

- North-Mini only, macOS only.
- One request at a time. The server owns a single session and its KV
  cache, so concurrent clients are not supported.
- Only the latest `user` message is used. Earlier messages sent by the
  client are ignored; the server keeps its own history.
- No authentication. It listens on `127.0.0.1` by default. Change
  `INKWELL_SERVER_HOST` only on a network you trust.

## Configuration

All settings are optional environment variables.

| Variable | Default | Effect |
| --- | --- | --- |
| `INKWELL_INKLING_GGUF` | `models/UD-IQ1_S/…-00001-of-00003.gguf` | Inkling, first shard |
| `INKWELL_GGUF_PATH` | `models/North-Mini-…gguf` | North-Mini model file |
| `INKWELL_INKLING_CACHE_BYTES` | adaptive, at most 4 GiB | Inkling expert cache |
| `INKWELL_EXPERT_CACHE_BYTES` | `min(RAM/4, 4 GiB)` | North-Mini disk-to-RAM expert cache |
| `INKWELL_GPU_CACHE_BYTES` | `min(RAM×15%, 2560 MiB)` | North-Mini RAM-to-GPU expert cache |
| `INKWELL_PREFETCH_THREADS` | `min(cores, 4)` | Inkling prefetch reader threads |
| `INKWELL_EXPERT_PREFETCH` | on | `0` turns Inkling prefetch off |
| `INKWELL_CB_SPIN_US` | `1500` | How long the CPU spins before blocking on the GPU; `0` always blocks |
| `INKWELL_LCPP_KERNELS` | on | `0` uses the older Metal kernels |
| `INKWELL_SESSIONS_DIR` | `sessions` | Where `/save` writes |
| `INKWELL_SERVER_HOST` | `127.0.0.1` | HTTP server address |
| `INKWELL_SERVER_PORT` | `8787` | HTTP server port |
| `INKWELL_ATTRIB` | off | Print a per-stage breakdown of decode time |

[Performance](performance.md) explains how the cache budgets and the spin
setting affect speed.

## Known limits

- Decoding is greedy only.
- Inkling's tokenizer declares a pre-tokenizer (`inkling`) that neither
  Inkwell nor llama.cpp knows, so Inkwell uses the GPT-2 byte-level rules.
  Prose is unaffected; digits and unusual spacing may be split differently
  from the reference.
- CUDA and ROCm cannot run a model yet. See
  [Adding a backend](adding-a-backend.md).
