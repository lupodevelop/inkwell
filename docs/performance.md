# Performance

How fast Inkwell decodes depends mostly on the disk, the RAM budget and
which layers have fused kernels. This page covers what limits speed, the
settings you can change, and how to measure a change correctly.

Current figures for both models are in the README. All numbers here come
from an M1 Pro with 16 GB.

## What limits decode speed

For each token and each MoE layer, the router picks a few experts. Experts
already on the GPU are free. The rest come from RAM, or from disk. Speed
therefore depends on:

- **The disk.** Misses are read on the critical path. Use the internal
  SSD: an external drive cannot keep up.
- **How many tokens reuse the same experts.** Short replies run mostly
  from cache. Long generation touches more distinct experts and runs
  slower.
- **GPU memory bandwidth.** Quantized kernels are bandwidth-bound. Every
  byte the GPU reads costs time, including bytes read by other work at the
  same time.

### Bigger caches are not faster

On Apple Silicon, RAM and GPU share one memory system. Larger caches raise
the hit rate but leave less bandwidth for the kernels. Every attempt to
trade memory for hit rate measured as no gain or a loss: a 6 GB RAM cache,
a 3.5 GB GPU cache, rebalancing the two, and speculative prefetch on
North-Mini. The defaults below are the measured best on 16 GB.

### Prefetch depends on the model

Inkling has a router-lookahead prefetcher: it predicts the next layer's
experts from the current hidden state and reads them ahead. It is on by
default for Inkling, where most experts come from disk. On North-Mini it
measured as a loss and is not used.

## Settings

All settings are environment variables. Defaults adapt to the machine.

| Variable | Default | Effect |
| --- | --- | --- |
| `INKWELL_EXPERT_CACHE_BYTES` | `min(RAM/4, 4 GiB)` | North-Mini disk-to-RAM expert cache |
| `INKWELL_GPU_CACHE_BYTES` | `min(RAM×15%, 2560 MiB)` | North-Mini RAM-to-GPU expert cache |
| `INKWELL_INKLING_CACHE_BYTES` | adaptive, at most 4 GiB | Inkling expert cache |
| `INKWELL_PREFETCH_THREADS` | `min(cores, 4)` | Inkling prefetch reader threads |
| `INKWELL_EXPERT_PREFETCH` | on | `0` turns Inkling prefetch off |
| `INKWELL_CB_SPIN_US` | `1500` | How long the CPU spins before it blocks on a GPU command buffer; `0` always blocks |
| `INKWELL_LCPP_KERNELS` | on | `0` uses the older Metal kernels instead of the llama.cpp-structured ones |
| `INKWELL_ATTRIB` | off | Prints a per-stage time breakdown of decode; no cost when off |

On a machine with less than 16 GB, lower the two North-Mini cache budgets
before anything else. On more RAM, raise them one at a time and measure:
the hit rate goes up, but per the section above that does not guarantee a
faster decode.

### Why the CPU spins

Blocking on every command buffer lets the CPU idle about a hundred times
per token, and macOS then lowers the clocks of the whole chip. Spinning up
to 1.5 ms before blocking keeps them up and is worth 18 to 38 percent of
decode speed. Set `INKWELL_CB_SPIN_US=0` if CPU power use matters more
than speed.

## Measuring

### Benchmarks

```sh
cargo run --release -p inkwell-model-northmini --example benchmark
scripts/decode-bench.sh <label>   # three rounds, saved to target/bench/
```

The benchmark runs several prompts of increasing length and prints prefill
and decode speed, RSS and cache statistics. It needs the North-Mini file
under `models/`.

`scripts/bench-guard.sh <command>` runs a command only when the machine is
not short of memory. `decode-bench.sh` uses it. Use it for any benchmark or
GPU test run, because swapping ruins the measurement and can reset the GPU.

### Rules for a fair comparison

- **Check the output first.** A change that alters the generated tokens is
  a different workload, and its timing means nothing. Compare top logits
  or tokens with a run before the change.
- **Interleave runs.** Run A, B, A, B, not A, A, A, B, B, B. The machine
  warms up over a series, and blocks of runs measure that drift instead of
  the change.
- **Discard the first round.** It runs cold.
- **Know the noise.** Disk read time varies by up to 29 percent between
  identical runs, while kernel time holds within 3 percent. End-to-end
  decode cannot show a change below about 10 percent. Measure smaller
  effects with the isolated diagnostics below.
- **Watch memory too.** Report peak RSS with every speed figure. A faster
  decode that uses more RAM is a regression in this project.

### Isolated diagnostics

```sh
cargo test --release -p inkwell-backend-metal diagnostic_ -- --ignored --nocapture --test-threads=1
```

These time single kernels and command buffers. Useful ones:

- `diagnostic_dispatch_marginal_cost`: the fixed cost of a command buffer
  and of each extra dispatch inside it. On M1 Pro the first dispatch costs
  about 180 µs and each further one about 4 µs, so merging small kernels
  into one buffer saves very little.
- `diagnostic_moe_gate_roofline`, `diagnostic_q5k_projection_roofline`:
  compare a kernel with a version that reads the same memory and does no
  arithmetic. The ratio says how much faster the kernel could get.
- `diagnostic_moe_fused_stage_breakdown`,
  `diagnostic_attention_stage_breakdown`: GPU time per stage.

A faster kernel is not a faster decode. Attention, for example, runs
asynchronously and is off the critical path: making it 22 percent faster
on the GPU changed decode speed by nothing. Confirm every kernel win end to
end.

### GPU traces

For a full timeline, record a Metal System Trace with Instruments:

```sh
cargo build --release -p inkwell-model-northmini --example benchmark
xcrun xctrace record --template 'Metal System Trace' \
  --launch -- target/release/examples/benchmark
```

Command buffers carry labels, so GPU time can be grouped by label. Labels
name the phase and attempt, for example `moe_fused#0`. Buffers committed
without waiting end in `-async`: on the decode thread that is attention.
