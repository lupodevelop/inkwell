# Inkling golden vectors (colibrì oracle)

Numeric fixtures captured by **executing** `references/colibri/c/inkling.c` — the
only existing implementation of the Inkling architecture — on a tiny synthetic
model. Our implementation of the relative-position mechanism, shortconv, the
sigmoid+bias router and the mup logit path must reproduce these numbers.

Nothing here was hand-computed. Every float came out of the reference binary.

## What generated them

| file | role |
|---|---|
| `make_tiny_inkling_snapshot.py` | builds the tiny snapshot (`config.json` + `model.safetensors`) the reference loads |
| `inkling-ink-dump.patch` | the exact `INK_DUMP=` instrumentation added to `references/colibri/c/inkling.c` |
| `tiny-config.json` | the config that script writes (copied here for reference) |
| `ref_inkling.json` | the driver file for the reference's ref mode (6 prompt ids + 3 generated slots) |
| `weights-digest.json` | per-tensor shape + sha256 of the little-endian f32 bytes + first 3 values |
| `golden-step0-prefill.jsonl` | every intermediate activation of the 6-token prefill |
| `golden-step1-decode.jsonl` | same for decode step 1 (position 6) |
| `golden-step2-decode.jsonl` | same for decode step 2 (position 7) |
| `golden-logits.json` | end-to-end summary: token ids in, argmax + full unpadded logits out, per step |

### Why not `references/colibri/c/tools/make_tiny_inkling.py`

That script needs `transformers.InklingForCausalLM`, which does **not** exist in
transformers 5.5.0 (`ImportError`), the newest release when the fixtures were made.
`inkling.c` only needs a safetensors snapshot plus a `config.json`, so
`make_tiny_inkling_snapshot.py` writes one directly with deterministic
pseudo-random weights. The oracle is still the reference binary — only the
weight *source* differs.

**Consequence, stated plainly:** these fixtures pin *colibrì's* semantics, not
HF-transformers ground truth. The upstream Stage-A flow cross-checks colibrì
against HF token-for-token; we cannot run that half. Open question **O9** (single
source) is therefore **not** closed by this work.

## Exact commands

```sh
# 1. build the reference (macOS ARM: zero build tweaks needed, clang + brew libomp)
cd references/colibri && make -C c inkling

# 2. apply the dump instrumentation (references/ is gitignored — patch freely)
cd c && patch -p0 < ../../../crates/inkwell-core/tests/fixtures/inkling/inkling-ink-dump.patch
make -C . inkling

# 3. build the tiny snapshot
python3 crates/inkwell-core/tests/fixtures/inkling/make_tiny_inkling_snapshot.py /tmp/tiny

# 4. run the oracle and capture the dump
#    OMP_NUM_THREADS=1 is REQUIRED: dvec() is called from inside an omp region
#    in attention(), so any other thread count interleaves the JSONL lines.
#    positional args: <cache cap> <bits> <ref.json>; bits=0 keeps experts f32-exact.
SNAP=/tmp/tiny USAGE_SAVE=0 PIN=off OMP_NUM_THREADS=1 INK_DUMP=/tmp/dump.jsonl \
  references/colibri/c/inkling 4 0 /tmp/tiny/ref_inkling.json
```

Verified reproducible: regenerating the snapshot yields a byte-identical
`model.safetensors` (sha256 `4c99ee34…e60c4`) and a byte-identical dump.

## The tiny model

Small, but every architectural branch fires.

```
hidden 16, layers 4, vocab 32 (unpadded 30), rms_norm_eps 1e-6
global layers  : heads 2, kv 1  (GQA group 2), head_dim 8, rel_extent 8
sliding layers : heads 2, kv 2  (GQA group 1), head_dim 8, window 4 = its rel_extent
d_rel 4, shortconv kernel 4
log_scaling_n_floor 4, log_scaling_alpha 0.1     -> tau != 1 fires on the global layer
experts 4, topk 2, shared 1, moe_inter 8, dense_inter 12
route_scale 2.0, mup 4.0
mlp.global_scale 1.25 (dense) / mlp.gate.global_scale 0.75 (MoE)  -> ffn_gscale exercised
local_layer_ids [0,1,3]   -> layer 2 is the GLOBAL layer
dense_mlp_idx 2           -> layers 0,1 dense MLP; layers 2,3 MoE
prompt ids [3,17,5,29,11,0], 3 greedy decode steps
```

Confirmed from the dump: `rl` is 4 wide on layers 0/1/3 and 8 wide on layer 2;
`tau` is exactly 1.0 everywhere except layer 2 where it takes
1.0/1.022314/1.040547/1.055962/1.069315; attention rows on layer 3 cap at 4
scores (window) while layer 2 grows to 6.

## Weights

Weights are not stored as a blob. They come from a fully specified PRNG so any
language can regenerate the exact same bytes:

```
seed(name) = FNV-1a-64 over the UTF-8 tensor name
splitmix64 stream from that seed
u     = (x >> 32) / 2**32                      in [0,1)
value = (u - 0.5) * 0.5                        generic weights
value = 1.0 + (u - 0.5) * 0.5                  RMSNorm gain vectors ("norm_gain": true)
stored as float32
```

`weights-digest.json` carries every tensor's shape, `norm_gain` flag, the sha256
of its little-endian f32 bytes, and its first three values — enough for a port to
verify its PRNG before it compares a single activation.

Weight matrices are row-major `[out, in]`; `out[o] = Σ_i x[i] * W[o*in + i]`.
`rel_logits_proj.proj` is `[d_rel, ext]` row-major, indexed `relp[d*ext + e]`.
Shortconv weights are `[channels, K]`, indexed `w[ch*K + j]`.

## What each record means

Every line of the `.jsonl` files is
`{"step": s, "layer": l, "tag": t, "i": idx, "v": [...]}`.
`step` counts calls into the reference's `step()` (0 = the 6-token prefill,
1 and 2 = single-token decodes). `layer` is `-1` for model-level tags.
For per-token tags `i` is the position within the call; for per-head attention
tags `i` is `h*S + s`.

| tag | layer | `i` | meaning |
|---|---|---|---|
| `token_ids` | -1 | 0 | the input ids of this step |
| `embed_raw` | -1 | s | embedding row, **before** `token_embd_norm` |
| `embed_out` | -1 | s | embedding row **after** `token_embd_norm` |
| `attn_norm` | L | s | pre-attention RMSNorm output |
| `q_proj`, `k_proj`, `v_proj` | L | s | raw Q/K/V projections, before any conv or norm |
| `r_proj` | L | s | the relative-position projection, `H*d_rel` wide, head-major |
| `k_sconv`, `v_sconv` | L | s | K/V **after** their shortconv, **before** QK-norm |
| `q_qknorm`, `k_qknorm` | L | s | Q/K after the per-head RMSNorm (what enters the cache) |
| `rl` | L | h*S+s | the mixed relative bias, one value per backward distance, `ext` wide |
| `tau` | L | h*S+s | the log-length scale for this query position (1 element) |
| `scores` | L | h*S+s | `tau * (q·k/hd + rl[dist])`, pre-softmax, oldest-in-window first |
| `attn_probs` | L | h*S+s | the same row after softmax |
| `attn_ctx` | L | s | the attention context, `H*hd` wide, before `o_proj` |
| `attn_oproj` | L | s | attention block output after `o_proj`, **before** `shortconv_attn` |
| `attn_sconv` | L | s | the same after `shortconv_attn`, still before the residual add |
| `x_after_attn` | L | s | residual stream after the attention add |
| `ffn_norm` | L | s | post-attention RMSNorm output (the FFN / router input) |
| `router_logits` | L | s | the full `E + n_shared` gate logits |
| `router_choice` | L | s | `sigmoid(logit[e]) + bias[e]` for the `E` routed experts — the top-k key |
| `router_idx` | L | s | the selected expert ids, in selection order |
| `router_w` | L | s | final combine weights, `topk + n_shared` wide, after joint normalization × route_scale × gscale |
| `moe_routed` | L | s | MoE output from the routed experts only, before the shared experts are added |
| `ffn_out` | L | s | FFN output (dense or MoE incl. shared), before `shortconv_mlp` |
| `mlp_sconv` | L | s | the same after `shortconv_mlp` |
| `x_after_ffn` | L | s | residual stream after the FFN add |
| `final_norm` | -1 | S-1 | last hidden after `output_norm` |
| `final_mup` | -1 | S-1 | the same divided by `logit_scale_denom` |
| `logits` | -1 | S-1 | logits sliced to the unpadded vocab (30) |

## Which open questions these can falsify


- **O3 — `attn_r` output ordering.** `r_proj` and the per-head `rl` are dumped
  separately, so a head-major (`r[h*d_rel + d]`) vs `d`-major (`r[d*H + h]`)
  slice produces different `rl` rows from the *same* recorded `r_proj` vector.
  Falsifiable with `r_proj` + `rl` alone; no need to run the full model.
- **O8 — `token_embd_norm` application.** `embed_raw` and `embed_out` are both
  recorded, pinning that the norm is applied to the embedding row before layer 0.
- **K/V conv-vs-norm ordering.** `k_proj` → `k_sconv` → `k_qknorm` are three
  separate records, so the conv-before-norm order is pinned per-step, and the
  decode-step files additionally pin the conv's carried state across calls.
- **O4 — `ffn_gscale`.** The dense and MoE global scales are set to 1.25 and 0.75
  here, so `ffn_out` / `router_w` change if the scale is dropped or misapplied.
  This settles *where* the scale multiplies, not what value the real GGUF holds.

**Not settled:** O9. One implementation, one oracle.
