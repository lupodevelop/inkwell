#!/usr/bin/env python3
"""Generate a tiny Inkling snapshot (config.json + model.safetensors) that
`references/colibri/c/inkling.c` can load, WITHOUT HF transformers.

Why not tools/make_tiny_inkling.py: that script needs
`transformers.InklingForCausalLM`, which does not exist in transformers 5.5.0
(the newest release available here). inkling.c only needs a safetensors
snapshot + config.json, so we build one directly with deterministic
pseudo-random weights.

Weights come from a fully specified PRNG so any language can regenerate the
exact same bytes:

    seed(name) = FNV-1a 64 over the UTF-8 tensor name
    splitmix64 stream from that seed
    u        = (x >> 32) / 2**32            in [0,1)
    value    = (u - 0.5) * SCALE            SCALE = 0.5   (generic weights)
    value    = 1.0 + (u - 0.5) * 0.5        (RMSNorm gain vectors)
    then rounded to float32.

Usage: python3 make_tiny_inkling_snapshot.py <outdir>
"""
import json
import struct
import sys

MASK = (1 << 64) - 1


def fnv1a64(s: str) -> int:
    h = 0xCBF29CE484222325
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 0x100000001B3) & MASK
    return h


class SplitMix64:
    def __init__(self, seed: int):
        self.s = seed & MASK

    def next_u64(self) -> int:
        self.s = (self.s + 0x9E3779B97F4A7C15) & MASK
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return (z ^ (z >> 31)) & MASK


def gen(name: str, n: int, norm: bool) -> list:
    r = SplitMix64(fnv1a64(name))
    out = []
    for _ in range(n):
        u = (r.next_u64() >> 32) / 4294967296.0
        v = (1.0 + (u - 0.5) * 0.5) if norm else ((u - 0.5) * 0.5)
        # round-trip through float32 so the file and any re-derivation agree
        out.append(struct.unpack("<f", struct.pack("<f", v))[0])
    return out


# ---------------- tiny config ----------------
D = 16
L = 4
VOCAB = 32
UNPAD = 30
H = 2          # global-layer attention heads
KV = 1         # global-layer KV heads   -> GQA group 2
HD = 8
SWA_H = 2      # sliding-layer attention heads
SWA_KV = 2     # sliding-layer KV heads  -> GQA group 1
SWA_HD = 8
WINDOW = 4     # == rel_extent on sliding layers
D_REL = 4
REL_EXTENT = 8  # global layers
CONV_K = 4
E = 4
TOPK = 2
NS = 1
MOE_I = 8
DENSE_I = 12
LOCAL = [0, 1, 3]      # layer 2 is the global layer
DENSE_IDX = 2          # layers 0,1 dense; 2,3 sparse

CFG = {
    "model_type": "inkling",
    "hidden_size": D,
    "num_hidden_layers": L,
    "vocab_size": VOCAB,
    "unpadded_vocab_size": UNPAD,
    "num_attention_heads": H,
    "num_key_value_heads": KV,
    "head_dim": HD,
    "swa_num_attention_heads": SWA_H,
    "swa_num_key_value_heads": SWA_KV,
    "swa_head_dim": SWA_HD,
    "sliding_window_size": WINDOW,
    "d_rel": D_REL,
    "rel_extent": REL_EXTENT,
    "log_scaling_n_floor": 4,
    "log_scaling_alpha": 0.1,
    "sconv_kernel_size": CONV_K,
    "n_routed_experts": E,
    "num_experts_per_tok": TOPK,
    "n_shared_experts": NS,
    "intermediate_size": DENSE_I,
    "moe_intermediate_size": MOE_I,
    "rms_norm_eps": 1e-6,
    "route_scale": 2.0,
    "logits_mup_width_multiplier": 4.0,
    "local_layer_ids": LOCAL,
    "dense_mlp_idx": DENSE_IDX,
    "eos_token_id": None,
}


def is_local(i):
    return i in LOCAL


def is_sparse(i):
    return i >= DENSE_IDX


def build():
    T = []          # (name, shape, norm_flag, explicit_values_or_None)

    def add(name, shape, norm=False, vals=None):
        T.append((name, shape, norm, vals))

    add("model.embed_tokens.weight", [VOCAB, D])
    add("model.embed_norm.weight", [D], norm=True)
    add("model.norm.weight", [D], norm=True)
    add("lm_head.weight", [VOCAB, D])

    for i in range(L):
        p = f"model.layers.{i}."
        h = SWA_H if is_local(i) else H
        kv = SWA_KV if is_local(i) else KV
        hd = SWA_HD if is_local(i) else HD
        ext = WINDOW if is_local(i) else REL_EXTENT
        qdim, kvdim = h * hd, kv * hd

        add(p + "input_layernorm.weight", [D], norm=True)
        add(p + "post_attention_layernorm.weight", [D], norm=True)
        add(p + "self_attn.q_proj.weight", [qdim, D])
        add(p + "self_attn.k_proj.weight", [kvdim, D])
        add(p + "self_attn.v_proj.weight", [kvdim, D])
        add(p + "self_attn.r_proj.weight", [h * D_REL, D])
        add(p + "self_attn.o_proj.weight", [D, qdim])
        add(p + "self_attn.q_norm.weight", [hd], norm=True)
        add(p + "self_attn.k_norm.weight", [hd], norm=True)
        add(p + "self_attn.rel_logits_proj.proj", [D_REL, ext])
        add(p + "self_attn.k_sconv.conv1d.weight", [kvdim, CONV_K])
        add(p + "self_attn.v_sconv.conv1d.weight", [kvdim, CONV_K])
        add(p + "attn_sconv.conv1d.weight", [D, CONV_K])
        add(p + "mlp_sconv.conv1d.weight", [D, CONV_K])

        if not is_sparse(i):
            add(p + "mlp.gate_proj.weight", [DENSE_I, D])
            add(p + "mlp.up_proj.weight", [DENSE_I, D])
            add(p + "mlp.down_proj.weight", [D, DENSE_I])
            add(p + "mlp.global_scale", [1], vals=[1.25])
        else:
            add(p + "mlp.gate.weight", [E + NS, D])
            add(p + "mlp.gate.e_score_correction_bias", [E])
            add(p + "mlp.gate.global_scale", [1], vals=[0.75])
            add(p + "mlp.shared_experts.gate_proj", [NS * MOE_I, D])
            add(p + "mlp.shared_experts.up_proj", [NS * MOE_I, D])
            add(p + "mlp.shared_experts.down_proj", [NS * D, MOE_I])
            add(p + "mlp.experts.gate_up_proj", [E, 2 * MOE_I, D])
            add(p + "mlp.experts.down_proj", [E, D, MOE_I])
    return T


def write_safetensors(path, tensors):
    header, blobs, off = {}, [], 0
    for name, shape, norm, vals in tensors:
        n = 1
        for d in shape:
            n *= d
        v = vals if vals is not None else gen(name, n, norm)
        assert len(v) == n, name
        blob = struct.pack("<%df" % n, *v)
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [off, off + len(blob)],
        }
        blobs.append(blob)
        off += len(blob)
    hj = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hj)) % 8
    hj += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)


def main():
    out = sys.argv[1]
    import os
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/config.json", "w") as f:
        json.dump(CFG, f, indent=2)
    tensors = build()
    write_safetensors(f"{out}/model.safetensors", tensors)
    total = sum(
        __import__("functools").reduce(lambda a, b: a * b, s, 1) for _, s, _, _ in tensors
    )
    print(f"wrote {out}: {len(tensors)} tensors, {total} f32 params")

    # reference driver file for inkling.c's ref mode
    prompt = [3, 17, 5, 29, 11, 0]
    ngen = 3
    ref = {"prompt_ids": prompt, "full_ids": prompt + [0] * ngen}
    with open(f"{out}/ref_inkling.json", "w") as f:
        json.dump(ref, f)


if __name__ == "__main__":
    main()
