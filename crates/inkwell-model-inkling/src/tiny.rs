//! The tiny synthetic Inkling model the oracle was run on, emitted as a GGUF.
//!
//! Task I4's point: close the Inkling forward path end-to-end **without the
//! 75 GB file**. The golden vectors under
//! `crates/inkwell-core/tests/fixtures/inkling/` were produced by executing
//! `references/colibri/c/inkling.c` on a tiny HF-style safetensors snapshot
//! (`make_tiny_inkling_snapshot.py`). This module re-emits *the same model* —
//! same hyperparameters, same weights, bit for bit — in GGUF form, using the
//! real Inkling-Small tensor names and `inkling.*` metadata keys.
//!
//! Two things are load-bearing and easy to get wrong:
//!
//! 1. **The weights must match bit for bit.** They come from a fully specified
//!    PRNG — FNV-1a-64 of the *HF* tensor name seeding a splitmix64 stream —
//!    so the seed depends on the snapshot's naming, not GGUF's. Generating
//!    from the GGUF name would produce a valid model that the golden vectors
//!    say nothing about. [`verify_against_digest`] checks every tensor against
//!    the recorded `sha256` and first values and fails loudly on any mismatch.
//! 2. **Layout is a reinterpretation, not a transpose.** A GGUF weight tensor
//!    with shape `[in, out]` (`ne0` fastest) holds exactly the bytes an HF
//!    `[out, in]` row-major matrix does. Every mapping below is therefore a
//!    shape relabel with the data buffer passed through untouched — except the
//!    fused `mlp.experts.gate_up_proj`, which GGUF splits into separate
//!    `ffn_gate_exps` / `ffn_up_exps` tensors (gate rows first).
//!
//! Everything is `F32`: quantization is tested elsewhere, and a quantized
//! tiny model could not reproduce the oracle's exact numbers anyway.

use std::io::{self, Write};

use inkwell_gguf::{GgufValue, GgufWriter};

// ---------------------------------------------------------------------------
// The tiny config — mirrors `tests/fixtures/inkling/tiny-config.json` exactly.
// Chosen so every architectural branch fires.
// ---------------------------------------------------------------------------

/// Hidden size.
pub const D: usize = 16;
/// Layers.
pub const L: usize = 4;
/// Padded vocabulary.
pub const VOCAB: usize = 32;
/// Vocabulary the logits are sliced to (`inkling.unpadded_vocab_size`).
pub const UNPAD_VOCAB: usize = 30;
/// Attention heads on a *global* layer.
pub const H: usize = 2;
/// KV heads on a global layer — GQA group 2.
pub const KV: usize = 1;
/// Head width, both layer types.
pub const HD: usize = 8;
/// Attention heads on a *sliding-window* layer.
pub const SWA_H: usize = 2;
/// KV heads on a sliding layer — GQA group 1, deliberately different from
/// [`KV`] so a single-KV-count assumption fails here.
pub const SWA_KV: usize = 2;
/// Sliding window, which is also the sliding layers' relative-bias extent.
pub const WINDOW: usize = 4;
/// Relative-bias mixing width.
pub const D_REL: usize = 4;
/// Relative-bias extent on global layers.
pub const REL_EXTENT: usize = 8;
/// Shortconv kernel width.
pub const CONV_K: usize = 4;
/// Routed experts per `MoE` layer.
pub const E: usize = 4;
/// Routed experts activated per token.
pub const TOPK: usize = 2;
/// Always-on shared experts per `MoE` layer.
pub const NS: usize = 1;
/// Dense-MLP intermediate width.
pub const DENSE_I: usize = 12;
/// Expert intermediate width.
pub const MOE_I: usize = 8;
/// `RMSNorm` epsilon.
pub const EPS: f32 = 1e-6;
/// `expert_weights_scale` — the router's joint-normalization scale.
pub const ROUTE_SCALE: f32 = 2.0;
/// `logit_scale_denom` (colibrì's `mup`): the final hidden is divided by this.
pub const MUP: f32 = 4.0;
/// `log_scaling_n_floor`, small enough that `tau != 1` fires inside a
/// six-token prompt.
pub const LOG_FLOOR: u32 = 4;
/// `log_scaling_alpha`.
pub const LOG_ALPHA: f32 = 0.1;
/// Layers using the sliding window; layer 2 is the one *global* layer.
pub const LOCAL_LAYER_IDS: [usize; 3] = [0, 1, 3];
/// Layers below this index use a dense MLP; the rest are `MoE`.
pub const DENSE_MLP_IDX: usize = 2;
/// The oracle's prompt.
pub const PROMPT_IDS: [u32; 6] = [3, 17, 5, 29, 11, 0];

/// Whether layer `i` is a sliding-window layer.
#[must_use]
pub fn is_local(i: usize) -> bool {
    LOCAL_LAYER_IDS.contains(&i)
}

/// Whether layer `i` uses the `MoE` FFN rather than the dense MLP.
#[must_use]
pub fn is_sparse(i: usize) -> bool {
    i >= DENSE_MLP_IDX
}

// ---------------------------------------------------------------------------
// The PRNG, restated from the fixtures' README so any port can regenerate the
// exact same bytes.
// ---------------------------------------------------------------------------

fn fnv1a64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// `n` deterministic weights for the tensor named `name`.
///
/// `norm_gain` selects the RMSNorm-gain distribution (centred on 1.0) rather
/// than the generic one (centred on 0.0) — the flag the digest file records
/// per tensor.
#[must_use]
pub fn prng_values(name: &str, n: usize, norm_gain: bool) -> Vec<f32> {
    let mut r = SplitMix64(fnv1a64(name));
    (0..n)
        .map(|_| {
            #[allow(clippy::cast_precision_loss)] // deliberate: the spec is (x>>32)/2^32 in f64
            let u = (r.next_u64() >> 32) as f64 / 4_294_967_296.0;
            let v = if norm_gain {
                1.0 + (u - 0.5) * 0.5
            } else {
                (u - 0.5) * 0.5
            };
            #[allow(clippy::cast_possible_truncation)] // the spec stores f32
            let v = v as f32;
            v
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The 84 snapshot tensors, under their HF names (which are what the PRNG is
// seeded from, and what `weights-digest.json` is keyed by).
// ---------------------------------------------------------------------------

/// One tensor of the tiny snapshot, named and shaped as the HF/safetensors
/// file has it.
#[derive(Debug, Clone)]
pub struct HfTensor {
    pub name: String,
    /// HF shape, slowest dimension first (so a weight matrix is `[out, in]`).
    pub shape: Vec<usize>,
    pub norm_gain: bool,
    pub data: Vec<f32>,
}

fn hf(name: &str, shape: &[usize], norm_gain: bool) -> HfTensor {
    let n = shape.iter().product::<usize>();
    HfTensor {
        name: name.to_string(),
        shape: shape.to_vec(),
        norm_gain,
        data: prng_values(name, n, norm_gain),
    }
}

fn hf_const(name: &str, shape: &[usize], value: f32) -> HfTensor {
    let n = shape.iter().product::<usize>();
    HfTensor {
        name: name.to_string(),
        shape: shape.to_vec(),
        norm_gain: false,
        data: vec![value; n],
    }
}

/// Every tensor of the tiny snapshot, in the order
/// `make_tiny_inkling_snapshot.py` writes them.
///
/// This is the list [`verify_against_digest`] checks and the list
/// [`write_tiny_inkling_gguf`] renames into GGUF conventions.
#[allow(clippy::too_many_lines)] // one flat list of the snapshot's 84 tensors
#[must_use]
pub fn hf_tensors() -> Vec<HfTensor> {
    let mut t = vec![
        hf("model.embed_tokens.weight", &[VOCAB, D], false),
        hf("model.embed_norm.weight", &[D], true),
        hf("model.norm.weight", &[D], true),
        hf("lm_head.weight", &[VOCAB, D], false),
    ];

    for i in 0..L {
        let p = format!("model.layers.{i}.");
        let local = is_local(i);
        let h = if local { SWA_H } else { H };
        let kv = if local { SWA_KV } else { KV };
        let hd = HD;
        let ext = if local { WINDOW } else { REL_EXTENT };
        let (qdim, kvdim) = (h * hd, kv * hd);

        t.push(hf(&format!("{p}input_layernorm.weight"), &[D], true));
        t.push(hf(
            &format!("{p}post_attention_layernorm.weight"),
            &[D],
            true,
        ));
        t.push(hf(
            &format!("{p}self_attn.q_proj.weight"),
            &[qdim, D],
            false,
        ));
        t.push(hf(
            &format!("{p}self_attn.k_proj.weight"),
            &[kvdim, D],
            false,
        ));
        t.push(hf(
            &format!("{p}self_attn.v_proj.weight"),
            &[kvdim, D],
            false,
        ));
        t.push(hf(
            &format!("{p}self_attn.r_proj.weight"),
            &[h * D_REL, D],
            false,
        ));
        t.push(hf(
            &format!("{p}self_attn.o_proj.weight"),
            &[D, qdim],
            false,
        ));
        t.push(hf(&format!("{p}self_attn.q_norm.weight"), &[hd], true));
        t.push(hf(&format!("{p}self_attn.k_norm.weight"), &[hd], true));
        t.push(hf(
            &format!("{p}self_attn.rel_logits_proj.proj"),
            &[D_REL, ext],
            false,
        ));
        t.push(hf(
            &format!("{p}self_attn.k_sconv.conv1d.weight"),
            &[kvdim, CONV_K],
            false,
        ));
        t.push(hf(
            &format!("{p}self_attn.v_sconv.conv1d.weight"),
            &[kvdim, CONV_K],
            false,
        ));
        t.push(hf(
            &format!("{p}attn_sconv.conv1d.weight"),
            &[D, CONV_K],
            false,
        ));
        t.push(hf(
            &format!("{p}mlp_sconv.conv1d.weight"),
            &[D, CONV_K],
            false,
        ));

        if is_sparse(i) {
            t.push(hf(&format!("{p}mlp.gate.weight"), &[E + NS, D], false));
            t.push(hf(
                &format!("{p}mlp.gate.e_score_correction_bias"),
                &[E],
                false,
            ));
            t.push(hf_const(&format!("{p}mlp.gate.global_scale"), &[1], 0.75));
            t.push(hf(
                &format!("{p}mlp.shared_experts.gate_proj"),
                &[NS * MOE_I, D],
                false,
            ));
            t.push(hf(
                &format!("{p}mlp.shared_experts.up_proj"),
                &[NS * MOE_I, D],
                false,
            ));
            t.push(hf(
                &format!("{p}mlp.shared_experts.down_proj"),
                &[NS * D, MOE_I],
                false,
            ));
            t.push(hf(
                &format!("{p}mlp.experts.gate_up_proj"),
                &[E, 2 * MOE_I, D],
                false,
            ));
            t.push(hf(
                &format!("{p}mlp.experts.down_proj"),
                &[E, D, MOE_I],
                false,
            ));
        } else {
            t.push(hf(
                &format!("{p}mlp.gate_proj.weight"),
                &[DENSE_I, D],
                false,
            ));
            t.push(hf(&format!("{p}mlp.up_proj.weight"), &[DENSE_I, D], false));
            t.push(hf(
                &format!("{p}mlp.down_proj.weight"),
                &[D, DENSE_I],
                false,
            ));
            t.push(hf_const(&format!("{p}mlp.global_scale"), &[1], 1.25));
        }
    }
    t
}

fn find(tensors: &[HfTensor], name: &str) -> Vec<f32> {
    tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("tiny snapshot is missing {name}"))
        .data
        .clone()
}

// ---------------------------------------------------------------------------
// GGUF emission
// ---------------------------------------------------------------------------

/// GGUF metadata prefix for this architecture.
pub const ARCH: &str = "inkling";

#[allow(clippy::cast_possible_truncation)] // every dimension here is tiny and const
fn u32_of(v: usize) -> u32 {
    v as u32
}

/// Builds the tiny model as a GGUF byte stream and writes it to `w`.
///
/// Tensor names and metadata keys follow the real Inkling-Small file, so a loader
/// written against this file is a loader written against the real one, minus
/// quantization.
///
/// # Errors
///
/// Returns any I/O error from writing to `w`.
#[allow(clippy::too_many_lines)] // one flat tensor-by-tensor mapping, clearer unsplit
#[allow(clippy::many_single_char_names)] // d/h/kv/e mirror the architecture-notes symbols
pub fn write_tiny_inkling_gguf<W: Write>(w: &mut W) -> io::Result<()> {
    let t = hf_tensors();
    let mut g = GgufWriter::new();

    let key = |k: &str| format!("{ARCH}.{k}");
    g.metadata("general.architecture", GgufValue::String(ARCH.into()))
        .metadata("general.name", GgufValue::String("tiny-inkling".into()))
        .metadata(key("block_count"), GgufValue::U32(u32_of(L)))
        .metadata(key("embedding_length"), GgufValue::U32(u32_of(D)))
        .metadata(key("vocab_size"), GgufValue::U32(u32_of(VOCAB)))
        .metadata(
            key("unpadded_vocab_size"),
            GgufValue::U32(u32_of(UNPAD_VOCAB)),
        )
        .metadata(key("feed_forward_length"), GgufValue::U32(u32_of(DENSE_I)))
        .metadata(
            key("expert_feed_forward_length"),
            GgufValue::U32(u32_of(MOE_I)),
        )
        .metadata(key("expert_count"), GgufValue::U32(u32_of(E)))
        .metadata(key("expert_used_count"), GgufValue::U32(u32_of(TOPK)))
        .metadata(key("expert_shared_count"), GgufValue::U32(u32_of(NS)))
        .metadata(key("expert_weights_scale"), GgufValue::F32(ROUTE_SCALE))
        // 2 == llama.cpp's SIGMOID gating function, as the real header records.
        .metadata(key("expert_gating_func"), GgufValue::U32(2))
        .metadata(
            key("dense_block_count"),
            GgufValue::U32(u32_of(DENSE_MLP_IDX)),
        )
        .metadata(key("attention.head_count"), GgufValue::U32(u32_of(H)))
        .metadata(key("attention.head_count_kv"), GgufValue::U32(u32_of(KV)))
        .metadata(key("attention.key_length"), GgufValue::U32(u32_of(HD)))
        .metadata(key("attention.value_length"), GgufValue::U32(u32_of(HD)))
        .metadata(
            key("attention.sliding_window"),
            GgufValue::U32(u32_of(WINDOW)),
        )
        .metadata(key("attention.layer_norm_rms_epsilon"), GgufValue::F32(EPS))
        .metadata(key("d_rel"), GgufValue::U32(u32_of(D_REL)))
        .metadata(key("rel_extent"), GgufValue::U32(u32_of(REL_EXTENT)))
        .metadata(key("rel_extent_swa"), GgufValue::U32(u32_of(WINDOW)))
        .metadata(key("shortconv_kernel"), GgufValue::U32(u32_of(CONV_K)))
        .metadata(key("logit_scale_denom"), GgufValue::F32(MUP))
        .metadata(key("log_scaling_n_floor"), GgufValue::U32(LOG_FLOOR))
        .metadata(key("log_scaling_alpha"), GgufValue::F32(LOG_ALPHA))
        // `true` = this layer uses the sliding window, matching North-Mini's
        // reading of the same key name.
        .metadata(
            key("attention.sliding_window_pattern"),
            GgufValue::Array((0..L).map(|i| GgufValue::Bool(is_local(i))).collect()),
        );

    // Model-level tensors. `[in, out]` in GGUF == `[out, in]` row-major in HF,
    // same bytes.
    g.tensor_f32(
        "token_embd.weight",
        vec![D as u64, VOCAB as u64],
        find(&t, "model.embed_tokens.weight"),
    );
    g.tensor_f32(
        "token_embd_norm.weight",
        vec![D as u64],
        find(&t, "model.embed_norm.weight"),
    );
    g.tensor_f32(
        "output_norm.weight",
        vec![D as u64],
        find(&t, "model.norm.weight"),
    );
    g.tensor_f32(
        "output.weight",
        vec![D as u64, VOCAB as u64],
        find(&t, "lm_head.weight"),
    );

    for i in 0..L {
        let p = format!("model.layers.{i}.");
        let b = format!("blk.{i}");
        let local = is_local(i);
        let h = if local { SWA_H } else { H };
        let kv = if local { SWA_KV } else { KV };
        let ext = if local { WINDOW } else { REL_EXTENT };
        let (qdim, kvdim) = ((h * HD) as u64, (kv * HD) as u64);
        let d = D as u64;

        g.tensor_f32(
            format!("{b}.attn_norm.weight"),
            vec![d],
            find(&t, &format!("{p}input_layernorm.weight")),
        );
        g.tensor_f32(
            format!("{b}.ffn_norm.weight"),
            vec![d],
            find(&t, &format!("{p}post_attention_layernorm.weight")),
        );
        g.tensor_f32(
            format!("{b}.attn_q.weight"),
            vec![d, qdim],
            find(&t, &format!("{p}self_attn.q_proj.weight")),
        );
        g.tensor_f32(
            format!("{b}.attn_k.weight"),
            vec![d, kvdim],
            find(&t, &format!("{p}self_attn.k_proj.weight")),
        );
        g.tensor_f32(
            format!("{b}.attn_v.weight"),
            vec![d, kvdim],
            find(&t, &format!("{p}self_attn.v_proj.weight")),
        );
        // The fifth projection: `D -> H * d_rel`, head-major output (O3).
        g.tensor_f32(
            format!("{b}.attn_r.weight"),
            vec![d, (h * D_REL) as u64],
            find(&t, &format!("{p}self_attn.r_proj.weight")),
        );
        g.tensor_f32(
            format!("{b}.attn_output.weight"),
            vec![qdim, d],
            find(&t, &format!("{p}self_attn.o_proj.weight")),
        );
        g.tensor_f32(
            format!("{b}.attn_q_norm.weight"),
            vec![HD as u64],
            find(&t, &format!("{p}self_attn.q_norm.weight")),
        );
        g.tensor_f32(
            format!("{b}.attn_k_norm.weight"),
            vec![HD as u64],
            find(&t, &format!("{p}self_attn.k_norm.weight")),
        );
        // `[ext, d_rel]` in GGUF is row-major `[d_rel][ext]`, i.e. exactly
        // colibrì's `relp[d * ext + e]` — no transpose at load.
        g.tensor_f32(
            format!("{b}.attn_rel_proj.weight"),
            vec![ext as u64, D_REL as u64],
            find(&t, &format!("{p}self_attn.rel_logits_proj.proj")),
        );
        for (gg, hh, c) in [
            ("shortconv_k", "self_attn.k_sconv.conv1d.weight", kvdim),
            ("shortconv_v", "self_attn.v_sconv.conv1d.weight", kvdim),
            ("shortconv_attn", "attn_sconv.conv1d.weight", d),
            ("shortconv_mlp", "mlp_sconv.conv1d.weight", d),
        ] {
            // `[K, channels]` in GGUF is row-major `[channels][K]` — the
            // `w[c * K + j]` indexing `shortconv_step` expects.
            g.tensor_f32(
                format!("{b}.{gg}.weight"),
                vec![CONV_K as u64, c],
                find(&t, &format!("{p}{hh}")),
            );
        }

        if is_sparse(i) {
            g.tensor_f32(
                format!("{b}.ffn_gate_inp.weight"),
                vec![d, (E + NS) as u64],
                find(&t, &format!("{p}mlp.gate.weight")),
            );
            g.tensor_f32(
                format!("{b}.exp_probs_b.bias"),
                vec![E as u64],
                find(&t, &format!("{p}mlp.gate.e_score_correction_bias")),
            );
            g.tensor_f32(
                format!("{b}.ffn_gscale.weight"),
                vec![1],
                find(&t, &format!("{p}mlp.gate.global_scale")),
            );
            g.tensor_f32(
                format!("{b}.ffn_gate_shexp.weight"),
                vec![d, MOE_I as u64, NS as u64],
                find(&t, &format!("{p}mlp.shared_experts.gate_proj")),
            );
            g.tensor_f32(
                format!("{b}.ffn_up_shexp.weight"),
                vec![d, MOE_I as u64, NS as u64],
                find(&t, &format!("{p}mlp.shared_experts.up_proj")),
            );
            g.tensor_f32(
                format!("{b}.ffn_down_shexp.weight"),
                vec![MOE_I as u64, d, NS as u64],
                find(&t, &format!("{p}mlp.shared_experts.down_proj")),
            );

            // The one real re-layout: HF fuses gate and up into
            // `[E, 2 * MOE_I, D]` with gate rows first; GGUF keeps them as two
            // `[D, MOE_I, E]` tensors.
            let gu = find(&t, &format!("{p}mlp.experts.gate_up_proj"));
            let per_half = MOE_I * D;
            let mut gate = Vec::with_capacity(E * per_half);
            let mut up = Vec::with_capacity(E * per_half);
            for e in 0..E {
                let base = e * 2 * per_half;
                gate.extend_from_slice(&gu[base..base + per_half]);
                up.extend_from_slice(&gu[base + per_half..base + 2 * per_half]);
            }
            g.tensor_f32(
                format!("{b}.ffn_gate_exps.weight"),
                vec![d, MOE_I as u64, E as u64],
                gate,
            );
            g.tensor_f32(
                format!("{b}.ffn_up_exps.weight"),
                vec![d, MOE_I as u64, E as u64],
                up,
            );
            g.tensor_f32(
                format!("{b}.ffn_down_exps.weight"),
                vec![MOE_I as u64, d, E as u64],
                find(&t, &format!("{p}mlp.experts.down_proj")),
            );
        } else {
            g.tensor_f32(
                format!("{b}.ffn_gate.weight"),
                vec![d, DENSE_I as u64],
                find(&t, &format!("{p}mlp.gate_proj.weight")),
            );
            g.tensor_f32(
                format!("{b}.ffn_up.weight"),
                vec![d, DENSE_I as u64],
                find(&t, &format!("{p}mlp.up_proj.weight")),
            );
            g.tensor_f32(
                format!("{b}.ffn_down.weight"),
                vec![DENSE_I as u64, d],
                find(&t, &format!("{p}mlp.down_proj.weight")),
            );
            g.tensor_f32(
                format!("{b}.ffn_gscale.weight"),
                vec![1],
                find(&t, &format!("{p}mlp.global_scale")),
            );
        }
    }

    g.write_to(w)
}

/// The tiny GGUF as an in-memory buffer.
///
/// At ~50 KB this is cheap enough that tests generate it rather than commit
/// it, which also means the generator itself is exercised on every run.
///
/// # Panics
///
/// Panics only if writing to a `Vec` fails, which it cannot.
#[must_use]
pub fn tiny_gguf_bytes() -> Vec<u8> {
    let mut buf = Vec::new();
    write_tiny_inkling_gguf(&mut buf).expect("writing to a Vec cannot fail");
    buf
}

// ---------------------------------------------------------------------------
// Digest cross-check
// ---------------------------------------------------------------------------

/// Verifies every generated tensor against `weights-digest.json`.
///
/// The golden vectors are only meaningful if our weights are the oracle's
/// weights bit for bit, so this compares the sha256 of the little-endian f32
/// bytes (which catches wrong ordering, length, or dtype) *and* the recorded
/// first three values (which localizes a PRNG mistake to the first element).
///
/// `digest_json` is the text of the fixture file. It is scanned rather than
/// parsed: this crate has no JSON dependency, and the file is machine-written
/// with a stable shape. Any tensor whose record cannot be located is an error,
/// not a skip, so a format change fails loudly instead of silently passing.
///
/// # Errors
///
/// Returns a human-readable description of the first mismatch, naming the
/// tensor and both values.
pub fn verify_against_digest(digest_json: &str) -> Result<(), String> {
    let tensors = hf_tensors();
    for t in &tensors {
        let needle = format!("\"{}\": {{", t.name);
        let start = digest_json
            .find(&needle)
            .ok_or_else(|| format!("weights-digest.json has no record for {}", t.name))?;
        let rec = &digest_json[start..];

        let want_sha = extract_string(rec, "sha256_le_f32")
            .ok_or_else(|| format!("{}: no sha256_le_f32 in its record", t.name))?;
        let got_sha = sha256_hex_le_f32(&t.data);
        if got_sha != want_sha {
            let first3 = extract_floats(rec, "first3").unwrap_or_default();
            return Err(format!(
                "tiny weight mismatch for {}: sha256 {got_sha} != recorded {want_sha} \
                 (ours starts {:?}, oracle's {:?}) — the golden vectors do not \
                 describe these weights",
                t.name,
                &t.data[..t.data.len().min(3)],
                first3,
            ));
        }

        if let Some(first3) = extract_floats(rec, "first3") {
            for (i, want) in first3.iter().enumerate() {
                let got = f64::from(t.data[i]);
                if (got - want).abs() > 1e-7 {
                    return Err(format!(
                        "tiny weight mismatch for {}[{i}]: {got} != recorded {want}",
                        t.name
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Pulls `"<key>": "<value>"` out of a record, scanning forward from its start.
fn extract_string(rec: &str, key: &str) -> Option<String> {
    let at = rec.find(&format!("\"{key}\""))?;
    let rest = &rec[at + key.len() + 2..];
    let open = rest.find('"')? + 1;
    let close = rest[open..].find('"')? + open;
    Some(rest[open..close].to_string())
}

/// Pulls `"<key>": [a, b, c]` out of a record, scanning forward from its start.
fn extract_floats(rec: &str, key: &str) -> Option<Vec<f64>> {
    let at = rec.find(&format!("\"{key}\""))?;
    let rest = &rec[at..];
    let open = rest.find('[')?;
    let close = rest[open..].find(']')? + open;
    Some(
        rest[open + 1..close]
            .split(',')
            .filter_map(|s| s.trim().parse::<f64>().ok())
            .collect(),
    )
}

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), just enough to check the digest file.
// ---------------------------------------------------------------------------

const SHA_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Hex sha256 of `values` serialized as little-endian `f32` — the exact byte
/// sequence `weights-digest.json` hashed.
#[must_use]
pub fn sha256_hex_le_f32(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    hex(&sha256(&bytes))
}

/// Lowercase hex, the encoding `weights-digest.json` uses.
fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut acc, b| {
            let _ = write!(acc, "{b:02x}");
            acc
        })
}

#[allow(clippy::many_single_char_names)] // a..h and w are SHA-256's own variable names
fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (dst, src) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(src);
        }
    }

    let mut out = [0u8; 32];
    for (i, v) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_known_vectors() {
        assert_eq!(
            hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    /// The digest file records `model.embed_tokens.weight`'s first three
    /// values; a PRNG that is even slightly off misses on the first one.
    #[test]
    fn prng_reproduces_the_recorded_first_values() {
        let v = prng_values("model.embed_tokens.weight", 3, false);
        for (got, want) in v
            .iter()
            .zip([-0.064_354_762, -0.089_990_899, 0.006_642_621])
        {
            assert!(
                (f64::from(*got) - want).abs() < 1e-7,
                "got {got}, want {want}"
            );
        }
        let n = prng_values("model.embed_norm.weight", 3, true);
        for (got, want) in n.iter().zip([1.221_677_542, 0.824_244_499, 1.160_312_057]) {
            assert!(
                (f64::from(*got) - want).abs() < 1e-7,
                "got {got}, want {want}"
            );
        }
    }

    #[test]
    fn snapshot_has_the_expected_tensor_count_and_size() {
        let t = hf_tensors();
        assert_eq!(t.len(), 84, "the oracle's snapshot has 84 tensors");
        let params: usize = t.iter().map(|x| x.data.len()).sum();
        assert_eq!(params, 11_804, "the oracle's snapshot has 11804 f32 params");
    }
}
