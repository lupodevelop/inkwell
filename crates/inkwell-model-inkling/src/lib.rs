//! `ModelArchitecture` for Inkling-Small, plus a CPU forward path.
//!
//! Six mechanisms separate Inkling from North-Mini:
//!
//! 1. **No `RoPE`.** Position enters as a content-dependent relative bias built
//!    from a fifth projection (`attn_r`) mixed against a per-layer bank
//!    (`attn_rel_proj`) — [`inkwell_core::RelativePositionBias`].
//! 2. **Shortconv.** Four depthwise causal convolutions per layer, on K, on V,
//!    on the attention output, and on the FFN output —
//!    [`inkwell_core::shortconv_prefill`].
//! 3. **Sigmoid + bias router**, `E + n_shared` wide, jointly normalized —
//!    [`InklingModel::route`].
//! 4. **`ffn_gscale`**, a per-layer scalar on the FFN output.
//! 5. **`tau`**, a per-query-position log-length score scale on global layers —
//!    [`inkwell_core::log_length_tau`].
//! 6. **Per-head QK `RMSNorm`**, which makes the attention score scale
//!    `1/head_dim`, *not* `1/sqrt(head_dim)` —
//!    [`inkwell_core::per_head_rms_norm`].
//!
//! The forward body is shared by two weight sources (`InklingWeights`) and
//! is agnostic about how a weight is stored: every matrix reaches it as a
//! `Mat`, either already-`f32` (the tiny oracle model, whose whole resident
//! block is a few KB) or still packed in its GGUF quantization (the real
//! model, whose resident block is 4.19 GB quantized and ~24 GB as `f32`).
//! The activations, norms, shortconvs, attention and router stay `f32` on the
//! CPU in both cases, and the KV cache stays unquantized — the oracle's
//! numbers are exact, and `inkwell_core::KvCache`'s int8 quantization would
//! blur them.

pub mod chat_template;
mod forward;
mod routing;

pub(crate) use forward::forward_impl;
pub(crate) use routing::{RouterParams, predict_route_params};
pub mod real;
pub(crate) mod route_predict;
pub mod speculative;
pub mod state_io;
pub mod tiny;

pub use chat_template::{InklingChatTemplate, InklingControlTokens, Section, SectionTracker};

use std::cell::RefCell;
use std::io::{Read, Seek};
use std::sync::Arc;

use inkwell_core::{
    AttentionParams, ComputeBackend, DeviceHandle, ExpertGpuCache, GpuBytes, ModelArchitecture,
    ModelError, RelativePositionBias, RoutingDecision, ShortConvState,
};
use inkwell_gguf::{ExpertKey, GgmlType, GgufError, GgufFile, GgufValue, TensorInfo};

/// GGUF metadata prefix for this architecture.
const ARCH_PREFIX: &str = "inkling";

fn metadata_key(name: &str) -> String {
    format!("{ARCH_PREFIX}.{name}")
}

fn require_u64(file: &GgufFile, name: &str) -> Result<usize, ModelError> {
    let key = metadata_key(name);
    usize::try_from(
        file.metadata_u64(&key)
            .ok_or_else(|| ModelError::MissingMetadata(key.clone()))?,
    )
    .map_err(|_| ModelError::MissingMetadata(key))
}

fn require_f32(file: &GgufFile, name: &str) -> Result<f32, ModelError> {
    let key = metadata_key(name);
    file.metadata_f32(&key)
        .ok_or(ModelError::MissingMetadata(key))
}

/// Hyperparameters, all read from GGUF metadata — nothing hardcoded from the
/// model card, so this struct is equally valid for the tiny test model and for
/// the real Inkling-Small.
#[derive(Debug, Clone)]
pub struct InklingConfig {
    pub num_layers: usize,
    pub hidden_dim: usize,
    /// Padded vocabulary — the width of `output.weight`.
    pub vocab_size: usize,
    /// `inkling.unpadded_vocab_size`: logits are sliced to this. Emitting the
    /// pad ids would let the model produce tokens it was never trained on.
    pub unpadded_vocab_size: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    /// Per-layer: `true` where the layer uses the sliding window.
    pub sliding_window_pattern: Vec<bool>,
    pub d_rel: usize,
    /// Relative-bias extent on global layers.
    pub rel_extent: usize,
    /// Relative-bias extent on sliding layers (equal to the window in every
    /// checkpoint seen so far, but read rather than assumed).
    pub rel_extent_swa: usize,
    pub shortconv_kernel: usize,
    pub num_experts: usize,
    pub experts_used: usize,
    pub shared_experts: usize,
    pub expert_ffn_dim: usize,
    pub dense_ffn_dim: usize,
    /// Layers below this index use a dense MLP. Inkling's GGUF key is
    /// `inkling.dense_block_count` — NOT North-Mini/cohere2moe's
    /// `leading_dense_block_count`; verified against the real
    /// Inkling-Small header.
    pub dense_block_count: usize,
    /// `expert_weights_scale`: the routing weights sum to this (times
    /// `ffn_gscale`), not to 1.
    pub expert_weights_scale: f32,
    pub rms_eps: f32,
    /// `logit_scale_denom` — colibrì's `mup`. The final hidden is divided by
    /// it before the output projection. Constant, *not* position-dependent.
    pub logit_scale_denom: f32,
    /// Token count below which `tau` is identically 1. Stored as an
    /// unsigned integer in the real GGUF (`U32(128000)`), not a float —
    /// kept as f32 here because it is only ever used in a division.
    pub log_scaling_n_floor: f32,
    pub log_scaling_alpha: f32,
}

impl InklingConfig {
    #[must_use]
    pub fn is_local(&self, layer: usize) -> bool {
        self.sliding_window_pattern.get(layer).copied() == Some(true)
    }

    #[must_use]
    pub fn is_sparse(&self, layer: usize) -> bool {
        layer >= self.dense_block_count
    }

    /// Relative-bias extent for `layer`. On a sliding layer the window mask
    /// cuts before the bank runs out, so the two coincide in practice.
    #[must_use]
    pub fn extent(&self, layer: usize) -> usize {
        if self.is_local(layer) {
            self.rel_extent_swa
        } else {
            self.rel_extent
        }
    }
}

/// Everything one layer needs: the small tensors as `f32` data, the five
/// attention matrices as [`Mat`]s (which the streaming path leaves
/// quantized).
///
/// Head counts are per-layer and derived from tensor *shapes*, not metadata:
/// colibrì's 975B carries distinct `swa_num_key_value_heads`, our tiny model
/// deliberately does too (1 global vs 2 sliding), and the real Inkling-Small
/// GGUF exposes only one `head_count_kv` key. `attn_k.weight`'s output
/// dimension divided by `head_dim` is unambiguous in all three cases — the
/// resolution recorded for open question O2.
///
/// **What is *not* here:** the FFN matrices (dense `ffn_{gate,up,down}`, the
/// routed experts, and the shared experts). Those are fetched one at a time
/// through [`InklingWeights::ffn_mat`] instead of being held per layer,
/// because which routed experts a token needs is only known after the
/// router runs. (They are not *re-read* per token: a `Mat::Quant` is only a
/// name, and the bytes behind it live in the device cache.)
#[derive(Debug, Default)]
pub(crate) struct LayerWeights {
    pub(crate) num_heads: usize,
    pub(crate) num_kv_heads: usize,
    pub(crate) extent: usize,

    pub(crate) attn_norm: Vec<f32>,
    pub(crate) ffn_norm: Arc<[f32]>,
    pub(crate) wq: Mat,
    pub(crate) wk: Mat,
    pub(crate) wv: Mat,
    pub(crate) wr: Mat,
    pub(crate) wo: Mat,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_norm: Vec<f32>,
    /// `[d_rel, ext]` row-major, exactly as stored.
    pub(crate) rel_bank: Vec<f32>,
    pub(crate) conv_k: Vec<f32>,
    pub(crate) conv_v: Vec<f32>,
    pub(crate) conv_attn: Vec<f32>,
    pub(crate) conv_mlp: Vec<f32>,

    /// Per-layer FFN output scalar. Folded into the routing weights on `MoE`
    /// layers and applied to the dense MLP output otherwise — the same rule
    /// either way, since the `MoE` output is linear in those weights.
    pub(crate) gscale: f32,

    // MoE layers only.
    /// `[num_experts + shared_experts, hidden]` row-major. The shared experts'
    /// gate logits come out of the *same* matrix, in the trailing rows — that
    /// is why the real tensor is 258 wide for 256 experts.
    pub(crate) router: Arc<[f32]>,
    /// `[num_experts]` selection-only correction bias.
    pub(crate) router_bias: Arc<[f32]>,
}

/// One weight matrix, in whichever form its owner can afford to keep it.
///
/// The two variants are the whole reason the real model can run at all. The
/// tiny oracle model dequantizes everything up front and hands out
/// [`Mat::F32`], which goes through [`inkwell_core::backend_linear`] exactly
/// as before the split — the oracle's numbers are untouched by this type
/// existing. The real model's resident block is ~4.19 GB quantized but
/// ~24 GB as `f32` (see [`real`]), so it hands out [`Mat::Quant`]: a
/// *reference* to still-quantized bytes, resolved to a device handle through
/// an [`ExpertGpuCache`] and multiplied by a fused dequant-and-GEMV kernel
/// that never materializes the `f32` matrix anywhere.
#[derive(Debug)]
pub(crate) enum Mat {
    /// Already dequantized and owned by the caller.
    F32(Vec<f32>),
    /// Still packed in `ggml_type`'s layout, identified by the GGUF tensor
    /// it lives in and (for expert-packed tensors) which slice of it.
    Quant {
        /// GGUF tensor name.
        name: String,
        /// Expert index for a 3D `[in, out, experts]` tensor; `None` for a
        /// plain 2D one.
        slice: Option<usize>,
        ggml_type: GgmlType,
        /// Elements in *this matrix* — one expert's slice, not the whole
        /// expert-packed tensor.
        elements: u64,
    },
}

impl Default for Mat {
    fn default() -> Self {
        Self::F32(Vec::new())
    }
}

impl Mat {
    /// Element count, for the dequantized variant only. Used where the
    /// tiny model derives head geometry from a loaded matrix's size; the
    /// streaming path reads geometry from tensor *shapes* instead, so it
    /// never asks.
    fn f32_len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::Quant { .. } => 0,
        }
    }

    /// Cache key for a [`Mat::Quant`]. Expert-packed slices and plain
    /// tensors share one namespace: a plain tensor is `(name, 0)`, and no
    /// tensor is both.
    fn key(name: &str, slice: Option<usize>) -> ExpertKey {
        (name.to_string(), slice.unwrap_or(0))
    }
}

/// Applies `m` to `x`, `[rows, in_dim] × [out_dim, in_dim]ᵀ → [rows, out_dim]`.
///
/// [`Mat::F32`] is [`inkwell_core::backend_linear`], unchanged. [`Mat::Quant`]
/// resolves through `cache`: a hit is a matmul against a device buffer that
/// is already there, and a miss reads the still-quantized bytes from
/// `weights`, registers them (no copy, on a backend that supports it) and
/// caches the handle. The cache's byte budget is what bounds residency; the
/// forward path itself never decides what to keep.
#[allow(clippy::too_many_arguments)] // weights source + device cache + shape
fn apply_mat<B: ComputeBackend, W: InklingWeights + ?Sized>(
    weights: &W,
    backend: &mut B,
    cache: &mut ExpertGpuCache,
    m: &Mat,
    x: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<Vec<f32>, GgufError> {
    match m {
        Mat::F32(w) => Ok(inkwell_core::backend_linear(
            backend, x, w, rows, in_dim, out_dim,
        )),
        Mat::Quant { .. } => {
            let handle = resolve_quant(weights, backend, cache, m)?
                .expect("Mat::Quant always resolves to a device handle");
            backend
                .matmul(handle, x, rows, in_dim)
                .map_err(|e| GgufError::Io(std::io::Error::other(e.to_string())))
        }
    }
}

/// Resolves a [`Mat::Quant`] to a device handle through `cache`, reading and
/// registering its bytes on a miss. `Ok(None)` for a [`Mat::F32`], which has
/// no device residency of its own.
///
/// Split out of [`apply_mat`] because the fused expert path needs the handle
/// without the matmul: it hands all three of an expert's handles to the
/// backend at once, so gate/up/`SwiGLU`/down run in a single command buffer.
fn resolve_quant<B: ComputeBackend, W: InklingWeights + ?Sized>(
    weights: &W,
    backend: &mut B,
    cache: &mut ExpertGpuCache,
    m: &Mat,
) -> Result<Option<DeviceHandle>, GgufError> {
    let Mat::Quant {
        name,
        slice,
        ggml_type,
        elements,
    } = m
    else {
        return Ok(None);
    };
    let key = Mat::key(name, *slice);
    if let Some(handle) = cache.get(&key) {
        return Ok(Some(handle));
    }
    // Evict for the incoming bytes before reading them, not after:
    // otherwise the read buffer sits on top of a cache already at budget,
    // and the process peaks at `budget + tensor` — 463 MB of that for
    // `output.weight` alone. The packed length is known from the tensor
    // index without touching the file.
    if let Some(incoming) = inkwell_gguf::quantized_byte_len(*ggml_type, *elements)
        && let Ok(incoming) = usize::try_from(incoming)
    {
        let t = probe_at();
        cache
            .reserve_bytes(backend, incoming)
            .map_err(|e| GgufError::Io(std::io::Error::other(e.to_string())))?;
        if let Some(t) = t {
            inkwell_telemetry::attrib::add_maint(inkwell_telemetry::attrib::elapsed_us(t));
        }
    }
    // The read itself is timed inside `inkwell-gguf` (open/seek vs transfer)
    // and lands on whichever stage span is open here. A speculative read
    // started at layer entry is claimed here instead, if one was: same
    // bytes, same key, just already (or nearly) done.
    let raw = match weights.take_prefetched(name, *slice) {
        Some(prefetched) => prefetched,
        None => weights.quant_bytes(name, *slice)?,
    };
    let t = probe_at();
    let handle = cache
        .insert_bytes(backend, &key, *ggml_type, &raw, *elements)
        .map_err(|e| GgufError::Io(std::io::Error::other(e.to_string())))?;
    if let Some(t) = t {
        inkwell_telemetry::attrib::add_upload(inkwell_telemetry::attrib::elapsed_us(t));
    }
    Ok(Some(handle))
}

/// Starts a category timer, or `None` when per-token attribution is off
/// (`INKWELL_ATTRIB` unset) — in which case no clock is read.
fn probe_at() -> Option<std::time::Instant> {
    inkwell_telemetry::attrib::enabled().then(std::time::Instant::now)
}

/// Which of an FFN block's three matrices is wanted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FfnPart {
    Gate,
    Up,
    Down,
}

impl FfnPart {
    /// The GGUF tensor-name infix for this part, given the slot kind.
    fn infix(self, slot: FfnSlot) -> &'static str {
        match (self, slot) {
            (Self::Gate, FfnSlot::Dense) => "ffn_gate",
            (Self::Up, FfnSlot::Dense) => "ffn_up",
            (Self::Down, FfnSlot::Dense) => "ffn_down",
            (Self::Gate, FfnSlot::Routed(_)) => "ffn_gate_exps",
            (Self::Up, FfnSlot::Routed(_)) => "ffn_up_exps",
            (Self::Down, FfnSlot::Routed(_)) => "ffn_down_exps",
            (Self::Gate, FfnSlot::Shared(_)) => "ffn_gate_shexp",
            (Self::Up, FfnSlot::Shared(_)) => "ffn_up_shexp",
            (Self::Down, FfnSlot::Shared(_)) => "ffn_down_shexp",
        }
    }
}

/// The GGUF tensor name holding `layer`'s `part` for `slot`.
pub(crate) fn ffn_tensor_name(layer: usize, part: FfnPart, slot: FfnSlot) -> String {
    format!("blk.{layer}.{}.weight", part.infix(slot))
}

/// The `(tensor name, expert index)` keys a speculative read should fetch to
/// warm `experts` of `layer`: gate, up and down of each, minus whatever is
/// already GPU-resident.
///
/// Pure, and its only view of the device cache is a **predicate**. That is
/// the whole residency argument in one signature: speculation asks whether a
/// key is resident — [`ExpertGpuCache::contains`] on this thread, or the
/// `Send + Sync` [`inkwell_core::ResidencyView`] mirror from the predictor
/// thread — and neither has heat, recency or pin side effects. It never
/// inserts either: speculative bytes land in
/// the reader's own byte-bounded landing area and reach the GPU only when
/// the real route asks [`resolve_quant`] for them, through the same
/// `reserve_bytes`/`insert_bytes` path a cold miss takes. A mispredict
/// therefore cannot evict anything, resident-class entries included: it
/// never touches the eviction index at all.
pub(crate) fn speculative_expert_keys(
    layer: usize,
    experts: &[u32],
    resident: &dyn Fn(&ExpertKey) -> bool,
) -> Vec<(String, usize)> {
    let mut keys = Vec::with_capacity(experts.len() * 3);
    for &expert in experts {
        let expert = expert as usize;
        for part in [FfnPart::Gate, FfnPart::Up, FfnPart::Down] {
            let name = ffn_tensor_name(layer, part, FfnSlot::Routed(expert));
            // Already on the device: re-reading it would spend disk
            // bandwidth to arrive at a buffer that is already there.
            if resident(&Mat::key(&name, Some(expert))) {
                continue;
            }
            keys.push((name, expert));
        }
    }
    keys
}

/// Which FFN body the matrix belongs to: the dense MLP of a dense layer, one
/// routed expert, or one shared expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FfnSlot {
    Dense,
    Routed(usize),
    Shared(usize),
}

/// Where a forward pass gets its weights from.
///
/// Two implementations, one forward body: [`InMemoryWeights`] serves an
/// [`InklingModel`] whose whole resident block was dequantized up front (the
/// tiny oracle model), and [`real::StreamingInkling`] names each piece of the
/// real multi-shard GGUF and lets the device cache decide what stays.
/// Splitting `load_layer`/`layer` keeps every accessor `&self`, so the
/// forward body can hold a borrowed `&LayerWeights` and still ask for expert
/// matrices.
pub(crate) trait InklingWeights {
    /// Makes `layer`'s resident weights current. Called once per layer, in
    /// order; a streaming implementation reads them here and drops the
    /// previous layer's.
    fn load_layer(&mut self, layer: usize) -> Result<(), GgufError>;

    /// The layer made current by the last [`Self::load_layer`].
    fn layer(&self) -> &LayerWeights;

    /// Any layer whose weights already happen to be in hand, without loading
    /// it. Measurement only: the cross-layer router lookahead needs layer
    /// `L+1`'s `ffn_norm` and router while layer `L` is running, and must not
    /// be the thing that pulls them in. [`None`] means "not resident yet",
    /// which the caller treats as "no prediction", never as a miss.
    fn peek_layer(&self, _layer: usize) -> Option<&LayerWeights> {
        None
    }

    /// One row of `token_embd.weight`.
    fn embed_row(&self, id: u32) -> Result<Vec<f32>, GgufError>;

    fn token_embd_norm(&self) -> &[f32];
    fn output_norm(&self) -> &[f32];

    /// One FFN matrix, `[out_dim, in_dim]` row-major — either dequantized
    /// and owned, or a reference to still-quantized bytes. See [`Mat`].
    fn ffn_mat(&self, layer: usize, part: FfnPart, slot: FfnSlot) -> Result<Mat, GgufError>;

    /// Whether this weight source has a speculative reader attached. The
    /// forward body checks it before spending a router matvec on a
    /// prediction nobody would consume.
    fn prefetch_enabled(&self) -> bool {
        false
    }

    /// Starts reading `experts`' routed weight slices for `layer` in the
    /// background, so they land while the caller runs the layer's attention
    /// block. A cache warm and nothing else: the caller still routes on the
    /// real router, and every expert it then asks for is served by
    /// [`Self::ffn_mat`] whether it was predicted or not.
    ///
    /// `cache` is borrowed immutably on purpose — see
    /// [`speculative_expert_keys`].
    fn prefetch_routed(&self, _layer: usize, _experts: &[u32], _cache: &ExpertGpuCache) {}

    /// Hands `layer`'s **entry residual** to a background predictor, which
    /// runs the router matvec *and* [`Self::prefetch_routed`]'s slice
    /// resolution and queueing off this thread. Returns as soon as the
    /// 16 KB row is copied into the queue.
    ///
    /// This is [`Self::prefetch_routed`]'s caller moved off the critical
    /// path, not a different policy: same predictor, same top-k rule, same
    /// keys, same reader. What changes is *who waits* for it — nobody. The
    /// prediction has no output-quality constraint (the real route is
    /// computed later from the post-attention residual and is what actually
    /// runs), so a prediction that arrives after the layer it was for is
    /// simply one round of reads nobody claims, which the reader's landing
    /// area drops on the next round.
    ///
    /// `resident` is the [`inkwell_core::ResidencyView`] mirror of the
    /// caller's device cache — the one thing the predictor needs to read
    /// across threads, and read-only.
    fn queue_route_prediction(
        &self,
        _layer: usize,
        _x: &[f32],
        _resident: &Arc<inkwell_core::ResidencyView>,
    ) {
    }

    /// The second speculation round: layer `layer + 1`'s route, predicted
    /// from `layer`'s **post-attention residual**, handed to the same
    /// background predictor.
    ///
    /// [`Self::queue_route_prediction`]'s round starts layer `L`'s reads at
    /// `L`'s entry and has only `L`'s attention block to hide behind — ~0.4 ms
    /// a layer once M6-M8 had moved attention onto the GPU, against reads
    /// that were leaving the demand path blocked ~75 ms a token. This round
    /// starts layer `L+1`'s reads a whole layer earlier: its window is the
    /// rest of `L` (its own routed reads and its FFN) plus `L+1`'s attention.
    ///
    /// It predicts from a residual missing layer `L`'s FFN term rather than
    /// `L+1`'s attention term — measured at 75.8% recall against the early
    /// round's 83% — and it is *additional*: the early round still runs at
    /// `L+1`'s entry and catches what this one missed, with the reader
    /// deduplicating the overlap. Like every other speculation here it is a
    /// cache warm and cannot move a bit of the output.
    ///
    /// Implementations that cannot see layer `layer + 1`'s router weights
    /// without loading them (see [`Self::peek_layer`]) must predict nothing
    /// rather than pull them in.
    fn queue_lookahead_prediction(
        &self,
        _layer: usize,
        _x: &[f32],
        _resident: &Arc<inkwell_core::ResidencyView>,
    ) {
    }

    /// Bytes a speculative read already fetched for this weight, if it was
    /// predicted; [`None`] means the caller reads it itself. Waits out a
    /// read still in flight rather than letting the caller duplicate it.
    ///
    /// # Errors
    ///
    /// None: a speculative read that failed simply reports [`None`].
    fn take_prefetched(&self, _name: &str, _slice: Option<usize>) -> Option<Arc<GpuBytes>> {
        None
    }

    /// The still-quantized bytes behind a [`Mat::Quant`], read on a
    /// device-cache miss. Only implementations that hand out `Mat::Quant`
    /// need to override this.
    ///
    /// # Errors
    ///
    /// Returns `GgufError` from the underlying read, or an error if this
    /// source has no quantized weights at all (the default).
    fn quant_bytes(&self, name: &str, _slice: Option<usize>) -> Result<Arc<GpuBytes>, GgufError> {
        Err(GgufError::Io(std::io::Error::other(format!(
            "{name}: this weight source has no quantized weights"
        ))))
    }

    /// The output projection applied to one already-`mup`-scaled hidden row.
    ///
    /// Implementations may return either the full padded vocabulary or only
    /// the unpadded prefix; the caller truncates to `unpadded_vocab_size`
    /// either way, so a streaming implementation is free to skip the pad
    /// rows it would only discard.
    ///
    /// `scaled` is `[rows, hidden_dim]` row-major and the result is
    /// `[rows, vocab]`: speculative verify needs a logit row per *drafted*
    /// position, and one `rows`-wide dispatch reads the 463 MB head once
    /// instead of once per row.
    fn output_logits<B: ComputeBackend>(
        &self,
        backend: &mut B,
        cache: &mut ExpertGpuCache,
        scaled: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, GgufError>;
}

/// Rolling per-sequence state: the KV cache and the four shortconv histories,
/// per layer.
///
/// The two advance in lockstep — the cache stores post-conv, post-QK-norm K and
/// V — so they reset together.
pub struct InklingState {
    /// Per layer, `[len, num_kv_heads * head_dim]` row-major.
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    conv_k: Vec<ShortConvState>,
    conv_v: Vec<ShortConvState>,
    conv_attn: Vec<ShortConvState>,
    conv_mlp: Vec<ShortConvState>,
    /// Absolute position of the next token to be processed.
    pos: usize,
    /// Measurement only, per layer: the routed-expert ids
    /// [`routing::RoutePredictor::RouterLookaheadEarly`] predicted for this layer,
    /// written at the layer's own entry and scored when its real router runs.
    /// Never consulted for routing. Empty unless
    /// `INKWELL_MEASURE_ROUTE_RECALL` is set.
    lookahead_early: Vec<Vec<u32>>,
    /// The same for [`routing::RoutePredictor::RouterLookahead`], written one layer
    /// earlier (from the previous layer's post-attention residual) so both
    /// variants can be scored in one run.
    lookahead_late: Vec<Vec<u32>>,
    /// Whether the next forward records the shortconv rewind tape — see
    /// [`speculative::SpeculativeDecoder`]. Off for every ordinary forward,
    /// which then allocates and copies nothing extra.
    pub(crate) rewind_armed: bool,
    /// The tape the last armed forward left behind, consumed by
    /// [`InklingState::rewind_after_row`].
    pub(crate) rewind: Option<speculative::ConvRewind>,
}

impl InklingState {
    /// A fresh state for `cfg`, sized from the per-layer KV head counts (the
    /// conv histories over K and V are `num_kv_heads * head_dim` wide, and
    /// Inkling's KV head count is per-layer — see `LayerWeights`).
    #[must_use]
    pub fn new(cfg: &InklingConfig, kv_heads_per_layer: &[usize]) -> Self {
        let k_size = cfg.shortconv_kernel;
        Self {
            k: vec![Vec::new(); cfg.num_layers],
            v: vec![Vec::new(); cfg.num_layers],
            conv_k: (0..cfg.num_layers)
                .map(|i| ShortConvState::new(kv_heads_per_layer[i] * cfg.head_dim, k_size))
                .collect(),
            conv_v: (0..cfg.num_layers)
                .map(|i| ShortConvState::new(kv_heads_per_layer[i] * cfg.head_dim, k_size))
                .collect(),
            conv_attn: (0..cfg.num_layers)
                .map(|_| ShortConvState::new(cfg.hidden_dim, k_size))
                .collect(),
            conv_mlp: (0..cfg.num_layers)
                .map(|_| ShortConvState::new(cfg.hidden_dim, k_size))
                .collect(),
            pos: 0,
            lookahead_early: vec![Vec::new(); cfg.num_layers],
            lookahead_late: vec![Vec::new(); cfg.num_layers],
            rewind_armed: false,
            rewind: None,
        }
    }

    #[must_use]
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Clears the KV cache *and* the conv histories. Doing only one of the two
    /// leaves the sequence half-remembered: the conv carries raw pre-conv
    /// inputs from the previous sequence into the first token of the new one.
    pub fn reset(&mut self) {
        for cache in self.k.iter_mut().chain(self.v.iter_mut()) {
            cache.clear();
        }
        for s in self
            .conv_k
            .iter_mut()
            .chain(self.conv_v.iter_mut())
            .chain(self.conv_attn.iter_mut())
            .chain(self.conv_mlp.iter_mut())
        {
            s.reset();
        }
        for p in self
            .lookahead_early
            .iter_mut()
            .chain(self.lookahead_late.iter_mut())
        {
            p.clear();
        }
        self.rewind_armed = false;
        self.rewind = None;
        self.pos = 0;
    }
}

/// A sink for per-op intermediate activations, matching the tag vocabulary of
/// the golden fixtures in `crates/inkwell-core/tests/fixtures/inkling/`.
///
/// Its only purpose is bisection: when the final logits disagree with the
/// oracle, the first tag that disagrees names the layer and the operation, so
/// a divergence is *located* rather than guessed at.
pub trait InklingTrace {
    /// `layer` is `-1` for model-level tags; `index` is the token position, or
    /// `head * seq_len + position` for per-head attention tags.
    fn record(&mut self, layer: i32, tag: &str, index: usize, values: &[f32]);

    /// Whether the per-head `rl`/`tau`/`scores`/`attn_probs` tags are wanted.
    ///
    /// Producing them re-derives every score row *outside* the fused
    /// attention kernel, which the fixtures need and a real run does not.
    /// Defaults to `true` so a recording trace gets everything;
    /// [`NoTrace`] turns it off.
    fn wants_attention_detail(&self) -> bool {
        true
    }

    /// Whether the `router_logits`/`router_choice` tags are wanted. They cost
    /// a second gate matmul, since the routing itself lives in
    /// `route_normed_with`.
    fn wants_router_detail(&self) -> bool {
        true
    }
}

/// The do-nothing trace used by the normal forward path.
pub struct NoTrace;

impl InklingTrace for NoTrace {
    fn record(&mut self, _layer: i32, _tag: &str, _index: usize, _values: &[f32]) {}

    fn wants_attention_detail(&self) -> bool {
        false
    }

    fn wants_router_detail(&self) -> bool {
        false
    }
}

/// The FFN matrices [`LayerWeights`] deliberately does not hold, kept
/// per-layer for the fully-resident [`InklingModel`] path only.
#[derive(Debug, Default)]
struct LayerFfn {
    // Dense layers only.
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_down: Vec<f32>,
    // MoE layers only, `[shared_experts, ffn_dim, hidden]` expert-packed.
    shexp_gate: Vec<f32>,
    shexp_up: Vec<f32>,
    shexp_down: Vec<f32>,
}

pub struct InklingModel {
    config: InklingConfig,
    dense: Vec<TensorInfo>,
    experts_by_layer: Vec<Vec<TensorInfo>>,
    layers: Vec<LayerWeights>,
    ffn: Vec<LayerFfn>,
    token_embd: Vec<f32>,
    token_embd_norm: Vec<f32>,
    output: Vec<f32>,
    output_norm: Vec<f32>,
    loaded: bool,
}

/// `blk.N.` prefix → `N`.
fn layer_index_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

impl ModelArchitecture for InklingModel {
    fn from_gguf(file: &GgufFile) -> Result<Self, ModelError> {
        let num_layers = require_u64(file, "block_count")?;

        let pattern_key = metadata_key("attention.sliding_window_pattern");
        let sliding_window_pattern = file
            .metadata
            .get(&pattern_key)
            .and_then(|v| match v {
                GgufValue::Array(items) => Some(
                    items
                        .iter()
                        .map(|item| matches!(item, GgufValue::Bool(true)))
                        .collect::<Vec<bool>>(),
                ),
                _ => None,
            })
            .ok_or_else(|| ModelError::MissingMetadata(pattern_key.clone()))?;
        if sliding_window_pattern.len() != num_layers {
            return Err(ModelError::MissingMetadata(format!(
                "{pattern_key} has {} entries for {num_layers} layers",
                sliding_window_pattern.len()
            )));
        }

        let config = InklingConfig {
            num_layers,
            hidden_dim: require_u64(file, "embedding_length")?,
            vocab_size: require_u64(file, "vocab_size")?,
            unpadded_vocab_size: require_u64(file, "unpadded_vocab_size")?,
            head_dim: require_u64(file, "attention.key_length")?,
            sliding_window: require_u64(file, "attention.sliding_window")?,
            sliding_window_pattern,
            d_rel: require_u64(file, "d_rel")?,
            rel_extent: require_u64(file, "rel_extent")?,
            rel_extent_swa: require_u64(file, "rel_extent_swa")?,
            shortconv_kernel: require_u64(file, "shortconv_kernel")?,
            num_experts: require_u64(file, "expert_count")?,
            experts_used: require_u64(file, "expert_used_count")?,
            shared_experts: require_u64(file, "expert_shared_count")?,
            expert_ffn_dim: require_u64(file, "expert_feed_forward_length")?,
            dense_ffn_dim: require_u64(file, "feed_forward_length")?,
            dense_block_count: require_u64(file, "dense_block_count")?,
            expert_weights_scale: require_f32(file, "expert_weights_scale")?,
            rms_eps: require_f32(file, "attention.layer_norm_rms_epsilon")?,
            logit_scale_denom: require_f32(file, "logit_scale_denom")?,
            #[allow(clippy::cast_precision_loss)]
            log_scaling_n_floor: require_u64(file, "log_scaling_n_floor")? as f32,
            log_scaling_alpha: require_f32(file, "log_scaling_alpha")?,
        };

        // Same bucketing rule as North-Mini: the `_exps.` infix marks a routed
        // expert tensor. `ffn_*_shexp.weight` deliberately does not match — the
        // shared experts run on every token and stay resident.
        let mut dense = Vec::new();
        let mut experts_by_layer = vec![Vec::new(); num_layers];
        for tensor in &file.tensors {
            if let Some(layer) = layer_index_of(&tensor.name)
                && tensor.name.contains("_exps.")
                && let Some(bucket) = experts_by_layer.get_mut(layer)
            {
                bucket.push(tensor.clone());
                continue;
            }
            dense.push(tensor.clone());
        }

        let mut layers = Vec::with_capacity(num_layers);
        layers.resize_with(num_layers, LayerWeights::default);
        let mut ffn = Vec::with_capacity(num_layers);
        ffn.resize_with(num_layers, LayerFfn::default);

        Ok(Self {
            config,
            dense,
            experts_by_layer,
            layers,
            ffn,
            token_embd: Vec::new(),
            token_embd_norm: Vec::new(),
            output: Vec::new(),
            output_norm: Vec::new(),
            loaded: false,
        })
    }

    fn num_layers(&self) -> usize {
        self.config.num_layers
    }

    fn dense_tensors(&self) -> &[TensorInfo] {
        &self.dense
    }

    fn expert_tensors(&self, layer: usize) -> &[TensorInfo] {
        self.experts_by_layer
            .get(layer)
            .map_or(&[][..], Vec::as_slice)
    }

    fn num_experts_per_layer(&self) -> usize {
        self.config.num_experts
    }

    fn active_experts_per_token(&self) -> (usize, usize) {
        (self.config.experts_used, self.config.shared_experts)
    }

    /// Sigmoid + selection-bias top-k over the routed experts, jointly
    /// normalized with the shared experts.
    ///
    /// `hidden_state` is the residual stream *entering* the FFN block; the
    /// layer's `ffn_norm` is applied here, mirroring North-Mini's `route`,
    /// which likewise normalizes internally.
    ///
    /// Three semantics that are easy to get wrong, all pinned by the fixtures'
    /// `router_choice` / `router_idx` / `router_w` tags:
    ///
    /// - The correction bias participates in **selection only**, never in the
    ///   weight. Consequently the selected order is not the weight order.
    /// - Because `sigmoid(l) + bias[e]` is not monotone in `l` *across* `e`,
    ///   North-Mini's shortcut of taking top-k on the raw logits is invalid
    ///   here: the sigmoid must actually be evaluated for every expert.
    /// - Normalization runs jointly over routed **and** shared, then scales by
    ///   `expert_weights_scale * ffn_gscale`. The weights do not sum to 1.
    ///
    /// # Panics
    ///
    /// Panics if the weights have not been loaded, or if `layer` is dense.
    fn route(&self, hidden_state: &[f32], layer: usize) -> RoutingDecision {
        let w = &self.layers[layer];
        let normed = inkwell_core::rms_norm(
            hidden_state,
            &w.ffn_norm,
            1,
            self.config.hidden_dim,
            self.config.rms_eps,
        );
        self.route_normed(&normed, layer)
    }
}

impl InklingModel {
    /// Dequantizes every resident tensor to `f32`.
    ///
    /// Routed experts are *not* loaded here — they are read per selection in
    /// [`Self::forward`], which is the streaming shape the real 75 GB file
    /// needs. Everything else (attention, router, shared experts, embeddings)
    /// is the ~4.2 GB always-resident block the header analysis measured.
    ///
    /// # Errors
    ///
    /// Returns `GgufError` if a required tensor is absent or unreadable.
    pub fn load_all<R: Read + Seek>(
        &mut self,
        r: &mut R,
        file: &GgufFile,
        total_file_len: u64,
    ) -> Result<(), GgufError> {
        let mut get = |name: &str| -> Result<Vec<f32>, GgufError> {
            let t = self
                .dense
                .iter()
                .find(|t| t.name == name)
                .ok_or_else(|| {
                    GgufError::Io(std::io::Error::other(format!("missing tensor {name}")))
                })?
                .clone();
            inkwell_gguf::read_and_dequantize_tensor(r, file, &t, total_file_len)
        };

        self.token_embd = get("token_embd.weight")?;
        self.token_embd_norm = get("token_embd_norm.weight")?;
        self.output = get("output.weight")?;
        self.output_norm = get("output_norm.weight")?;

        let cfg = self.config.clone();
        for i in 0..cfg.num_layers {
            let b = format!("blk.{i}");
            let mut w = LayerWeights {
                attn_norm: get(&format!("{b}.attn_norm.weight"))?,
                ffn_norm: get(&format!("{b}.ffn_norm.weight"))?.into(),
                wq: Mat::F32(get(&format!("{b}.attn_q.weight"))?),
                wk: Mat::F32(get(&format!("{b}.attn_k.weight"))?),
                wv: Mat::F32(get(&format!("{b}.attn_v.weight"))?),
                wr: Mat::F32(get(&format!("{b}.attn_r.weight"))?),
                wo: Mat::F32(get(&format!("{b}.attn_output.weight"))?),
                q_norm: get(&format!("{b}.attn_q_norm.weight"))?,
                k_norm: get(&format!("{b}.attn_k_norm.weight"))?,
                rel_bank: get(&format!("{b}.attn_rel_proj.weight"))?,
                conv_k: get(&format!("{b}.shortconv_k.weight"))?,
                conv_v: get(&format!("{b}.shortconv_v.weight"))?,
                conv_attn: get(&format!("{b}.shortconv_attn.weight"))?,
                conv_mlp: get(&format!("{b}.shortconv_mlp.weight"))?,
                gscale: get(&format!("{b}.ffn_gscale.weight"))?
                    .first()
                    .copied()
                    .unwrap_or(1.0),
                ..LayerWeights::default()
            };

            // Head geometry from shapes, not metadata — see LayerWeights.
            w.num_heads = w.wq.f32_len() / (cfg.hidden_dim * cfg.head_dim);
            w.num_kv_heads = w.wk.f32_len() / (cfg.hidden_dim * cfg.head_dim);
            w.extent = cfg.extent(i);
            if w.rel_bank.len() != cfg.d_rel * w.extent {
                return Err(GgufError::Io(std::io::Error::other(format!(
                    "{b}.attn_rel_proj.weight is {} elements, expected d_rel*ext = {}",
                    w.rel_bank.len(),
                    cfg.d_rel * w.extent
                ))));
            }

            let mut ffn = LayerFfn::default();
            if cfg.is_sparse(i) {
                w.router = get(&format!("{b}.ffn_gate_inp.weight"))?.into();
                w.router_bias = get(&format!("{b}.exp_probs_b.bias"))?.into();
                ffn.shexp_gate = get(&format!("{b}.ffn_gate_shexp.weight"))?;
                ffn.shexp_up = get(&format!("{b}.ffn_up_shexp.weight"))?;
                ffn.shexp_down = get(&format!("{b}.ffn_down_shexp.weight"))?;
            } else {
                ffn.ffn_gate = get(&format!("{b}.ffn_gate.weight"))?;
                ffn.ffn_up = get(&format!("{b}.ffn_up.weight"))?;
                ffn.ffn_down = get(&format!("{b}.ffn_down.weight"))?;
            }
            self.layers[i] = w;
            self.ffn[i] = ffn;
        }
        self.loaded = true;
        Ok(())
    }

    /// A fresh per-sequence state sized for this model.
    ///
    /// # Panics
    ///
    /// Panics if [`Self::load_all`] has not run — conv channel counts come
    /// from the loaded head geometry.
    #[must_use]
    pub fn new_state(&self) -> InklingState {
        assert!(self.loaded, "call load_all before new_state");
        let kv: Vec<usize> = self.layers.iter().map(|w| w.num_kv_heads).collect();
        InklingState::new(&self.config, &kv)
    }

    /// Runs `token_ids` through the whole model, advancing `state`, and returns
    /// the last position's logits sliced to the unpadded vocabulary.
    ///
    /// Handles prefill (`token_ids.len() > 1`) and decode (`== 1`) identically;
    /// the shortconv state and KV cache carry across calls.
    ///
    /// # Errors
    ///
    /// Returns `GgufError` if an expert slice cannot be read.
    ///
    /// # Panics
    ///
    /// Panics if [`Self::load_all`] has not run, or `token_ids` is empty.
    pub fn forward<R: Read + Seek, B: ComputeBackend>(
        &self,
        backend: &mut B,
        r: &mut R,
        file: &GgufFile,
        total_file_len: u64,
        state: &mut InklingState,
        token_ids: &[u32],
    ) -> Result<Vec<f32>, GgufError> {
        self.forward_traced(
            backend,
            r,
            file,
            total_file_len,
            state,
            token_ids,
            &mut NoTrace,
        )
    }

    /// [`Self::forward`], recording every intermediate into `trace` under the
    /// oracle's tag names.
    ///
    /// # Errors
    ///
    /// Returns `GgufError` if an expert slice cannot be read.
    ///
    /// # Panics
    ///
    /// Panics if [`Self::load_all`] has not run, or `token_ids` is empty.
    #[allow(clippy::too_many_arguments)] // file + reader + state + trace are all genuinely distinct
    pub fn forward_traced<R: Read + Seek, B: ComputeBackend, T: InklingTrace + ?Sized>(
        &self,
        backend: &mut B,
        r: &mut R,
        file: &GgufFile,
        total_file_len: u64,
        state: &mut InklingState,
        token_ids: &[u32],
        trace: &mut T,
    ) -> Result<Vec<f32>, GgufError> {
        let mut rows =
            self.forward_rows_traced(backend, r, file, total_file_len, state, token_ids, 1, trace)?;
        Ok(rows.pop().expect("a forward returns at least one row"))
    }

    /// [`Self::forward_traced`], returning the logits of the **last
    /// `want_rows`** positions instead of only the last one — the speculative
    /// verify step's forward (see [`speculative::SpeculativeDecoder`]).
    ///
    /// # Errors
    ///
    /// Returns `GgufError` if an expert slice cannot be read.
    ///
    /// # Panics
    ///
    /// Panics if [`Self::load_all`] has not run, or `token_ids` is empty.
    #[allow(clippy::too_many_arguments)] // file + reader + state + trace are all genuinely distinct
    pub fn forward_rows_traced<R: Read + Seek, B: ComputeBackend, T: InklingTrace + ?Sized>(
        &self,
        backend: &mut B,
        r: &mut R,
        file: &GgufFile,
        total_file_len: u64,
        state: &mut InklingState,
        token_ids: &[u32],
        want_rows: usize,
        trace: &mut T,
    ) -> Result<Vec<Vec<f32>>, GgufError> {
        assert!(self.loaded, "call load_all before forward");
        let mut weights = InMemoryWeights {
            model: self,
            reader: RefCell::new(r),
            file,
            total_file_len,
            current: 0,
        };
        // The tiny model's weights are all `Mat::F32`, so nothing ever
        // reaches this cache; it exists only to satisfy the shared body's
        // signature, and a zero budget makes that explicit.
        let mut cache = ExpertGpuCache::new(0);
        forward_impl(
            &self.config,
            &mut weights,
            backend,
            &mut cache,
            state,
            token_ids,
            want_rows,
            trace,
        )
    }

    fn expert_tensor(&self, layer: usize, infix: &str) -> Result<&TensorInfo, GgufError> {
        self.experts_by_layer[layer]
            .iter()
            .find(|t| t.name.contains(infix))
            .ok_or_else(|| {
                GgufError::Io(std::io::Error::other(format!(
                    "layer {layer} has no {infix} tensor"
                )))
            })
    }
}

/// [`InklingWeights`] over an [`InklingModel`] whose resident block is already
/// dequantized in RAM — the tiny oracle model's path, unchanged in behaviour
/// by the streaming refactor.
///
/// The routed experts are still read from the file per selection, so the
/// reader lives here behind a `RefCell`: every other accessor is `&self`, and
/// making this one the exception would force the whole trait to `&mut self`
/// and stop the forward body from holding a borrowed `&LayerWeights`.
struct InMemoryWeights<'a, R: Read + Seek> {
    model: &'a InklingModel,
    reader: RefCell<&'a mut R>,
    file: &'a GgufFile,
    total_file_len: u64,
    current: usize,
}

impl<R: Read + Seek> InklingWeights for InMemoryWeights<'_, R> {
    fn load_layer(&mut self, layer: usize) -> Result<(), GgufError> {
        self.current = layer;
        Ok(())
    }

    fn layer(&self) -> &LayerWeights {
        &self.model.layers[self.current]
    }

    fn peek_layer(&self, layer: usize) -> Option<&LayerWeights> {
        // Every layer is resident here, so the lookahead never misses.
        self.model.layers.get(layer)
    }

    fn embed_row(&self, id: u32) -> Result<Vec<f32>, GgufError> {
        let d = self.model.config.hidden_dim;
        let start = id as usize * d;
        Ok(self.model.token_embd[start..start + d].to_vec())
    }

    fn token_embd_norm(&self) -> &[f32] {
        &self.model.token_embd_norm
    }

    fn output_norm(&self) -> &[f32] {
        &self.model.output_norm
    }

    fn ffn_mat(&self, layer: usize, part: FfnPart, slot: FfnSlot) -> Result<Mat, GgufError> {
        let ffn = &self.model.ffn[layer];
        let cfg = &self.model.config;
        let (d, i_dim) = (cfg.hidden_dim, cfg.expert_ffn_dim);
        match slot {
            FfnSlot::Dense => Ok(Mat::F32(match part {
                FfnPart::Gate => ffn.ffn_gate.clone(),
                FfnPart::Up => ffn.ffn_up.clone(),
                FfnPart::Down => ffn.ffn_down.clone(),
            })),
            FfnSlot::Shared(j) => {
                let packed = match part {
                    FfnPart::Gate => &ffn.shexp_gate,
                    FfnPart::Up => &ffn.shexp_up,
                    FfnPart::Down => &ffn.shexp_down,
                };
                Ok(Mat::F32(
                    packed[j * i_dim * d..(j + 1) * i_dim * d].to_vec(),
                ))
            }
            FfnSlot::Routed(e) => {
                let tensor = self.model.expert_tensor(layer, part.infix(slot))?;
                let mut r = self.reader.borrow_mut();
                inkwell_gguf::read_and_dequantize_expert_slice(
                    &mut **r,
                    self.file,
                    tensor,
                    e,
                    self.total_file_len,
                )
                .map(Mat::F32)
            }
        }
    }

    fn output_logits<B: ComputeBackend>(
        &self,
        backend: &mut B,
        _cache: &mut ExpertGpuCache,
        scaled: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, GgufError> {
        let cfg = &self.model.config;
        Ok(inkwell_core::backend_linear(
            backend,
            scaled,
            &self.model.output,
            rows,
            cfg.hidden_dim,
            cfg.vocab_size,
        ))
    }
}

#[cfg(test)]
mod tests;
