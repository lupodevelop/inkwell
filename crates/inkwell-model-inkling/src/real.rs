//! Loading Inkling's resident block from the real, multi-shard GGUF file,
//! through
//! [`inkwell_gguf::GgufSplit`].
//!
//! **Materialization strategy.** The resident block is ~4.19 GB *quantized*.
//! `InklingModel::load_all` (used by the tiny test model) dequantizes every
//! resident tensor to `f32` and holds all of them at once — the right choice
//! for a model whose whole resident block is a few KB, but on the real file
//! that would mean holding roughly:
//!
//! - `token_embd.weight` + `output.weight` (`Q4_K`, [4096, 201024] each):
//!   ~3.3 GB `f32` apiece, ~6.6 GB combined — explicitly forbidden by the
//!   task brief.
//! - Attention (`Q5_K`/`Q6_K`, 42 layers): ~7 GB `f32`.
//! - Shared experts (`Q5_K`/`Q6_K`, 2/layer × 42 layers): ~8.5 GB `f32`.
//! - Dense FFN + shortconv + router: ~2.3 GB `f32`.
//!
//! Summed, that is **~24 GB** of `f32` — four to six times this machine's
//! 16 GB, even before the 70 GB of routed experts. Eagerly dequantizing the
//! *whole* resident block and holding it all at once is not viable here,
//! not just for the two embedding matrices the task brief calls out.
//!
//! The strategy this module implements: **check one tensor at a time, keep
//! none of them**. [`check_resident_tensor`] dequantizes exactly one
//! (small: attention/router/shortconv/FFN tensors are tens of MB in `f32`
//! at most) tensor, computes finite/min/max/mean, and returns only that
//! summary — the dequantized `Vec<f32>` is dropped before the next tensor is
//! read. [`check_matrix_rows`] does the same for `token_embd`/`output`, but
//! reads only the requested *rows* via
//! [`inkwell_gguf::GgufSplit::read_and_dequantize_matrix_row`], never the
//! ~823M-element whole tensor. Peak RSS is bounded by the single largest
//! tensor or row batch in flight, not by the resident block's total size.
//!
//! This also surfaces a real finding beyond what the header analysis (which
//! only weighed *quantized* residency) predicted: even the "always
//! resident" block cannot be held fully dequantized on this machine. A real
//! decode path needs either quantized-native compute kernels (as
//! `inkwell-backend-metal` already has for streamed experts) or the same
//! per-layer streaming-and-discard shape this module uses for verification,
//! applied to the forward pass too — an open question for the tasks after
//! this one (J3/J4), not resolved here.
//!
//! **J4 took the second branch, J3 took the first.** J4's
//! [`StreamingInkling`] streamed and dequantized every weight per token —
//! correct, and 21 s/token. J3 replaced the dequantization with the
//! quantized-native kernels: the `f32` matrix is never built anywhere, and
//! the still-quantized bytes stay resident in an
//! [`inkwell_core::ExpertGpuCache`] instead of being re-read. The
//! per-tensor sanity helpers above are unchanged and still dequantize
//! one-at-a-time, because their job is to *inspect* the numbers; the
//! forward path no longer does.

use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

use inkwell_core::{
    ComputeBackend, ExpertGpuCache, GpuBytes, GpuBytesPool, ModelArchitecture as _,
};
use inkwell_gguf::{ExpertPrefetcher, GgmlType, GgufError, GgufFile, GgufSplit};

use crate::{
    FfnPart, FfnSlot, InklingConfig, InklingState, InklingTrace, InklingWeights, LayerWeights,
    NoTrace,
};

/// Sanity summary for one dequantized tensor (or row batch), computed and
/// kept instead of the (potentially large) `f32` data itself.
#[derive(Debug, Clone)]
pub struct TensorSanity {
    pub name: String,
    pub shape: Vec<u64>,
    pub ggml_type: GgmlType,
    /// Element count actually dequantized (the whole tensor, or just the
    /// sampled rows for `token_embd`/`output`).
    pub count: usize,
    /// `false` if any dequantized value was NaN or +/-Inf.
    pub finite: bool,
    pub min: f32,
    pub max: f32,
    pub mean: f32,
}

fn summarize(name: &str, shape: Vec<u64>, ggml_type: GgmlType, values: &[f32]) -> TensorSanity {
    let finite = values.iter().all(|v| v.is_finite());
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    for &v in values {
        if v.is_finite() {
            min = min.min(v);
            max = max.max(v);
        }
        sum += f64::from(v);
    }
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    let mean = (sum / (values.len().max(1) as f64)) as f32;
    TensorSanity {
        name: name.to_string(),
        shape,
        ggml_type,
        count: values.len(),
        finite,
        min,
        max,
        mean,
    }
}

/// Dequantizes exactly one resident tensor, summarizes it, and drops the
/// dequantized data before returning — the caller never holds more than one
/// tensor's `f32` bytes at a time.
///
/// # Errors
///
/// Returns `GgufError::TensorNotFound` if `name` isn't indexed by `split`,
/// or `GgufError::UnsupportedDequant`/I/O errors from the underlying read.
pub fn check_resident_tensor(split: &GgufSplit, name: &str) -> Result<TensorSanity, GgufError> {
    let tensor_ref = split
        .tensor(name)
        .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
    let shape = tensor_ref.info.shape.clone();
    let ggml_type = tensor_ref.info.ggml_type;
    let values = split.read_and_dequantize_tensor(name)?;
    Ok(summarize(name, shape, ggml_type, &values))
}

/// [`check_resident_tensor`] for `token_embd.weight`/`output.weight`:
/// dequantizes only `row_indices`, never the whole ~823M-element matrix.
///
/// # Errors
///
/// Returns `GgufError::TensorNotFound`, `GgufError::NotMatrixShaped`,
/// `GgufError::RowIndexOutOfRange`, or an I/O error — see
/// [`inkwell_gguf::GgufSplit::read_and_dequantize_matrix_row`].
pub fn check_matrix_rows(
    split: &GgufSplit,
    name: &str,
    row_indices: &[usize],
) -> Result<TensorSanity, GgufError> {
    let tensor_ref = split
        .tensor(name)
        .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
    let shape = tensor_ref.info.shape.clone();
    let ggml_type = tensor_ref.info.ggml_type;
    let row_len = usize::try_from(shape.first().copied().unwrap_or(0)).unwrap_or(0);
    let mut values = Vec::with_capacity(row_indices.len() * row_len);
    for &idx in row_indices {
        values.extend(split.read_and_dequantize_matrix_row(name, idx)?);
    }
    Ok(summarize(name, shape, ggml_type, &values))
}

/// Every per-layer resident tensor name for `layer`, mirroring
/// `InklingModel::load_all`'s per-layer tensor set — names only, so a caller
/// can check them one at a time via [`check_resident_tensor`] instead of
/// loading the whole layer at once.
#[must_use]
pub fn resident_layer_tensor_names(cfg: &InklingConfig, layer: usize) -> Vec<String> {
    let b = format!("blk.{layer}");
    let mut names = vec![
        format!("{b}.attn_norm.weight"),
        format!("{b}.ffn_norm.weight"),
        format!("{b}.attn_q.weight"),
        format!("{b}.attn_k.weight"),
        format!("{b}.attn_v.weight"),
        format!("{b}.attn_r.weight"),
        format!("{b}.attn_output.weight"),
        format!("{b}.attn_q_norm.weight"),
        format!("{b}.attn_k_norm.weight"),
        format!("{b}.attn_rel_proj.weight"),
        format!("{b}.shortconv_k.weight"),
        format!("{b}.shortconv_v.weight"),
        format!("{b}.shortconv_attn.weight"),
        format!("{b}.shortconv_mlp.weight"),
        format!("{b}.ffn_gscale.weight"),
    ];
    if cfg.is_sparse(layer) {
        names.push(format!("{b}.ffn_gate_inp.weight"));
        names.push(format!("{b}.exp_probs_b.bias"));
        names.push(format!("{b}.ffn_gate_shexp.weight"));
        names.push(format!("{b}.ffn_up_shexp.weight"));
        names.push(format!("{b}.ffn_down_shexp.weight"));
    } else {
        names.push(format!("{b}.ffn_gate.weight"));
        names.push(format!("{b}.ffn_up.weight"));
        names.push(format!("{b}.ffn_down.weight"));
    }
    names
}

/// The two top-level resident tensors that are *not* `token_embd`/`output`
/// — small `F32` norms, safe to dequantize fully.
#[must_use]
pub fn resident_top_level_norm_names() -> [&'static str; 2] {
    ["token_embd_norm.weight", "output_norm.weight"]
}

/// Default byte budget for the [`ExpertGpuCache`] a
/// [`StreamingInkling::forward`] call is given, derived from physical RAM
/// rather than hardcoded — the same rule `inkwell-cli`'s `budget_defaults`
/// applies to North-Mini's expert cache (a quarter of physical RAM, capped
/// at 4 GiB), so the two models size their caches the same way on the same
/// machine. `INKWELL_INKLING_CACHE_BYTES` overrides it.
///
/// On Metal the cached bytes are registered no-copy, so this budget bounds
/// *process* RSS, not a separate GPU pool. It is the budget for the whole
/// weight working set, which is why callers should size the
/// [`ExpertGpuCache`] with [`StreamingInkling::device_cache_budget_bytes`]
/// instead of this: that subtracts the `f32` tensors the model keeps
/// outside the cache. What the cache itself holds is now counted exactly —
/// `ExpertGpuCache` asks the backend for each handle's real device length,
/// so a format the backend has to dequantize is charged its `f32` size, not
/// its packed size. The remaining caveat is that an entry is never evicted
/// while pinned, so a single layer's working set can transiently exceed the
/// budget.
/// Three quarters of a separate device pool's free bytes, the rest left for
/// the KV cache, activations and per-call buffers; `host_budget` when the
/// backend reports no separate pool.
fn budget_for_device_pool(device_free: Option<usize>, host_budget: usize) -> usize {
    device_free.map_or(host_budget, |free| free / 4 * 3)
}

#[must_use]
pub fn adaptive_cache_budget_bytes() -> usize {
    const CAP: usize = 4 * 1024 * 1024 * 1024;
    const FALLBACK_PHYS: usize = 16 * 1024 * 1024 * 1024;
    if let Ok(raw) = std::env::var("INKWELL_INKLING_CACHE_BYTES")
        && let Ok(v) = raw.trim().parse::<usize>()
    {
        return v;
    }
    let phys = physical_ram_bytes().unwrap_or(FALLBACK_PHYS);
    (phys / 4).min(CAP)
}

#[cfg(target_os = "macos")]
fn physical_ram_bytes() -> Option<usize> {
    // `sysctl` the boring way: the workspace denies `unsafe_code`, so no
    // direct `sysctlbyname` FFI.
    std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .and_then(|s| s.trim().parse().ok())
}

#[cfg(not(target_os = "macos"))]
fn physical_ram_bytes() -> Option<usize> {
    None
}

/// The real Inkling-Small, run on **natively quantized weights**.
///
/// The resident block is 4.19 GB quantized but ~24 GB as `f32` (see this
/// module's header), so it can never be held dequantized on a 16 GB
/// machine. J4's first correct token worked around that by re-reading and
/// re-dequantizing every weight for every token — 21 s/token. J3 removes
/// both halves of that cost instead of the RAM:
///
/// - **Nothing large is dequantized.** Every big matrix
///   (`attn_{q,k,v,r,output}`, the dense FFN, both shared experts, the
///   routed experts, `output.weight`) is handed to the forward body as a
///   `crate::Mat::Quant` — a *name*, not data — and multiplied by the
///   backend's fused dequant-and-GEMV kernel straight out of its GGUF block
///   layout. The `f32` matrix is never built, on the CPU or the GPU.
/// - **Nothing large is re-read.** Those still-quantized bytes are
///   registered as device buffers and kept in an
///   [`inkwell_core::ExpertGpuCache`] under a byte budget, so a weight used
///   on every token is read from disk once, not once per token. On Metal
///   the registration is no-copy, so the cache's bytes *are* the process's
///   bytes: one budget, not two.
/// - **The small `f32` tensors stay resident.** The per-layer norms,
///   shortconv kernels, relative-position bank and router
///   (`ffn_gate_inp`, 4.2 MB/layer and by far the largest of them) are
///   `F32` in the file and used on the CPU; all 42 layers' worth is ~180 MB,
///   so they are dequantized once at first touch and kept.
///
/// What is still streamed per token is the routed experts: 6 of 256 per
/// layer, ~6.5 MB quantized each, whose 70 GB cannot be resident by any
/// budget. They go through the same cache and the same kernels; the LFRU
/// order is what decides which of them survive between tokens.
///
/// The arithmetic is not duplicated: `crate::forward_impl` is the same
/// forward body the tiny model runs against the colibrì oracle fixtures, and
/// this type only answers its questions about where the numbers live.
pub struct StreamingInkling {
    config: InklingConfig,
    /// Shared, because the background route predictor resolves expert slice
    /// locations out of the same tensor index this thread reads. An `Arc`,
    /// not a second index: `GgufSplit` is names and offsets, no weights.
    split: Arc<GgufSplit>,
    /// `(num_heads, num_kv_heads)` per layer, from `attn_q`/`attn_k` shapes
    /// (the O2 resolution — GGUF exposes only one `head_count_kv`).
    heads: Vec<(usize, usize)>,
    token_embd_norm: Vec<f32>,
    output_norm: Vec<f32>,
    /// Per layer, filled on first touch and then kept: the small `F32`
    /// tensors as data, the big quantized ones as [`crate::Mat::Quant`]
    /// references. ~180 MB for all 42 layers, dominated by the routers.
    layers: Vec<Option<LayerWeights>>,
    current_layer: usize,
    /// Cumulative cost of the disk half of the work: wall time and bytes
    /// moved by [`InklingWeights::quant_bytes`], i.e. device-cache misses
    /// only. Recorded so the split between "waiting for the file" and
    /// "waiting for the GPU" is measured rather than argued about.
    /// `Cell` because every trait accessor is `&self` by design.
    read_micros: std::cell::Cell<u64>,
    read_bytes: std::cell::Cell<u64>,
    reads: std::cell::Cell<u64>,
    /// Speculative reader for the routed experts a layer's router is
    /// predicted to pick, started at layer entry so its disk time overlaps
    /// that layer's attention block. [`None`] only if
    /// `INKWELL_EXPERT_PREFETCH=0` turned it off; see
    /// [`crate::speculative_expert_keys`] for why it cannot affect output or
    /// device residency.
    prefetch: Option<Arc<ExpertPrefetcher>>,
    /// The thread that runs the speculative route prediction and its
    /// queueing, started on the first handoff because it needs the caller's
    /// device-cache [`inkwell_core::ResidencyView`] — which only exists once a forward
    /// pass is under way. [`None`] inside the `OnceLock` means the thread
    /// could not be spawned, or there is no reader to feed.
    ///
    /// One predictor per model: it binds to the residency view of the first
    /// cache it sees, which is also the only cache a decode run has.
    predictor: std::sync::OnceLock<Option<crate::route_predict::RoutePredictor>>,
    /// Whether the route prediction runs on the predictor thread (the
    /// default) or inline on the decode thread, as it did before the handoff
    /// existed. `INKWELL_ROUTE_PREDICT_ASYNC=0` at open time, or
    /// [`Self::set_async_route_prediction`], selects the inline shape — the
    /// A/B baseline, and what tests compare against. Either way the same
    /// prediction, the same keys, the same reader.
    async_prediction: bool,
    /// Whether the second, further-ahead speculation round runs — layer
    /// `L+1`'s route predicted from layer `L`'s post-attention residual, on
    /// top of the early round at `L+1`'s own entry.
    /// `INKWELL_PREFETCH_LOOKAHEAD=0` at open time, or
    /// [`Self::set_route_lookahead`], turns it off; that is the A/B baseline.
    lookahead: bool,
    /// Monotone speculation round number, incremented once per early round —
    /// i.e. once per sparse layer per token.
    ///
    /// It is the whole two-round bookkeeping. A round's reads land tagged
    /// with the round number of the layer that will consume them: the early
    /// round at layer `L` tags `n`, and the lookahead round submitted from
    /// `L` tags `n + 1`, which is precisely the number `L+1`'s own early round
    /// will take (sparse layers are contiguous — `is_sparse` is `layer >=
    /// dense_block_count` — so the next layer with a round *is* `L+1`). Both
    /// rounds submitted while `L` runs clear everything older than `n`, so
    /// `L`'s bytes survive until `L`'s FFN has had them and `L+1`'s survive
    /// until `L+1`'s early round moves the line forward. Monotone across
    /// tokens, so a token boundary needs no special case: the previous
    /// token's leftovers are simply older.
    ///
    /// `Cell` because every trait accessor is `&self`; nothing here crosses a
    /// thread — the numbers are computed on the decode thread and handed to
    /// the predictor inside the round.
    round_seq: std::cell::Cell<u64>,
}

/// Fallback landing budget when the model's own expert slice lengths can't
/// be read — one layer's speculation at a plausible size, not a guess at
/// what the machine can spare.
const FALLBACK_LANDING_BYTES: usize = 64 * 1024 * 1024;

/// How many prediction rounds may be landed at once: the layer now running
/// and the one the lookahead round is a layer ahead of. Anything older has
/// been cleared by [`ExpertPrefetcher::clear_landing_before`], anything newer
/// has not been submitted.
const LIVE_SPECULATION_ROUNDS: usize = 2;

/// How much RAM the speculative reader may hold in landed-but-unconsumed
/// reads: [`LIVE_SPECULATION_ROUNDS`] prediction rounds, each the
/// `experts_used` predicted experts' gate + up + down slices, measured from
/// the file itself. ~10 MB on the real model.
///
/// Sized from the model rather than from the machine on purpose. Speculation
/// is only allowed to move a read earlier in time; the steady-state
/// footprint stays whatever the [`ExpertGpuCache`] budget says, and the
/// landing area's own ceiling is the live rounds' worth because
/// [`ExpertPrefetcher::clear_landing_before`] frees every spent round at the
/// start of the next one. It has to cover *both* live rounds: sized for one,
/// the lookahead round's reads would be admitted only to push the running
/// layer's out — or, worse, be dropped on arrival and re-read on demand,
/// which is the cost of the feature with none of the benefit.
fn speculation_landing_budget(config: &InklingConfig, split: &GgufSplit) -> usize {
    let Some(layer) = (0..config.num_layers).find(|&l| config.is_sparse(l)) else {
        return FALLBACK_LANDING_BYTES;
    };
    let per_expert: usize = [FfnPart::Gate, FfnPart::Up, FfnPart::Down]
        .into_iter()
        .map(|part| {
            let name = crate::ffn_tensor_name(layer, part, FfnSlot::Routed(0));
            split
                .expert_slice_location(&name, 0)
                .map_or(0, |location| location.len)
        })
        .sum();
    if per_expert == 0 {
        return FALLBACK_LANDING_BYTES;
    }
    per_expert
        .saturating_mul(config.experts_used)
        .saturating_mul(LIVE_SPECULATION_ROUNDS)
        .saturating_mul(MAX_SPECULATED_ROWS)
}

/// How many rows of one forward a prediction round is allowed to warm at
/// once. A multi-row forward routes every row, so its round asks for up to
/// this many times a decode round's experts, and a landing area sized for
/// one row would admit the first row's reads and drop the rest — paying the
/// bandwidth and keeping none of the benefit.
///
/// A ceiling, not a footprint: the landing area only ever holds what a round
/// actually landed and has not been consumed, so decode (`rows == 1`) sits at
/// the same ~10 MB it did before. Beyond this many rows the extra reads are
/// dropped on arrival and read on demand, exactly as they were when
/// speculation was off for multi-row forwards entirely.
const MAX_SPECULATED_ROWS: usize = 8;

impl StreamingInkling {
    /// Opens the split set starting at `first_shard` and reads only the two
    /// top-level `F32` norms; every other weight is read on demand.
    ///
    /// # Errors
    ///
    /// Returns `GgufError` if the shards can't be opened or indexed, if
    /// shard 1's metadata is missing a required `inkling.*` key, or if a
    /// required tensor is absent.
    pub fn open(first_shard: impl AsRef<Path>) -> Result<Self, GgufError> {
        let first_shard = first_shard.as_ref();
        // Metadata-only parse: shard 1 carries all 60 KVs and zero tensors.
        // Dropped again before any weight is read, so the ~50 MB of tokenizer
        // vocab/merges it holds is not resident during the forward pass.
        let config = {
            let f = std::fs::File::open(first_shard)?;
            let header = GgufFile::parse(BufReader::new(f))?;
            let model = crate::InklingModel::from_gguf(&header)
                .map_err(|e| GgufError::Io(std::io::Error::other(e.to_string())))?;
            model.config().clone()
        };

        let split = GgufSplit::open(first_shard)?;

        let mut heads = Vec::with_capacity(config.num_layers);
        for layer in 0..config.num_layers {
            let out_dim = |name: &str| -> Result<usize, GgufError> {
                let t = split
                    .tensor(name)
                    .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
                let d = t.info.shape.get(1).copied().unwrap_or(0);
                Ok(usize::try_from(d).unwrap_or(0) / config.head_dim)
            };
            heads.push((
                out_dim(&format!("blk.{layer}.attn_q.weight"))?,
                out_dim(&format!("blk.{layer}.attn_k.weight"))?,
            ));
        }

        let num_layers = config.num_layers;
        let token_embd_norm = split.read_and_dequantize_tensor("token_embd_norm.weight")?;
        let output_norm = split.read_and_dequantize_tensor("output_norm.weight")?;

        // On by default since the interleaved A/B (-10.8%, landing area
        // bounded to one prediction round, ~5 MB); `INKWELL_EXPERT_PREFETCH=0`
        // turns it off, which is also how the A/B baseline runs. A reader
        // that fails to start is not fatal — every read it would have
        // served is still served by the demand path.
        let prefetch = (std::env::var_os("INKWELL_EXPERT_PREFETCH") != Some("0".into()))
            .then(|| {
                ExpertPrefetcher::new_shards(
                    split.shard_paths(),
                    &GpuBytesPool::default(),
                    speculation_landing_budget(&config, &split),
                )
                .ok()
            })
            .flatten();

        Ok(Self {
            config,
            split: Arc::new(split),
            heads,
            token_embd_norm,
            output_norm,
            layers: (0..num_layers).map(|_| None).collect(),
            current_layer: 0,
            read_micros: std::cell::Cell::new(0),
            read_bytes: std::cell::Cell::new(0),
            reads: std::cell::Cell::new(0),
            prefetch,
            predictor: std::sync::OnceLock::new(),
            async_prediction: std::env::var_os("INKWELL_ROUTE_PREDICT_ASYNC") != Some("0".into()),
            lookahead: std::env::var_os("INKWELL_PREFETCH_LOOKAHEAD") != Some("0".into()),
            round_seq: std::cell::Cell::new(0),
        })
    }

    /// The speculative reader, unless `INKWELL_EXPERT_PREFETCH=0` disabled it, so
    /// a harness can print its `issued`/`consumed`/`wait_micros` counters
    /// alongside the run's timings.
    #[must_use]
    pub fn prefetcher(&self) -> Option<&Arc<ExpertPrefetcher>> {
        self.prefetch.as_ref()
    }

    /// The background route predictor, started on first use against
    /// `resident` — the caller's device-cache residency mirror, the one
    /// thing the predictor thread has to read across threads.
    ///
    /// [`None`] when there is no speculative reader to feed
    /// (`INKWELL_EXPERT_PREFETCH=0`) or the thread could not be spawned;
    /// both mean "predict nothing", never an error, because every read the
    /// prediction would have started is still made by the demand path.
    fn route_predictor(
        &self,
        resident: &Arc<inkwell_core::ResidencyView>,
    ) -> Option<&crate::route_predict::RoutePredictor> {
        self.predictor
            .get_or_init(|| {
                let prefetch = self.prefetch.as_ref()?;
                crate::route_predict::RoutePredictor::spawn(
                    self.config.clone(),
                    Arc::clone(&self.split),
                    Arc::clone(prefetch),
                    Arc::clone(resident),
                )
            })
            .as_ref()
    }

    /// One speculation round, on the predictor thread or inline, whichever
    /// [`Self::set_async_route_prediction`] selected. Shared by both rounds:
    /// the early one and the lookahead one differ only in which layer's
    /// `params` they run, on which residual, under which round numbers — the
    /// prediction, the keys and the reader are the same.
    fn submit_round(
        &self,
        layer: usize,
        x: &[f32],
        params: crate::RouterParams,
        resident: &Arc<inkwell_core::ResidencyView>,
        tag: u64,
        clear_before: u64,
    ) {
        if !self.async_prediction {
            // The pre-handoff shape, kept for A/B: identical work, on this
            // thread, in front of the attention it was meant to overlap.
            if let Some(prefetch) = &self.prefetch {
                let ctx = crate::route_predict::PredictCtx {
                    config: &self.config,
                    split: &self.split,
                    prefetch,
                    resident,
                };
                crate::route_predict::predict_and_queue(&ctx, layer, x, &params, tag, clear_before);
            }
            return;
        }
        let Some(predictor) = self.route_predictor(resident) else {
            return;
        };
        // Everything this thread does for the prediction: three `Arc`
        // clones and one 16 KB row copy into a bounded queue. The router
        // matvec, the slice `stat`s and the queueing all happen on the
        // predictor thread while this thread runs the layer's attention.
        predictor.submit(layer, x, params, tag, clear_before);
    }

    /// Runs the second, further-ahead speculation round (`true`, the default)
    /// or only the early one (`false`, the A/B baseline —
    /// `INKWELL_PREFETCH_LOOKAHEAD=0` selects it at open time).
    ///
    /// Like every other speculation switch here it cannot change what the
    /// model outputs: see `crate::route_predict`.
    pub fn set_route_lookahead(&mut self, on: bool) {
        self.lookahead = on;
    }

    /// Runs the speculative route prediction on the predictor thread (`true`,
    /// the default) or inline on the calling thread (`false`).
    ///
    /// The inline shape is the pre-handoff baseline, kept for A/B and for
    /// tests that need the two paths' requests side by side without racing
    /// them. It cannot change what the model outputs either way — see
    /// `crate::route_predict`.
    pub fn set_async_route_prediction(&mut self, on: bool) {
        self.async_prediction = on;
    }

    /// Blocks until the background route predictor has drained every round
    /// handed to it. Nothing on the decode path calls this — waiting for the
    /// predictor is what this design exists to avoid — it is for tests and
    /// harnesses that need to compare against the inline path without
    /// racing it.
    pub fn wait_for_route_predictions(&self) {
        if let Some(Some(predictor)) = self.predictor.get() {
            predictor.wait_idle();
        }
    }

    /// `(prediction rounds queued, rounds dropped because the predictor was
    /// behind)`. A dropped round costs nothing but the overlap it would have
    /// bought; see `crate::route_predict`.
    #[must_use]
    pub fn route_prediction_counters(&self) -> (u64, u64) {
        match self.predictor.get() {
            Some(Some(predictor)) => predictor.counters(),
            _ => (0, 0),
        }
    }

    #[must_use]
    pub fn config(&self) -> &InklingConfig {
        &self.config
    }

    #[must_use]
    pub fn split(&self) -> &GgufSplit {
        &self.split
    }

    /// Bytes this model keeps as **CPU-side `f32`**, outside any
    /// [`ExpertGpuCache`] budget: the per-layer norms, per-head QK norms,
    /// `attn_rel_proj` bank, the four shortconv kernels, `ffn_gscale`, the
    /// router (`ffn_gate_inp`, 4.2 MB a layer and the bulk of the total)
    /// and its bias, plus the two top-level norms.
    ///
    /// Computed from the tensor index — shapes only, no data read — so it
    /// is known before the first weight is touched, and it is the *steady*
    /// figure: `InklingWeights::load_layer` fills these in on first touch
    /// and never drops them, so after one full forward pass the process
    /// holds all of it.
    ///
    /// These stay `f32` on purpose. They are consumed by CPU code
    /// (normalization, shortconv, the router's top-k scan) where `f32` is
    /// what the arithmetic wants, and the router in particular sums each
    /// row sequentially because reassociating that sum reorders experts at
    /// the top-k boundary and changes which experts run. So this is not
    /// waste to be removed by a kernel; it is a real, permanent claim on
    /// RAM, and the honest thing is to subtract it from the device cache's
    /// budget rather than let it sit outside every accounting.
    #[must_use]
    pub fn cpu_resident_f32_bytes(&self) -> usize {
        let mut total = 0usize;
        let mut add = |name: &str| {
            if let Some(t) = self.split.tensor(name) {
                total = total.saturating_add(
                    usize::try_from(t.info.element_count())
                        .unwrap_or(0)
                        .saturating_mul(std::mem::size_of::<f32>()),
                );
            }
        };
        for name in resident_top_level_norm_names() {
            add(name);
        }
        for layer in 0..self.config.num_layers {
            let b = format!("blk.{layer}");
            for suffix in [
                "attn_norm.weight",
                "ffn_norm.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "attn_rel_proj.weight",
                "shortconv_k.weight",
                "shortconv_v.weight",
                "shortconv_attn.weight",
                "shortconv_mlp.weight",
                "ffn_gscale.weight",
                // Absent on dense layers; `add` skips what the index does
                // not have.
                "ffn_gate_inp.weight",
                "exp_probs_b.bias",
            ] {
                add(&format!("{b}.{suffix}"));
            }
        }
        total
    }

    /// The byte budget to give the [`ExpertGpuCache`] on this machine:
    /// [`adaptive_cache_budget_bytes`] minus what this model holds outside
    /// the cache ([`Self::cpu_resident_f32_bytes`]).
    ///
    /// `adaptive_cache_budget_bytes` is a claim about the *process* — a
    /// quarter of physical RAM — so anything the process holds for weights
    /// and the cache cannot see has to come out of it, or the budget bounds
    /// a proxy instead of the machine. On an 8 GB machine that difference
    /// is the difference between running and being killed for memory
    /// pressure.
    #[must_use]
    pub fn device_cache_budget_bytes(&self) -> usize {
        adaptive_cache_budget_bytes().saturating_sub(self.cpu_resident_f32_bytes())
    }

    /// [`Self::device_cache_budget_bytes`] for a backend with a memory pool
    /// of its own (CUDA VRAM): the cache lives there, not in host RAM, so it
    /// is sized from that pool's free bytes instead. Unified memory keeps the
    /// host rule. `INKWELL_INKLING_CACHE_BYTES` overrides both.
    #[must_use]
    pub fn device_cache_budget_bytes_for<B: ComputeBackend>(&self, backend: &B) -> usize {
        let host = self.device_cache_budget_bytes();
        if std::env::var_os("INKWELL_INKLING_CACHE_BYTES").is_some() {
            return host;
        }
        budget_for_device_pool(backend.device_memory_free(), host)
    }

    /// `(reads, bytes, wall time)` spent servicing device-cache misses since
    /// the model was opened — the disk-to-RAM leg only, with no GPU time in
    /// it. Subtract two readings to get one token's share.
    #[must_use]
    pub fn read_stats(&self) -> (u64, u64, std::time::Duration) {
        (
            self.reads.get(),
            self.read_bytes.get(),
            std::time::Duration::from_micros(self.read_micros.get()),
        )
    }

    /// A fresh per-sequence state, sized from the per-layer KV head counts.
    #[must_use]
    pub fn new_state(&self) -> InklingState {
        let kv: Vec<usize> = self.heads.iter().map(|&(_, kv)| kv).collect();
        InklingState::new(&self.config, &kv)
    }

    /// Runs `token_ids` through the whole real model and returns the last
    /// position's logits, sliced to the unpadded vocabulary.
    ///
    /// `cache` holds the still-quantized device buffers between calls; its
    /// byte budget is the only thing bounding weight residency. Pass the
    /// same one across tokens — a fresh one re-reads all 4.19 GB.
    ///
    /// # Errors
    ///
    /// Returns `GgufError` if any tensor read or dequantization fails.
    pub fn forward<B: ComputeBackend>(
        &mut self,
        backend: &mut B,
        cache: &mut ExpertGpuCache,
        state: &mut InklingState,
        token_ids: &[u32],
    ) -> Result<Vec<f32>, GgufError> {
        self.forward_traced(backend, cache, state, token_ids, &mut NoTrace)
    }

    /// [`Self::forward`], recording intermediates into `trace`.
    ///
    /// # Errors
    ///
    /// Returns `GgufError` if any tensor read or dequantization fails.
    ///
    /// # Panics
    ///
    /// Panics if `token_ids` is empty.
    pub fn forward_traced<B: ComputeBackend, T: InklingTrace + ?Sized>(
        &mut self,
        backend: &mut B,
        cache: &mut ExpertGpuCache,
        state: &mut InklingState,
        token_ids: &[u32],
        trace: &mut T,
    ) -> Result<Vec<f32>, GgufError> {
        let mut rows = self.forward_rows_traced(backend, cache, state, token_ids, 1, trace)?;
        Ok(rows.pop().expect("a forward returns at least one row"))
    }

    /// [`Self::forward_traced`], returning the logits of the **last
    /// `want_rows`** positions rather than only the last — what a speculative
    /// verify step needs (see [`crate::speculative::SpeculativeDecoder`]).
    ///
    /// # Errors
    ///
    /// Returns `GgufError` if any tensor read or dequantization fails.
    pub fn forward_rows_traced<B: ComputeBackend, T: InklingTrace + ?Sized>(
        &mut self,
        backend: &mut B,
        cache: &mut ExpertGpuCache,
        state: &mut InklingState,
        token_ids: &[u32],
        want_rows: usize,
        trace: &mut T,
    ) -> Result<Vec<Vec<f32>>, GgufError> {
        let cfg = self.config.clone();
        let logits = crate::forward_impl(
            &cfg, self, backend, cache, state, token_ids, want_rows, trace,
        )?;
        // One decoded token = one LFRU decay step, and nothing this token
        // resolved needs to stay pinned once its logits exist.
        cache.unpin_all();
        cache.on_token();
        Ok(logits)
    }

    /// Every quantized weight this model needs on **every** token, as
    /// [`ExpertGpuCache`] keys: the five attention projections per layer,
    /// each sparse layer's two shared experts, each dense layer's FFN, and
    /// `output.weight`. The routed experts are deliberately absent — they
    /// are the streaming traffic.
    ///
    /// Names only, from the tensor index; nothing is read.
    #[must_use]
    pub fn resident_quant_keys(&self) -> Vec<inkwell_gguf::ExpertKey> {
        let cfg = &self.config;
        let mut keys = vec![crate::Mat::key("output.weight", None)];
        for layer in 0..cfg.num_layers {
            let b = format!("blk.{layer}");
            for suffix in ["attn_q", "attn_k", "attn_v", "attn_r", "attn_output"] {
                keys.push(crate::Mat::key(&format!("{b}.{suffix}.weight"), None));
            }
            for part in [FfnPart::Gate, FfnPart::Up, FfnPart::Down] {
                if cfg.is_sparse(layer) {
                    for j in 0..cfg.shared_experts {
                        keys.push(crate::Mat::key(
                            &Self::ffn_tensor_name(layer, part, FfnSlot::Shared(j)),
                            Some(j),
                        ));
                    }
                } else {
                    keys.push(crate::Mat::key(
                        &Self::ffn_tensor_name(layer, part, FfnSlot::Dense),
                        None,
                    ));
                }
            }
        }
        keys
    }

    /// Total device bytes [`Self::resident_quant_keys`] will occupy once all
    /// of them are cached, from the tensor index alone.
    ///
    /// The number a caller checks against [`Self::device_cache_budget_bytes`]
    /// before declaring the block resident: if it does not fit with room for
    /// a layer's routed slices on top, declaring it would only move the
    /// thrash, not remove it.
    #[must_use]
    pub fn resident_quant_bytes(&self) -> usize {
        let mut total = 0usize;
        for (name, slice) in self.resident_quant_keys() {
            let Some(t) = self.split.tensor(&name) else {
                continue;
            };
            // A 3D `[in, out, experts]` tensor is charged one expert's slice
            // per key, matching what the cache actually holds.
            let elements = if t.info.shape.len() >= 3 {
                let _ = slice;
                t.info
                    .shape
                    .first()
                    .copied()
                    .unwrap_or(0)
                    .saturating_mul(t.info.shape.get(1).copied().unwrap_or(0))
            } else {
                t.info.element_count()
            };
            total = total.saturating_add(
                inkwell_gguf::quantized_byte_len(t.info.ggml_type, elements)
                    .and_then(|b| usize::try_from(b).ok())
                    .unwrap_or(0),
            );
        }
        total
    }

    /// Declares [`Self::resident_quant_keys`] to `cache` as the block that
    /// must not be evicted for streaming routed experts.
    ///
    /// Call once, on the cache the forward passes will share. Without it,
    /// LFRU sees a per-token attention weight and a single-use routed slice
    /// as the same kind of entry, and the ~1.20 GiB of distinct experts each
    /// token pulls in evicts the permanent block continuously.
    pub fn declare_resident_weights(&self, cache: &mut ExpertGpuCache) {
        cache.mark_resident(self.resident_quant_keys());
    }

    /// The still-quantized `Mat` for a whole (2D) tensor, or one slice of an
    /// expert-packed (3D) one. `elements` counts *this* matrix, so the
    /// kernel's `buffer_len / row_bytes` row count comes out right for an
    /// expert slice as well as for a plain matrix.
    fn quant_mat(&self, name: &str, slice: Option<usize>) -> Result<crate::Mat, GgufError> {
        let t = self
            .split
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        let elements = match slice {
            // `[in, out, experts]`: one expert is in*out elements.
            Some(_) => t
                .info
                .shape
                .first()
                .copied()
                .unwrap_or(0)
                .saturating_mul(t.info.shape.get(1).copied().unwrap_or(0)),
            None => t.info.element_count(),
        };
        Ok(crate::Mat::Quant {
            name: name.to_string(),
            slice,
            ggml_type: t.info.ggml_type,
            elements,
        })
    }

    /// Name of the FFN tensor holding `part` for `slot` on `layer`.
    fn ffn_tensor_name(layer: usize, part: FfnPart, slot: FfnSlot) -> String {
        crate::ffn_tensor_name(layer, part, slot)
    }
}

impl InklingWeights for StreamingInkling {
    fn load_layer(&mut self, layer: usize) -> Result<(), GgufError> {
        self.current_layer = layer;
        if self.layers[layer].is_some() {
            return Ok(());
        }

        let cfg = &self.config;
        let b = format!("blk.{layer}");
        let get = |name: &str| self.split.read_and_dequantize_tensor(name);

        let mut w = LayerWeights {
            attn_norm: get(&format!("{b}.attn_norm.weight"))?,
            ffn_norm: get(&format!("{b}.ffn_norm.weight"))?.into(),
            // Names, not data: the five attention matrices are ~31 MB
            // quantized per layer and ~166 MB as `f32`, and go to the GPU
            // still packed.
            wq: self.quant_mat(&format!("{b}.attn_q.weight"), None)?,
            wk: self.quant_mat(&format!("{b}.attn_k.weight"), None)?,
            wv: self.quant_mat(&format!("{b}.attn_v.weight"), None)?,
            wr: self.quant_mat(&format!("{b}.attn_r.weight"), None)?,
            wo: self.quant_mat(&format!("{b}.attn_output.weight"), None)?,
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

        let (h, kv) = self.heads[layer];
        w.num_heads = h;
        w.num_kv_heads = kv;
        w.extent = cfg.extent(layer);
        if w.rel_bank.len() != cfg.d_rel * w.extent {
            return Err(GgufError::Io(std::io::Error::other(format!(
                "{b}.attn_rel_proj.weight is {} elements, expected d_rel*ext = {}",
                w.rel_bank.len(),
                cfg.d_rel * w.extent
            ))));
        }

        if cfg.is_sparse(layer) {
            w.router = get(&format!("{b}.ffn_gate_inp.weight"))?.into();
            w.router_bias = get(&format!("{b}.exp_probs_b.bias"))?.into();
        }

        self.layers[layer] = Some(w);
        Ok(())
    }

    fn layer(&self) -> &LayerWeights {
        self.layers[self.current_layer]
            .as_ref()
            .expect("load_layer runs before layer()")
    }

    fn peek_layer(&self, layer: usize) -> Option<&LayerWeights> {
        // `load_layer` keeps what it read, so from the second token on every
        // layer is here; on the first token the layers ahead are not, and the
        // cross-layer lookahead simply records nothing for them.
        self.layers.get(layer)?.as_ref()
    }

    fn embed_row(&self, id: u32) -> Result<Vec<f32>, GgufError> {
        self.split
            .read_and_dequantize_matrix_row("token_embd.weight", id as usize)
    }

    fn token_embd_norm(&self) -> &[f32] {
        &self.token_embd_norm
    }

    fn output_norm(&self) -> &[f32] {
        &self.output_norm
    }

    fn ffn_mat(&self, layer: usize, part: FfnPart, slot: FfnSlot) -> Result<crate::Mat, GgufError> {
        let name = Self::ffn_tensor_name(layer, part, slot);
        match slot {
            FfnSlot::Dense => self.quant_mat(&name, None),
            FfnSlot::Routed(e) => self.quant_mat(&name, Some(e)),
            FfnSlot::Shared(j) => self.quant_mat(&name, Some(j)),
        }
    }

    fn prefetch_enabled(&self) -> bool {
        self.prefetch.is_some()
    }

    fn prefetch_routed(&self, layer: usize, experts: &[u32], cache: &ExpertGpuCache) {
        let Some(prefetch) = &self.prefetch else {
            return;
        };
        // Whatever is still sitting in the landing area belongs to the
        // previous layer's prediction and was not routed to — a mispredict.
        // Dropped now, so the landing area holds one round's speculation
        // however badly the predictor does.
        prefetch.clear_landing();
        for (name, expert) in
            crate::speculative_expert_keys(layer, experts, &|key| cache.contains(key))
        {
            // Deliberate ceiling: reads already queued are not cancellable,
            // so a mispredicted slice is still read once the worker reaches
            // it. At the measured 83% recall that is ~1 expert per layer of
            // wasted bandwidth, and the alternative — a cancellable queue —
            // buys nothing the demand path does not already bound.
            let Some(location) = self.split.expert_slice_location(&name, expert) else {
                continue;
            };
            prefetch.request_in(
                location.shard_index,
                [((name, expert), location.offset, location.len)],
            );
        }
    }

    fn queue_route_prediction(
        &self,
        layer: usize,
        x: &[f32],
        resident: &Arc<inkwell_core::ResidencyView>,
    ) {
        // `load_layer` runs before this, so the router is in hand; a layer
        // that somehow is not loaded simply predicts nothing.
        let Some(params) = self.layers[layer]
            .as_ref()
            .map(crate::LayerWeights::router_params)
        else {
            return;
        };
        // This layer is now the one executing: its round number is the line
        // everything older than it is cleared at, and the tag its own reads
        // land under.
        let round = self.round_seq.get() + 1;
        self.round_seq.set(round);
        self.submit_round(layer, x, params, resident, round, round);
    }

    fn queue_lookahead_prediction(
        &self,
        layer: usize,
        x: &[f32],
        resident: &Arc<inkwell_core::ResidencyView>,
    ) {
        if !self.lookahead {
            return;
        }
        // `peek_layer`, not `load_layer`: the round is worth having only if
        // the next layer's router is already in hand. On the streaming path
        // every layer is cached after the first sweep, so this is `None` only
        // on the first token — where there is nothing to speculate against
        // anyway, since no expert has been read yet.
        let Some(params) = self
            .peek_layer(layer + 1)
            .map(crate::LayerWeights::router_params)
        else {
            return;
        };
        // Layer `L` is still executing, so `L`'s round is not spent: clear at
        // `round_seq`, not past it. The reads land tagged one round ahead —
        // the number `L+1`'s own early round will take — so `L+1`'s early
        // round finds them still there instead of having just cleared them.
        let current = self.round_seq.get();
        self.submit_round(layer + 1, x, params, resident, current + 1, current);
    }

    fn take_prefetched(&self, name: &str, slice: Option<usize>) -> Option<Arc<GpuBytes>> {
        let prefetch = self.prefetch.as_ref()?;
        let t0 = std::time::Instant::now();
        let bytes = prefetch.take_waiting(&crate::Mat::key(name, slice))?;
        // Accounted exactly like a demand read: the bytes did come off the
        // disk, and any time this call blocked is time the token spent
        // waiting for the file. Counting it anywhere else would make the
        // A/B's read attribution flatter than the run really is.
        let read_len = bytes.len() as u64;
        self.reads.set(self.reads.get().saturating_add(1));
        self.read_bytes
            .set(self.read_bytes.get().saturating_add(read_len));
        self.read_micros.set(
            self.read_micros
                .get()
                .saturating_add(u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX)),
        );
        Some(bytes)
    }

    fn quant_bytes(&self, name: &str, slice: Option<usize>) -> Result<Arc<GpuBytes>, GgufError> {
        let t0 = std::time::Instant::now();
        // Straight into page-aligned storage. The `Vec<u8>` form doubled the
        // transient footprint of every miss — both buffers live across the
        // copy, ~926 MB for `output.weight` alone — and that peak is
        // invisible to any cache budget.
        let (bytes, _) = match slice {
            Some(index) => self.split.read_expert_slice_gpu_bytes(name, index)?,
            None => self.split.read_tensor_gpu_bytes(name)?,
        };
        let read_len = bytes.len() as u64;
        let bytes = Arc::new(bytes);
        self.reads.set(self.reads.get().saturating_add(1));
        self.read_bytes
            .set(self.read_bytes.get().saturating_add(read_len));
        self.read_micros.set(
            self.read_micros
                .get()
                .saturating_add(u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX)),
        );
        Ok(bytes)
    }

    fn output_logits<B: ComputeBackend>(
        &self,
        backend: &mut B,
        cache: &mut ExpertGpuCache,
        scaled: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, GgufError> {
        let cfg = &self.config;
        // The whole 201024-row head in one fused dequant-and-GEMV against
        // the 463 MB `Q4_K` buffer — no row chunking, because nothing is
        // dequantized to `f32` to be chunked. The 966 pad rows are computed
        // and then dropped by the caller's truncate: skipping them would
        // mean splitting the tensor's buffer, which costs more than the
        // 0.5% of the GEMV they represent.
        let m = self.quant_mat("output.weight", None)?;
        crate::apply_mat(
            self,
            backend,
            cache,
            &m,
            scaled,
            rows,
            cfg.hidden_dim,
            cfg.vocab_size,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// A backend with its own memory pool sizes the cache from that pool,
    /// keeping a quarter free; unified memory (no pool reported) keeps the
    /// host-RAM budget unchanged.
    #[test]
    fn device_pool_sizes_the_cache_and_unified_memory_keeps_the_host_budget() {
        let gib = 1usize << 30;
        assert_eq!(budget_for_device_pool(Some(24 * gib), 3 * gib), 18 * gib);
        assert_eq!(budget_for_device_pool(Some(gib), 3 * gib), gib / 4 * 3);
        assert_eq!(budget_for_device_pool(None, 3 * gib), 3 * gib);
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn grouped_prefill_streams_with_bounded_cache_budget() {
        let path = tiny_split("grouped-cache");
        let mut model = StreamingInkling::open(&path).unwrap();
        model.load_layer(2).unwrap();
        let cfg = model.config().clone();
        // The low-reuse fallback pins one token's routed and shared groups.
        let budget =
            cfg.hidden_dim * cfg.expert_ffn_dim * 4 * 3 * (cfg.experts_used + cfg.shared_experts);
        let mut cache = ExpertGpuCache::new(budget);
        let mut backend = inkwell_backend_cpu::CpuBackend::new();
        let input: Vec<f32> = (0..19 * cfg.hidden_dim)
            .map(|i| ((i * 17 % 31) as f32 - 15.0) / 16.0)
            .collect();
        let actual = crate::forward::grouped_moe_ffn(
            &cfg,
            model.layer(),
            &model,
            &mut backend,
            &mut cache,
            2,
            &input,
            &mut NoTrace,
        )
        .unwrap();
        assert!(cache.evictions > 0, "test must exercise eviction");
        assert!(
            cache.resident_bytes() <= budget,
            "finished matrices must be evictable"
        );
        cache.free_all(&mut backend).unwrap();
        let mut expected = Vec::new();
        for (token, row) in input.chunks_exact(cfg.hidden_dim).enumerate() {
            expected.extend(
                crate::forward::moe_ffn(
                    &cfg,
                    model.layer(),
                    &model,
                    &mut backend,
                    &mut cache,
                    2,
                    row,
                    token,
                    &mut NoTrace,
                )
                .unwrap(),
            );
            cache.unpin_all();
        }
        assert_eq!(actual, expected);
        cache.free_all(&mut backend).unwrap();
    }

    /// The tiny oracle model written out as a one-shard "split", so the
    /// streaming path — the only path with a prefetcher and therefore the
    /// only one that predicts routes — can be exercised without the 75 GB
    /// file. Each caller gets its own directory, so tests stay independent
    /// under the default parallel runner.
    fn tiny_split(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "inkwell-route-predict-{}-{tag}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("tiny-00001-of-00001.gguf");
        std::fs::write(&path, crate::tiny::tiny_gguf_bytes()).expect("write tiny gguf");
        path
    }

    /// Every `(tensor, expert)` key a prediction for `layer` could possibly
    /// ask for: gate, up and down of all four of the tiny model's experts.
    fn candidate_keys(layer: usize) -> Vec<inkwell_gguf::ExpertKey> {
        let mut keys = Vec::new();
        for expert in 0..4usize {
            for part in [FfnPart::Gate, FfnPart::Up, FfnPart::Down] {
                keys.push((
                    crate::ffn_tensor_name(layer, part, FfnSlot::Routed(expert)),
                    expert,
                ));
            }
        }
        keys
    }

    /// Runs one layer-2 prediction round in `async_mode` and reports which
    /// keys the speculative reader actually fetched for it.
    fn keys_speculated_for_layer2(tag: &str, x: &[f32], async_mode: bool) -> Vec<String> {
        let path = tiny_split(tag);
        let mut model = StreamingInkling::open(&path).expect("open tiny split");
        model.set_async_route_prediction(async_mode);
        model.load_layer(2).expect("load the sparse layer");

        // A cache with nothing in it: the residency mirror the predictor
        // reads says "nothing resident", so every predicted slice is a
        // candidate read in both modes.
        let mut cache = ExpertGpuCache::new(1 << 20);
        let residency = cache.residency_view();
        model.queue_route_prediction(2, x, &residency);
        // Only the async mode has anything to wait for; inline has already
        // finished by the time `queue_route_prediction` returned.
        model.wait_for_route_predictions();

        let prefetch = Arc::clone(model.prefetcher().expect("prefetch is on by default"));
        let landed: Vec<String> = candidate_keys(2)
            .into_iter()
            // `take_waiting` waits out a read still in flight and reports
            // `None` for a key that was never requested, so this is an exact
            // read of what the round asked for, not a race with the reader.
            .filter(|key| prefetch.take_waiting(key).is_some())
            .map(|(name, expert)| format!("{name}#{expert}"))
            .collect();
        assert_eq!(
            prefetch.issued.load(std::sync::atomic::Ordering::Relaxed),
            landed.len() as u64,
            "every issued read should be one of the candidate keys"
        );
        landed
    }

    /// The whole point of the handoff: running the prediction on the
    /// predictor thread must ask the reader for exactly what running it
    /// inline asks for. Same router matvec, same top-k, same residency
    /// filter, same slice locations — only a different thread.
    #[test]
    fn async_route_prediction_speculates_the_same_keys_as_inline() {
        let x: Vec<f32> = (0..16u16).map(|i| f32::from(i) * 0.05 - 0.4).collect();
        let inline = keys_speculated_for_layer2("inline-keys", &x, false);
        let asynchronous = keys_speculated_for_layer2("async-keys", &x, true);

        assert_eq!(
            asynchronous, inline,
            "async must speculate what inline does"
        );
        // And what both speculate is the prediction itself: gate, up and
        // down of every expert the layer-entry router picks.
        let path = tiny_split("expected-keys");
        let mut model = StreamingInkling::open(&path).expect("open tiny split");
        model.load_layer(2).expect("load the sparse layer");
        let cfg = model.config().clone();
        let predicted =
            crate::routing::predict_route(&cfg, model.layer(), &x).expect("layer 2 is sparse");
        let mut expected: Vec<String> = Vec::new();
        for &expert in &predicted {
            for part in [FfnPart::Gate, FfnPart::Up, FfnPart::Down] {
                let name = crate::ffn_tensor_name(2, part, FfnSlot::Routed(expert as usize));
                expected.push(format!("{name}#{expert}"));
            }
        }
        expected.sort();
        let mut got = inline.clone();
        got.sort();
        assert_eq!(got, expected, "predicted experts, all three parts each");
        assert_eq!(
            inline.len(),
            cfg.experts_used * 3,
            "one round is experts_used * (gate, up, down)"
        );
    }

    /// The prediction warms a reader and nothing else, so moving it off the
    /// decode thread cannot move a single bit of the output. Prefill plus one
    /// decode token — the decode token is the one that predicts — compared
    /// bit-for-bit between the two modes.
    #[test]
    fn async_route_prediction_leaves_the_output_bit_identical() {
        fn decode_logits(tag: &str, async_mode: bool) -> Vec<f32> {
            let path = tiny_split(tag);
            let mut model = StreamingInkling::open(&path).expect("open tiny split");
            model.set_async_route_prediction(async_mode);
            // The A/B this test is: async vs inline for the *early* round
            // alone. The lookahead round has its own test below; leaving it on
            // here would only add rounds to the counter assertion.
            model.set_route_lookahead(false);
            let mut backend = inkwell_backend_cpu::CpuBackend::new();
            let mut cache = ExpertGpuCache::new(8 << 20);
            let mut state = model.new_state();
            model
                .forward(&mut backend, &mut cache, &mut state, &[1, 2, 3])
                .expect("prefill");
            let logits = model
                .forward(&mut backend, &mut cache, &mut state, &[4])
                .expect("decode");
            if async_mode {
                let (submitted, dropped) = model.route_prediction_counters();
                // Both forwards speculate now, the 3-row prefill included:
                // one round per sparse layer (2 and 3) per forward.
                assert_eq!(
                    submitted + dropped,
                    4,
                    "one attempt per sparse layer (2 and 3), per forward"
                );
            } else {
                assert_eq!(model.route_prediction_counters(), (0, 0));
            }
            cache.free_all(&mut backend).expect("free device handles");
            logits
        }

        let inline = decode_logits("inline-logits", false);
        let asynchronous = decode_logits("async-logits", true);
        assert_eq!(
            inline.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            asynchronous.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "speculation may not move a bit of the output"
        );
    }

    /// The two rounds meeting on the same layer: the lookahead round issued
    /// from layer 2 speculates layer 3, then layer 3's own early round runs.
    ///
    /// Both must hold. **Dedup**: an expert both rounds name is read once —
    /// the reader skips a key already landed, so two rounds cost one read.
    /// **Survival**: layer 3's early round must not clear the bytes the
    /// lookahead round just fetched *for layer 3*. Under the old clear-all at
    /// each round's start it would have, and the count below would be double:
    /// six keys read, six thrown away, six read again.
    ///
    /// Same residual into both rounds, so the two predictions are the same
    /// expert set by construction and the count is exact rather than a bound.
    #[test]
    fn the_lookahead_round_survives_the_next_layers_own_round_and_is_not_re_read() {
        let x: Vec<f32> = (0..16u16).map(|i| f32::from(i) * 0.05 - 0.4).collect();
        let path = tiny_split("lookahead-dedup");
        let mut model = StreamingInkling::open(&path).expect("open tiny split");
        // Layer 3's weights in hand: the lookahead round reads its router
        // through `peek_layer` and predicts nothing without it.
        model.load_layer(3).expect("load the second sparse layer");

        let mut cache = ExpertGpuCache::new(1 << 20);
        let residency = cache.residency_view();

        // Round 1: layer 2's post-attention point, speculating layer 3.
        model.queue_lookahead_prediction(2, &x, &residency);
        model.wait_for_route_predictions();
        let prefetch = Arc::clone(model.prefetcher().expect("prefetch is on by default"));
        let cfg = model.config().clone();
        // One round is the predicted experts' gate, up and down.
        let one_round = u64::try_from(cfg.experts_used * 3).expect("a handful of keys");
        assert_eq!(
            prefetch.issued.load(std::sync::atomic::Ordering::Relaxed),
            one_round,
            "the lookahead round reads its predicted experts' gate, up and down"
        );

        // Round 2: layer 3's own entry. Same input, so the same prediction —
        // every key is already landed for it.
        model.queue_route_prediction(3, &x, &residency);
        model.wait_for_route_predictions();
        assert_eq!(
            prefetch.issued.load(std::sync::atomic::Ordering::Relaxed),
            one_round,
            "a key both rounds predict is read once, and the early round did \
             not clear what the lookahead round landed for it"
        );

        let still_landed = candidate_keys(3)
            .into_iter()
            .filter(|key| prefetch.take_waiting(key).is_some())
            .count();
        assert_eq!(
            still_landed,
            cfg.experts_used * 3,
            "layer 3's bytes are there when layer 3 asks"
        );
    }

    /// The lookahead round is speculation like every other: it warms a reader
    /// and touches nothing the forward pass computes with. Prefill plus one
    /// decode token, compared bit for bit with it on and off.
    #[test]
    fn route_lookahead_leaves_the_output_bit_identical() {
        fn decode_logits(tag: &str, lookahead: bool) -> Vec<f32> {
            let path = tiny_split(tag);
            let mut model = StreamingInkling::open(&path).expect("open tiny split");
            model.set_route_lookahead(lookahead);
            let mut backend = inkwell_backend_cpu::CpuBackend::new();
            let mut cache = ExpertGpuCache::new(8 << 20);
            let mut state = model.new_state();
            model
                .forward(&mut backend, &mut cache, &mut state, &[1, 2, 3])
                .expect("prefill");
            let logits = model
                .forward(&mut backend, &mut cache, &mut state, &[4])
                .expect("decode");
            let (submitted, dropped) = model.route_prediction_counters();
            // Sparse layers are 2 and 3. Without the lookahead that is one
            // round each; with it, layer 1 also speculates layer 2 and layer 2
            // also speculates layer 3 — layer 3 has no successor.
            //
            // Both forwards speculate now: the 3-row prefill routes every row
            // and warms their union, exactly as the decode does its one. So
            // the early rounds double to 4. The lookahead rounds do not — they
            // need the next layer's router already in hand (`peek_layer`,
            // never a load), and on the prefill, the first sweep, no layer is
            // loaded before its predecessor runs. Only the decode adds them.
            // The bounded queue may drop speculation when the worker is
            // behind. Count attempts, independent of thread scheduling;
            // the bit-for-bit comparison below still checks model output.
            assert_eq!(
                submitted + dropped,
                if lookahead { 6 } else { 4 },
                "one early round per sparse layer per forward, plus the \
                 decode's lookahead round per sparse layer with a predecessor; \
                 {dropped} rounds were dropped by the bounded queue"
            );
            cache.free_all(&mut backend).expect("free device handles");
            logits
        }

        let off = decode_logits("lookahead-off-logits", false);
        let on = decode_logits("lookahead-on-logits", true);
        assert_eq!(
            off.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            on.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "a second speculation round may not move a bit of the output"
        );
    }

    // TODO: test that the real model on `CudaBackend` matches the Metal
    // backend: same prompt, last-position logits within a stated tolerance
    // (the quantized GEMVs sum in a different order, so not bit for bit) and
    // the same greedy tokens. Run on a CUDA host, against logits saved from
    // a Metal run. Until it exists, CUDA output is only known to be coherent.

    fn models_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/UD-IQ1_S")
    }

    /// A `MetalBackend` configured the way Inkling wants it: the
    /// llama.cpp-derived GEMV kernels on.
    ///
    /// Those kernels are ~25% faster end-to-end on Inkling (1.25 -> 1.64
    /// tok/s) and leave its continuations byte-identical. They are NOT on by
    /// default in the backend, and must not be: they reassociate the dot
    /// product's summation order, and on North-Mini that drift flipped a
    /// near-tied argmax on one of four benchmark prompts. This project's rule
    /// is that no optimization may change output at any speed, so the opt-in
    /// belongs to whoever knows which model is loaded — here — rather than to
    /// the backend, an environment variable, or a process-wide default.
    ///
    /// `INKWELL_LCPP_KERNELS=0` forces the stable kernels back, for A/B
    /// against these same tests.
    ///
    /// The example `examples/real-token.rs` carries its own copy of this
    /// three-line policy: `inkwell-backend-metal` is a dev-dependency here,
    /// so a shared helper cannot live in this crate's library code without
    /// making a model crate depend on a concrete backend, which is precisely
    /// the coupling this workspace's crate split exists to prevent.
    fn inkling_metal_backend() -> inkwell_backend_metal::MetalBackend {
        let mut backend = inkwell_backend_metal::MetalBackend::new();
        backend
            .set_llamacpp_kernels(!std::env::var("INKWELL_LCPP_KERNELS").is_ok_and(|v| v == "0"));
        backend
    }

    fn shard1_path() -> PathBuf {
        models_dir().join("Inkling-Small-UD-IQ1_S-00001-of-00003.gguf")
    }

    /// Requires the real Inkling-Small UD-IQ1_S split under `models/`
    /// (13 MB / 49.66 GB / 25.09 GB, gitignored — see
    /// `scripts/fetch-inkling.sh`).
    ///
    /// *** MACHINE SAFETY ***: never reads a shard whole. Every tensor is
    /// dequantized, summarized, and dropped one at a time via
    /// [`check_resident_tensor`]; `token_embd.weight`/`output.weight` are
    /// sampled by row via [`check_matrix_rows`], never dequantized whole
    /// (see this module's doc comment for the arithmetic behind that
    /// choice). Run with `--test-threads=1` and watch RSS
    /// (`/usr/bin/time -l`), per the plan's machine-safety note.
    #[test]
    #[ignore = "requires the real Inkling-Small UD-IQ1_S split under models/"]
    fn resident_block_loads_finite_and_plausible_from_the_real_split() {
        let shard1 = shard1_path();
        if !shard1.exists() {
            eprintln!("skipping: {shard1:?} not present");
            return;
        }

        // Metadata-only parse of shard 1 (0 tensors, all 60 KVs) gives us
        // the config the same way `examples/real-config.rs` already does.
        let f = std::fs::File::open(&shard1).expect("open shard1");
        let g = GgufFile::parse(BufReader::new(f)).expect("parse shard1 metadata");
        let model =
            crate::InklingModel::from_gguf(&g).expect("shard1 metadata has every required key");
        let cfg = model.config();

        assert_eq!(cfg.num_layers, 42);
        assert_eq!(cfg.hidden_dim, 4096);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.vocab_size, 201_024);
        assert_eq!(cfg.unpadded_vocab_size, 200_058);
        assert_eq!(cfg.dense_block_count, 2);
        assert_eq!(cfg.num_experts, 256);
        assert_eq!(cfg.experts_used, 6);
        assert_eq!(cfg.shared_experts, 2);
        assert_eq!(cfg.d_rel, 16);
        assert_eq!(cfg.rel_extent, 1024);
        assert_eq!(cfg.rel_extent_swa, 512);
        assert_eq!(cfg.shortconv_kernel, 4);
        // 7 global layers out of 42, per the header analysis.
        let global_layers = (0..cfg.num_layers).filter(|&l| !cfg.is_local(l)).count();
        assert_eq!(global_layers, 7, "7 global (non-sliding) layers");

        let split = GgufSplit::open(&shard1).expect("open the real split set");
        assert_eq!(split.tensor_count(), 960);

        let mut any_nonfinite: Vec<String> = Vec::new();
        let mut reports: Vec<TensorSanity> = Vec::new();

        for &name in &resident_top_level_norm_names() {
            let r = check_resident_tensor(&split, name).expect("dequantize top-level norm");
            if !r.finite {
                any_nonfinite.push(r.name.clone());
            }
            reports.push(r);
        }

        for layer in 0..cfg.num_layers {
            let names = resident_layer_tensor_names(cfg, layer);
            for name in names {
                let r = check_resident_tensor(&split, &name)
                    .unwrap_or_else(|e| panic!("dequantize {name}: {e}"));
                assert!(r.finite, "{name} has non-finite values");
                if layer < 3 || layer == cfg.num_layers - 1 {
                    // Keep a representative sample of per-layer reports for
                    // the printed summary below; skip the rest to save
                    // stdout noise, not RAM (each report is tiny).
                    reports.push(r.clone());
                }
                if !r.finite {
                    any_nonfinite.push(name);
                }
            }
        }

        // attn_r: [4096, 512] Q8_0 on every layer.
        let attn_r = split.tensor("blk.0.attn_r.weight").expect("attn_r");
        assert_eq!(attn_r.info.shape, vec![4096, 512]);
        assert_eq!(attn_r.info.ggml_type, GgmlType::Q8_0);

        // attn_rel_proj: [512,16] on sliding layers, [1024,16] on the 7
        // global ones.
        for layer in 0..cfg.num_layers {
            let name = format!("blk.{layer}.attn_rel_proj.weight");
            let t = split
                .tensor(&name)
                .unwrap_or_else(|| panic!("{name} indexed"));
            let expected = if cfg.is_local(layer) {
                vec![512, 16]
            } else {
                vec![1024, 16]
            };
            assert_eq!(
                t.info.shape,
                expected,
                "{name} shape (local={})",
                cfg.is_local(layer)
            );
        }

        // attn_q: [4096,4096] on every layer (32 heads * 128 head_dim).
        let attn_q = split.tensor("blk.0.attn_q.weight").expect("attn_q");
        assert_eq!(attn_q.info.shape, vec![4096, 4096]);

        // token_embd.weight / output.weight: shape/type only from the
        // index (free — no data read), then a handful of rows.
        for name in ["token_embd.weight", "output.weight"] {
            let t = split
                .tensor(name)
                .unwrap_or_else(|| panic!("{name} indexed"));
            assert_eq!(t.info.shape, vec![4096, 201_024]);
            assert_eq!(t.info.ggml_type, GgmlType::Q4K);

            let sample_rows = [0usize, 1, 100, 12345, cfg.unpadded_vocab_size - 1];
            let r = check_matrix_rows(&split, name, &sample_rows)
                .unwrap_or_else(|e| panic!("sample rows of {name}: {e}"));
            assert!(r.finite, "{name} sampled rows have non-finite values");
            assert_eq!(r.count, sample_rows.len() * 4096);
            reports.push(r);
        }

        assert!(
            any_nonfinite.is_empty(),
            "non-finite resident tensors: {any_nonfinite:?}"
        );

        eprintln!("\n=== Inkling resident block sanity (real UD-IQ1_S file) ===");
        for r in &reports {
            eprintln!(
                "{:40} {:>18?} {:>7?} n={:>10} finite={:<5} min={:>10.5} max={:>10.5} mean={:>10.6}",
                r.name, r.shape, r.ggml_type, r.count, r.finite, r.min, r.max, r.mean
            );
        }
    }

    /// The J4 deliverable as a regression guard: one real forward pass of the
    /// real model over "The capital of France is", greedy. ~16 s and ~3-5 GB
    /// peak RSS on an M1 Pro with 16 GB. Run it with
    /// `--release --test-threads=1` behind `scripts/bench-guard.sh`, exactly
    /// like the resident-block test above.
    ///
    /// *** The expected token was NOT chosen, it was OBSERVED. *** Nothing in
    /// the forward path was adjusted to produce it; this assertion was added
    /// after the run printed it, in the same spirit as North-Mini's logit
    /// lock, so that a later change silently breaking the real model is
    /// caught. J4's `f32`-per-token path measured, on the CPU backend:
    ///
    /// ```text
    /// #0  id  12650  logit 18.503975  " Paris"
    /// #1  id    290  logit 13.780085  " the"
    /// #2  id    198  logit 13.767597  "\n"
    /// #3  id    279  logit 13.755144  "\n\n"
    /// #4  id    261  logit 13.417261  " a"
    /// ```
    ///
    /// J3's quantized Metal path reproduces that top-5 **in the same order**
    /// (18.504103 / 13.780228 / 13.767661 / 13.755249 / 13.417473): the
    /// fused dequant-and-GEMV kernels and the CPU `f32` matmul agree to
    /// ~1.3e-4 relative, and ranks 1-3 sit only 0.012 apart yet do not move.
    /// The tolerance below (1e-2) is what that drift needs; the *order*
    /// assertion is the real gate.
    /// Which layers actually take the fused expert path, from the tensor
    /// index alone — no data read, no forward pass.
    ///
    /// A silent fallback is the failure this asserts against: 27 of the 40
    /// `MoE` layers are `IQ1_S`/`IQ1_S`/`IQ3_XXS` and would quietly go back
    /// to 18 command buffers per layer if the backend's eligibility ever
    /// stopped covering them. It also pins the *other* half of the story:
    /// since K3's grouped K-quant kernels the shared experts fuse too, in
    /// two triples — `Q5_K`/`Q5_K`/`Q6_K` in 39 layers and
    /// `Q6_K`/`Q6_K`/`Q8_0` in layer 41 — so all 40 layers fuse both their
    /// routed and their 2 shared experts.
    #[test]
    #[ignore = "requires the real Inkling-Small UD-IQ1_S split under models/"]
    fn every_moe_layer_takes_the_fused_routed_expert_path() {
        let shard1 = shard1_path();
        if !shard1.exists() {
            eprintln!("skipping: {shard1:?} not present");
            return;
        }
        let model = StreamingInkling::open(&shard1).expect("open the split set");
        let cfg = model.config().clone();
        let backend = inkling_metal_backend();

        let triple_of = |layer: usize, slot: crate::FfnSlot| {
            [FfnPart::Gate, FfnPart::Up, FfnPart::Down].map(|part| {
                let name = StreamingInkling::ffn_tensor_name(layer, part, slot);
                model
                    .split
                    .tensor(&name)
                    .unwrap_or_else(|| panic!("{name} is in the index"))
                    .info
                    .ggml_type
            })
        };

        // `GgmlType` is not `Ord`/`Hash`, so count into a small assoc list
        // (40 layers, 3 distinct triples) rather than a map.
        let mut routed_triples: Vec<([GgmlType; 3], usize)> = Vec::new();
        let mut fused = 0;
        for layer in cfg.dense_block_count..cfg.num_layers {
            let t = triple_of(layer, crate::FfnSlot::Routed(0));
            match routed_triples.iter_mut().find(|(k, _)| *k == t) {
                Some((_, n)) => *n += 1,
                None => routed_triples.push((t, 1)),
            }
            if backend.moe_experts_fused_eligible_format(t[0], t[1], t[2]) {
                fused += 1;
            }
        }
        routed_triples.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let moe_layers = cfg.num_layers - cfg.dense_block_count;
        assert_eq!(moe_layers, 40);
        assert_eq!(
            fused, moe_layers,
            "every MoE layer's routed triple must be fusable, got {fused}/{moe_layers} \
             for {routed_triples:?}"
        );
        assert_eq!(
            routed_triples,
            vec![
                ([GgmlType::Iq1S, GgmlType::Iq1S, GgmlType::Iq3Xxs], 27),
                ([GgmlType::Iq2Xxs, GgmlType::Iq2Xxs, GgmlType::Iq3Xxs], 11),
                ([GgmlType::Iq2Xxs, GgmlType::Iq2Xxs, GgmlType::Iq4Xs], 2),
            ],
            "the file's routed-expert format mix"
        );

        // Shared experts: same question, and since K3's grouped K-quant
        // kernels the same answer. Both shared slots of a layer carry the
        // same triple, so `Shared(0)` stands for the pair.
        let mut shared_triples: Vec<([GgmlType; 3], usize)> = Vec::new();
        for layer in cfg.dense_block_count..cfg.num_layers {
            let t = triple_of(layer, crate::FfnSlot::Shared(0));
            assert_eq!(
                t,
                triple_of(layer, crate::FfnSlot::Shared(1)),
                "layer {layer}'s two shared experts must share a format triple to fuse together"
            );
            match shared_triples.iter_mut().find(|(k, _)| *k == t) {
                Some((_, n)) => *n += 1,
                None => shared_triples.push((t, 1)),
            }
            assert!(
                backend.moe_experts_fused_eligible_format(t[0], t[1], t[2]),
                "layer {layer} shared triple {t:?} is not fusable — its 2 experts would \
                 silently fall back to 3 command buffers each"
            );
        }
        shared_triples.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        assert_eq!(
            shared_triples,
            vec![
                ([GgmlType::Q5K, GgmlType::Q5K, GgmlType::Q6K], 39),
                ([GgmlType::Q6K, GgmlType::Q6K, GgmlType::Q8_0], 1),
            ],
            "the file's shared-expert format mix"
        );
    }

    #[test]
    #[ignore = "requires the real Inkling-Small UD-IQ1_S split under models/ (~90s)"]
    fn greedy_first_token_for_the_capital_of_france() {
        let shard1 = shard1_path();
        if !shard1.exists() {
            eprintln!("skipping: {shard1:?} not present");
            return;
        }

        let mut model = StreamingInkling::open(&shard1).expect("open the split set");
        let cfg = model.config().clone();
        let mut backend = inkling_metal_backend();
        // The two halves of the weight budget must add up to the machine
        // rule, with the CPU-side share real but small.
        let cpu_f32 = model.cpu_resident_f32_bytes();
        assert!(
            cpu_f32 > 0 && cpu_f32 < adaptive_cache_budget_bytes() / 4,
            "CPU-side f32 residency should be real but a small share of the budget, got {cpu_f32}"
        );
        assert_eq!(
            model.device_cache_budget_bytes() + cpu_f32,
            adaptive_cache_budget_bytes(),
            "device cache budget plus CPU-side f32 must be exactly the machine budget"
        );
        let mut cache = ExpertGpuCache::new(model.device_cache_budget_bytes());
        let mut state = model.new_state();

        // The ids the crate's own GPT-2 BPE tokenizer produces for
        // "The capital of France is" against this file's vocab, pinned in
        // `inkwell-tokenizer-bpe`'s own real-file test so this one does not
        // need the tokenizer crate.
        let ids = [976u32, 9029, 328, 10128, 382];
        let logits = model
            .forward(&mut backend, &mut cache, &mut state, &ids)
            .expect("streaming forward");

        assert_eq!(logits.len(), cfg.unpadded_vocab_size);
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "logits must be finite"
        );

        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        eprintln!("top-5 for \"The capital of France is\":");
        for &id in order.iter().take(5) {
            eprintln!("  id {id:>6}  logit {:>12.6}", logits[id]);
        }
        assert_eq!(
            order[..5],
            [12_650, 290, 198, 279, 261],
            "top-5 must keep both its membership and its order"
        );
        assert!(
            (logits[12_650] - 18.503_975).abs() < 1e-2,
            "top logit drifted: {}",
            logits[12_650]
        );
    }
}
