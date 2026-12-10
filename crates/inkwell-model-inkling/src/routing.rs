//! Inkling bias-corrected expert selection, shared-expert weights, and lookahead.

use super::{
    Arc, ExpertGpuCache, InklingConfig, InklingModel, InklingState, LayerWeights, RoutingDecision,
    speculative_expert_keys,
};
use inkwell_telemetry::route_recall_at_k;

pub(super) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl InklingModel {
    #[must_use]
    pub fn config(&self) -> &InklingConfig {
        &self.config
    }

    /// [`inkwell_core::ModelArchitecture::route`] on an already `ffn_norm`-ed row, so
    /// `forward` does not normalize twice.
    ///
    /// # Panics
    ///
    /// Panics if `layer` is a dense layer or its weights are not loaded.
    #[must_use]
    pub fn route_normed(&self, normed: &[f32], layer: usize) -> RoutingDecision {
        let w = &self.layers[layer];
        assert!(
            !w.router.is_empty(),
            "layer {layer} has no router — it is dense, or weights are not loaded"
        );
        route_normed_with(&self.config, w, normed)
    }
}

/// Everything the router needs and nothing else, in shareable form.
///
/// The three tensors are the layer's own `Arc`s, not copies — the router
/// alone is 4.2 MB a layer on the real model, and a second copy of it per
/// thread would be a plain RAM regression. Cloning this is three atomic
/// increments.
#[derive(Clone, Debug)]
pub(crate) struct RouterParams {
    pub(crate) ffn_norm: Arc<[f32]>,
    pub(crate) router: Arc<[f32]>,
    pub(crate) router_bias: Arc<[f32]>,
    pub(crate) gscale: f32,
}

impl LayerWeights {
    /// This layer's router inputs, shared rather than copied. Empty
    /// `router` on a dense layer, exactly as the field itself is.
    pub(crate) fn router_params(&self) -> RouterParams {
        RouterParams {
            ffn_norm: Arc::clone(&self.ffn_norm),
            router: Arc::clone(&self.router),
            router_bias: Arc::clone(&self.router_bias),
            gscale: self.gscale,
        }
    }
}

/// [`InklingModel::route_normed`] against an explicit [`LayerWeights`], so the
/// streaming path routes through exactly the same code.
pub(crate) fn route_normed_with(
    cfg: &InklingConfig,
    w: &LayerWeights,
    normed: &[f32],
) -> RoutingDecision {
    route_normed_params(cfg, &w.router_params(), normed)
}

/// [`route_normed_with`] against router weights detached from their layer,
/// so the off-thread route *prediction* runs the identical top-k rule
/// without holding a `&LayerWeights` (which the forward pass owns).
pub(crate) fn route_normed_params(
    cfg: &InklingConfig,
    w: &RouterParams,
    normed: &[f32],
) -> RoutingDecision {
    let d = cfg.hidden_dim;
    // The gate is `E + n_shared` wide; rows past `E` are the shared
    // experts' own logits out of the same matrix.
    let logits: Vec<f32> = (0..cfg.num_experts + cfg.shared_experts)
        .map(|e| {
            let row = &w.router[e * d..(e + 1) * d];
            // Sequential sum on purpose: reassociating float addition
            // reorders experts sitting close together at the top-k
            // boundary, changing which experts run.
            normed.iter().zip(row).map(|(a, b)| a * b).sum()
        })
        .collect();
    route_from_logits(cfg, &w.router_bias, w.gscale, &logits)
}

/// The routing rule over already computed gate logits (`E + n_shared` of
/// them). Shared by the host sum above and by a backend's
/// `matvec_exact`, which produces the same logits bit for bit.
pub(crate) fn route_from_logits(
    cfg: &InklingConfig,
    router_bias: &[f32],
    gscale: f32,
    logits: &[f32],
) -> RoutingDecision {
    let e_n = cfg.num_experts;
    let ns = cfg.shared_experts;
    let choice: Vec<f32> = (0..e_n)
        .map(|e| sigmoid(logits[e]) + router_bias[e])
        .collect();
    let mut order: Vec<usize> = (0..e_n).collect();
    // Stable sort, so equal scores keep ascending expert order — the same
    // tie-break the reference's selection scan produces.
    order.sort_by(|&a, &b| choice[b].total_cmp(&choice[a]));
    let picked = &order[..cfg.experts_used.min(e_n)];

    // Weights are bias-free sigmoids, normalized across routed + shared
    // together.
    let mut weights: Vec<f32> = picked.iter().map(|&e| sigmoid(logits[e])).collect();
    weights.extend((0..ns).map(|j| sigmoid(logits[e_n + j])));
    let sum: f32 = weights.iter().sum();
    let scale = cfg.expert_weights_scale * gscale / sum;
    for x in &mut weights {
        *x *= scale;
    }

    let routed_weights = weights[..picked.len()].to_vec();
    let shared_weights = weights[picked.len()..].to_vec();
    RoutingDecision {
        routed_experts: picked
            .iter()
            .map(|&e| u32::try_from(e).unwrap_or(u32::MAX))
            .collect(),
        routed_weights,
        shared_experts: (0..u32::try_from(ns).unwrap_or(0)).collect(),
        shared_weights,
    }
}

/// Identifies which router-lookahead predictor a recall measurement is
/// scoring. The set is fixed at compile time so the telemetry names — shared
/// with North-Mini's harness, one model runs at a time — stay stable.
///
/// Inkling's real router input is `rms_norm(x + attn_out, ffn_norm)`, so any
/// prediction point *after* the layer's attention block would be exact and
/// score a meaningless 100%. Both variants therefore drop at least one whole
/// residual term.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum RoutePredictor {
    /// Layer `L`'s own route, predicted at the start of layer `L` from the
    /// layer-entry residual, before the shortconvs and attention have run.
    /// Drops layer `L`'s attention term; the overlap window it buys is layer
    /// `L`'s whole attention block. This is the predictor K3 item 3 needs.
    RouterLookaheadEarly,
    /// Layer `L+1`'s route, predicted from layer `L`'s post-attention
    /// residual. Drops layer `L`'s FFN term instead, and buys a longer window
    /// — layer `L`'s `MoE` plus layer `L+1`'s attention — at the cost of
    /// needing layer `L+1`'s router weights already in hand.
    RouterLookahead,
}

impl RoutePredictor {
    pub(super) const fn telemetry_name(self) -> &'static str {
        match self {
            Self::RouterLookaheadEarly => "router_lookahead_early",
            Self::RouterLookahead => "router_lookahead",
        }
    }
}

/// The measurement opt-in, the same environment variable North-Mini's
/// route-recall harness uses. Off, the two prediction points cost one
/// `var_os` lookup per token.
pub(super) fn measure_route_recall() -> bool {
    std::env::var_os("INKWELL_MEASURE_ROUTE_RECALL").is_some()
}

/// The route-dump sink, opened once from `INKWELL_DUMP_ROUTES=<path>`.
///
/// Measurement only, and recording only: nothing here is ever consulted for
/// routing. Off, it costs one `OnceLock` load per decode token — the env is
/// read exactly once, on the first call, and never again.
///
/// Each line is `position\tlayer\tid:resident,id:resident,...` for one sparse
/// layer of one decode position, where `resident` is `1` when all three of
/// that expert's FFN matrices were already GPU-resident when its route was
/// taken (the demand path would have hit the device cache) and `0` otherwise.
pub(super) fn route_dump() -> Option<&'static std::sync::Mutex<std::fs::File>> {
    static SINK: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> =
        std::sync::OnceLock::new();
    SINK.get_or_init(|| {
        let path = std::env::var_os("INKWELL_DUMP_ROUTES")?;
        std::fs::File::create(path).ok().map(std::sync::Mutex::new)
    })
    .as_ref()
}

/// Writes one dump line for `layer`'s real route at absolute position `pos`.
pub(super) fn dump_route_line(
    sink: &std::sync::Mutex<std::fs::File>,
    cache: &mut ExpertGpuCache,
    pos: usize,
    layer: usize,
    experts: &[u32],
) {
    use std::fmt::Write as _;
    use std::io::Write as _;
    // `speculative_expert_keys` returns the parts that are *not* resident, by
    // the same rule the prefetcher skips them by, so an expert is a device
    // hit exactly when it contributes none of them.
    let view = cache.residency_view();
    let missing = speculative_expert_keys(layer, experts, &|k| view.contains(k));
    let mut line = format!("{pos}\t{layer}\t");
    for (i, &e) in experts.iter().enumerate() {
        if i > 0 {
            line.push(',');
        }
        let resident = u8::from(!missing.iter().any(|(_, id)| *id == e as usize));
        let _ = write!(line, "{e}:{resident}");
    }
    line.push('\n');
    if let Ok(mut f) = sink.lock() {
        let _ = f.write_all(line.as_bytes());
    }
}

/// Runs `w`'s router on a *partial* residual — one of the two lookahead
/// points — and returns the expert ids it would pick. [`None`] when `w` is a
/// dense layer or its router is not loaded.
///
/// Deliberately goes through [`route_normed_with`], the same top-k rule the
/// real route uses, so a routing change cannot silently make the measurement
/// score a different rule.
pub(super) fn predict_route(
    cfg: &InklingConfig,
    w: &LayerWeights,
    partial: &[f32],
) -> Option<Vec<u32>> {
    predict_route_params(cfg, &w.router_params(), partial)
}

/// [`predict_route`] from detached router weights — what the background
/// predictor thread runs. Same norm, same top-k rule, same result.
///
/// `partial` may hold more than one row (`rows * hidden_dim`), which is what
/// a prefill or a speculative-verify forward hands it. Every row is routed
/// and the **union** of their experts is returned, first occurrence first:
/// the forward will resolve each row's route in turn against the same device
/// cache, so the set the reader should warm is the union, and warming it in
/// row order puts the rows that run first at the front of the queue. A
/// single-row call is bit-for-bit the old path.
pub(crate) fn predict_route_params(
    cfg: &InklingConfig,
    w: &RouterParams,
    partial: &[f32],
) -> Option<Vec<u32>> {
    let d = cfg.hidden_dim;
    if w.router.is_empty() || w.ffn_norm.len() != d || d == 0 || partial.len() % d != 0 {
        return None;
    }
    let rows = partial.len() / d;
    if rows == 0 {
        return None;
    }
    let mut union: Vec<u32> = Vec::with_capacity(rows * cfg.experts_used);
    for row in partial.chunks_exact(d) {
        let normed = inkwell_core::rms_norm(row, &w.ffn_norm, 1, d, cfg.rms_eps);
        for e in route_normed_params(cfg, w, &normed).routed_experts {
            if !union.contains(&e) {
                union.push(e);
            }
        }
    }
    Some(union)
}

/// Scores both variants' stored predictions for `layer` against the route its
/// real router just took, and records the recall.
///
/// A prediction is consumed (`mem::take`) as it is scored, so a layer whose
/// prediction could not be made — dense, or the next layer's weights not yet
/// resident — records nothing rather than scoring an empty set as a miss.
pub(super) fn record_lookahead_recall(state: &mut InklingState, layer: usize, actual: &[u32]) {
    let early = state
        .lookahead_early
        .get_mut(layer)
        .map(std::mem::take)
        .unwrap_or_default();
    let late = state
        .lookahead_late
        .get_mut(layer)
        .map(std::mem::take)
        .unwrap_or_default();
    for (predicted, predictor) in [
        (early, RoutePredictor::RouterLookaheadEarly),
        (late, RoutePredictor::RouterLookahead),
    ] {
        if predicted.is_empty() {
            continue;
        }
        let (hits, candidates) = route_recall_at_k(&predicted, actual);
        inkwell_telemetry::record_prefetch_prediction(predictor.telemetry_name(), candidates);
        inkwell_telemetry::record_prefetch_prediction_hits(predictor.telemetry_name(), hits);
    }
}
