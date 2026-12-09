//! North-Mini sigmoid routing, stable expert ranking, and speculative lookahead.

use super::{GgufFile, NorthMiniModel, RouterWeights, RoutingDecision};
use inkwell_telemetry::route_recall_at_k;

/// Stable expert ranking shared by actual routing and speculative prediction.
/// Sequential dot products preserve the model's floating-point order.
fn ranked_experts(router: &RouterWeights, normed: &[f32]) -> Vec<(usize, f32)> {
    let mut logits: Vec<(usize, f32)> = (0..router.num_experts)
        .map(|e| {
            let row = &router.data[e * router.hidden_dim..(e + 1) * router.hidden_dim];
            let dot = normed.iter().zip(row).map(|(a, b)| a * b).sum();
            (e, dot)
        })
        .collect();
    logits.sort_by(|a, b| b.1.total_cmp(&a.1));

    logits
}

/// Routes an already RMS-normalized row, avoiding a second normalization pass
/// for callers such as `forward_layer` that have computed it for attention.
pub(super) fn route_normed_impl(
    model: &NorthMiniModel,
    normed: &[f32],
    layer: usize,
) -> RoutingDecision {
    let router = model.router_weights[layer].as_ref().unwrap_or_else(|| {
        panic!("router weights for layer {layer} not loaded — call load_router_layer first")
    });
    assert_eq!(
        normed.len(),
        router.hidden_dim,
        "hidden state length must match the router's input dimension"
    );

    // `expert_gating_func = 2` in the header is llama.cpp's
    // `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID`. Sigmoid is applied per-expert
    // independently, not as a softmax over all experts, and it is monotonic,
    // so top-k can be selected on the raw logits and sigmoid applied only to
    // the picked ones.
    //
    // Ranking is shared with prediction; only real routing records recall.
    let logits = ranked_experts(router, normed);

    let top_k = &logits[..model.config.experts_used.min(logits.len())];

    let routed_experts: Vec<u32> = top_k
        .iter()
        .map(|&(e, _)| u32::try_from(e).unwrap_or(u32::MAX))
        .collect();
    // `cohere2moe.expert_weights_norm = false`: the sigmoid outputs are used
    // as-is, with no Mixtral-style renormalization to sum to 1.
    let routed_weights = top_k.iter().map(|&(_, l)| sigmoid(l)).collect();

    record_route_prediction_recall(model, layer, &routed_experts);
    record_router_lookahead_recall(model, layer, &routed_experts);

    RoutingDecision {
        routed_experts,
        routed_weights,
        shared_experts: Vec::new(),
        shared_weights: Vec::new(),
    }
}

/// Identifies which expert-route predictor a recall measurement is scoring.
///
/// The set is fixed at compile time so telemetry names are stable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum RoutePredictor {
    /// The experts the previous token routed at this layer.
    PreviousToken,
    /// The gate tensor's current GPU-resident heat ranking,
    /// `inkwell_core::ExpertGpuCache::hottest_for_tensor`.
    LayerHotset,
    /// Runs the next layer's router on the partial hidden state available
    /// while the current layer's `MoE` is still computing: `x + attn_out`, this
    /// layer's residual without its not-yet-ready `ffn_out` term.
    RouterLookahead,
    /// The same lookahead run at the start of the layer against `x` alone,
    /// dropping both the attention and the FFN term. Less informed than
    /// [`Self::RouterLookahead`] but available a full layer earlier.
    RouterLookaheadEarly,
}

impl RoutePredictor {
    pub(super) const fn telemetry_name(self) -> &'static str {
        match self {
            Self::PreviousToken => "previous_token",
            Self::LayerHotset => "layer_hotset",
            Self::RouterLookahead => "router_lookahead",
            Self::RouterLookaheadEarly => "router_lookahead_early",
        }
    }
}

/// Scores both router-lookahead predictors against `layer`'s actual route and
/// records the recall.
///
/// A layer with no stored prediction records nothing: scoring an empty
/// prediction as a miss would understate the predictor.
pub(super) fn record_router_lookahead_recall(model: &NorthMiniModel, layer: usize, actual: &[u32]) {
    for (slot, predictor) in [
        (&model.pilot_prediction, RoutePredictor::RouterLookahead),
        (
            &model.pilot_early_prediction,
            RoutePredictor::RouterLookaheadEarly,
        ),
    ] {
        let predictions = slot.borrow();
        let Some(predicted) = predictions.get(layer).filter(|p| !p.is_empty()) else {
            continue;
        };
        let (hits, candidates) = route_recall_at_k(predicted, actual);
        inkwell_telemetry::record_prefetch_prediction(predictor.telemetry_name(), candidates);
        inkwell_telemetry::record_prefetch_prediction_hits(predictor.telemetry_name(), hits);
    }
}

/// Scores [`RoutePredictor::PreviousToken`] against `layer`'s actual route,
/// then stores the actual IDs for the next token to be scored against.
pub(super) fn record_route_prediction_recall(model: &NorthMiniModel, layer: usize, actual: &[u32]) {
    let mut history = model.route_history.borrow_mut();
    let Some(previous) = history.get(layer) else {
        return;
    };
    let (hits, candidates) = route_recall_at_k(previous, actual);
    inkwell_telemetry::record_prefetch_prediction(
        RoutePredictor::PreviousToken.telemetry_name(),
        candidates,
    );
    inkwell_telemetry::record_prefetch_prediction_hits(
        RoutePredictor::PreviousToken.telemetry_name(),
        hits,
    );
    history[layer] = actual.to_vec();
}

impl NorthMiniModel {
    /// Predicts which experts layer `layer + 1` will route to, from the
    /// partial residual `x + attn_out` (or from `x` alone for the early
    /// variant), and stores the prediction for
    /// `record_router_lookahead_recall` to score.
    ///
    /// Measurement only and opt-in via `INKWELL_MEASURE_ROUTE_RECALL`; it
    /// costs one router matmul plus an `RMSNorm` per layer per token and never
    /// influences real routing.
    #[allow(clippy::too_many_lines)]
    pub(super) fn predict_next_layer_route(
        &self,
        x: &[f32],
        attn_out: Option<&[f32]>,
        layer: usize,
        predictor: RoutePredictor,
    ) {
        let next = layer + 1;
        if next >= self.config.num_layers || next < self.config.leading_dense_block_count {
            return;
        }
        let (Some(next_norm), Some(_)) = (
            self.attn_norm_weights[next].as_ref(),
            self.router_weights[next].as_ref(),
        ) else {
            return;
        };
        // `attn_out = None` is the early variant: predict from the layer input
        // alone, before attention has been dispatched.
        let partial: Vec<f32> = match attn_out {
            Some(attn) => x.iter().zip(attn).map(|(a, b)| a + b).collect(),
            None => x.to_vec(),
        };
        let normed = inkwell_core::rms_norm(
            &partial,
            next_norm,
            1,
            self.config.hidden_dim,
            self.config.rms_eps,
        );
        let router = self.router_weights[next]
            .as_ref()
            .expect("checked just above");
        let logits = ranked_experts(router, &normed);
        let predicted: Vec<u32> = logits[..self.config.experts_used.min(logits.len())]
            .iter()
            .map(|&(e, _)| u32::try_from(e).unwrap_or(u32::MAX))
            .collect();
        match predictor {
            RoutePredictor::RouterLookaheadEarly => {
                self.pilot_early_prediction.borrow_mut()[next] = predicted;
            }
            _ => self.pilot_prediction.borrow_mut()[next] = predicted,
        }
    }

    /// Issues speculative disk reads for the experts
    /// [`Self::predict_next_layer_route`] just predicted for layer
    /// `layer + 1`, skipping any already GPU-resident (those need no read
    /// at all). Non-blocking: the reads land in the prefetcher's own map
    /// and are consumed — or not — by the next layer's real miss path.
    pub(super) fn prefetch_predicted_experts(
        &self,
        layer: usize,
        file: &GgufFile,
        total_file_len: u64,
        expert_cache: &inkwell_gguf::ByteQuotaCache,
        gpu_expert_cache: &inkwell_core::ExpertGpuCache,
        early: bool,
    ) {
        let next = layer + 1;
        let Some(prefetcher) = expert_cache.prefetcher() else {
            return;
        };
        let predictions = if early {
            self.pilot_early_prediction.borrow()
        } else {
            self.pilot_prediction.borrow()
        };
        let Some(predicted) = predictions.get(next).filter(|p| !p.is_empty()) else {
            return;
        };
        let requests = self.experts_by_layer[next]
            .iter()
            .flat_map(|tensor| {
                predicted.iter().filter_map(move |&expert_id| {
                    let expert_index = usize::try_from(expert_id).ok()?;
                    let key = (tensor.name.clone(), expert_index);
                    // Skip anything resident in either tier: a GPU hit needs no
                    // read, and a RAM hit is served by `ByteQuotaCache`
                    // without consulting the prefetcher's landing zone.
                    if gpu_expert_cache.contains(&key) || expert_cache.contains(&key) {
                        return None;
                    }
                    let (offset, len) = inkwell_gguf::expert_slice_span(
                        file,
                        tensor,
                        expert_index,
                        total_file_len,
                    )?;
                    Some((key, offset, usize::try_from(len).ok()?))
                })
            })
            .collect::<Vec<_>>();
        prefetcher.request(requests);
    }

    /// Scores [`RoutePredictor::LayerHotset`] against this token's actual
    /// route, using `gpu_expert_cache`'s heat state as of the previous token.
    ///
    /// Candidates come from the gate tensor's resident experts only, since
    /// gate/up/down heat move together, and are limited to `experts_used` so
    /// the recall is comparable with the other predictors.
    pub(super) fn record_layer_hotset_recall(
        &self,
        layer: usize,
        gpu_expert_cache: &inkwell_core::ExpertGpuCache,
        actual: &[u32],
    ) {
        // Opt-in only: `hottest_for_tensor` walks and sorts the entire
        // resident heat map once per MoE layer per token, which is far too
        // expensive to leave on in the hot path.
        if std::env::var_os("INKWELL_MEASURE_ROUTE_RECALL").is_none() {
            return;
        }
        let Some(gate_tensor) = self.experts_by_layer[layer]
            .iter()
            .find(|t| t.name.contains("ffn_gate_exps"))
        else {
            return;
        };
        let candidates = gpu_expert_cache.hottest_for_tensor(&gate_tensor.name, actual.len());
        let (hits, total) = route_recall_at_k(&candidates, actual);
        inkwell_telemetry::record_prefetch_prediction(
            RoutePredictor::LayerHotset.telemetry_name(),
            total,
        );
        inkwell_telemetry::record_prefetch_prediction_hits(
            RoutePredictor::LayerHotset.telemetry_name(),
            hits,
        );
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
