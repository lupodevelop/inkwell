use super::routing::{predict_route, record_lookahead_recall};
use super::*;
use std::io::Cursor;

#[test]
#[allow(clippy::cast_precision_loss)]
fn grouped_prefill_matches_token_ffn_across_chunk_boundary() {
    let (mut model, file, bytes) = tiny_model();
    model
        .load_all(&mut Cursor::new(bytes.clone()), &file, bytes.len() as u64)
        .unwrap();
    let cfg = model.config().clone();
    let mut backend = inkwell_backend_cpu::CpuBackend::new();
    let mut cache = ExpertGpuCache::new(1024 * 1024);
    let mut reader = Cursor::new(bytes.clone());
    let weights = InMemoryWeights {
        model: &model,
        reader: RefCell::new(&mut reader),
        file: &file,
        total_file_len: bytes.len() as u64,
        current: 2,
    };
    for rows in [1, 2, 16, 19] {
        let input: Vec<f32> = (0..rows * cfg.hidden_dim)
            .map(|i| ((i * 17 % 31) as f32 - 15.0) / 16.0)
            .collect();
        let mut expected = Vec::new();
        for (token, row) in input.chunks_exact(cfg.hidden_dim).enumerate() {
            expected.extend(
                super::forward::moe_ffn(
                    &cfg,
                    &model.layers[2],
                    &weights,
                    &mut backend,
                    &mut cache,
                    2,
                    row,
                    token,
                    &mut NoTrace,
                )
                .unwrap(),
            );
        }
        let actual = super::forward::grouped_moe_ffn(
            &cfg,
            &model.layers[2],
            &weights,
            &mut backend,
            &mut cache,
            2,
            &input,
            &mut NoTrace,
        )
        .unwrap();
        assert_eq!(actual, expected, "rows={rows}");
    }
}

/// The device-cache half of the residency contract, unit-tested at the
/// cache: choosing what to speculate must skip anything already
/// GPU-resident, and must leave the cache exactly as it found it — same
/// resident bytes, same hit/miss counts, same eviction bookkeeping.
///
/// A `Vec` of keys, taking `&ExpertGpuCache`, is what makes budget
/// pressure a non-question: nothing here can insert, so nothing here can
/// evict, so a mispredict cannot displace a resident-class entry no
/// matter how tight the budget is. The assertions below would fail the
/// moment that signature grew a `&mut`.
#[test]
fn speculation_skips_resident_experts_and_leaves_the_device_cache_untouched() {
    use inkwell_backend_cpu::CpuBackend;

    let mut backend = CpuBackend::new();
    // A budget for one entry, so any insert this function might attempt
    // would have to evict the resident-class one to succeed.
    let mut cache = ExpertGpuCache::new(4 * 4);
    let already_there = Mat::key(
        &ffn_tensor_name(3, FfnPart::Up, FfnSlot::Routed(7)),
        Some(7),
    );
    cache
        .insert(
            &mut backend,
            &already_there,
            GgmlType::F32,
            &1.0f32.to_le_bytes().repeat(4),
            4,
        )
        .expect("seed one resident expert matrix");
    cache.mark_resident([already_there.clone()]);
    cache.unpin_all();

    let before = (
        cache.resident_bytes(),
        cache.hits,
        cache.misses,
        cache.evictions,
    );
    let keys = speculative_expert_keys(3, &[7, 11], &|key| cache.contains(key));
    assert_eq!(
        (
            cache.resident_bytes(),
            cache.hits,
            cache.misses,
            cache.evictions
        ),
        before,
        "choosing what to speculate must be a pure read of the cache"
    );
    assert!(
        cache.contains(&already_there),
        "the resident-class entry must still be there"
    );

    // Expert 7 keeps only the two parts that were not already resident;
    // expert 11 is cold, so all three of its parts are speculated.
    assert_eq!(keys.len(), 5, "got {keys:?}");
    assert!(
        !keys.contains(&(already_there.0.clone(), 7)),
        "an already-resident matrix must not be re-read: {keys:?}"
    );
    for part in [FfnPart::Gate, FfnPart::Up, FfnPart::Down] {
        assert!(
            keys.contains(&(ffn_tensor_name(3, part, FfnSlot::Routed(11)), 11)),
            "every part of a cold expert is speculated: {keys:?}"
        );
    }

    cache.free_all(&mut backend).expect("free test handles");
}

/// The two prediction points and the scoring step, wired together on the
/// tiny model without going through the env-var gate: a dense layer must
/// yield no prediction, a sparse one must yield `experts_used` ids, and
/// scoring must consume the prediction so it cannot be counted twice.
#[test]
fn lookahead_predicts_on_sparse_layers_and_scores_once() {
    let (mut model, file, bytes) = tiny_model();
    model
        .load_all(&mut Cursor::new(bytes.clone()), &file, bytes.len() as u64)
        .expect("tiny weights load");
    let cfg = model.config().clone();
    let x = vec![0.25f32; cfg.hidden_dim];

    assert!(
        predict_route(&cfg, &model.layers[1], &x).is_none(),
        "layer 1 is dense and has no router to run"
    );
    let predicted = predict_route(&cfg, &model.layers[2], &x).expect("layer 2 is sparse");
    assert_eq!(predicted.len(), cfg.experts_used);

    let mut state = model.new_state();
    state.lookahead_early[2] = predicted.clone();
    let before = inkwell_telemetry::prefetch_router_lookahead_early_candidates_total();
    record_lookahead_recall(&mut state, 2, &predicted);
    let after = inkwell_telemetry::prefetch_router_lookahead_early_candidates_total();
    assert_eq!(after - before, cfg.experts_used as u64);
    assert!(
        state.lookahead_early[2].is_empty(),
        "a scored prediction is consumed"
    );
    record_lookahead_recall(&mut state, 2, &predicted);
    assert_eq!(
        inkwell_telemetry::prefetch_router_lookahead_early_candidates_total(),
        after,
        "an already-scored layer records nothing"
    );
}

fn tiny_model() -> (InklingModel, GgufFile, Vec<u8>) {
    let bytes = tiny::tiny_gguf_bytes();
    let file = GgufFile::parse(Cursor::new(bytes.clone())).expect("tiny gguf parses");
    let model = InklingModel::from_gguf(&file).expect("tiny gguf has every required key");
    (model, file, bytes)
}

#[test]
fn tiny_weights_match_the_oracles_recorded_digests() {
    let digest = include_str!("../../inkwell-core/tests/fixtures/inkling/weights-digest.json");
    tiny::verify_against_digest(digest).expect("generated weights must be the oracle's");
}

#[test]
fn config_comes_from_metadata_not_constants() {
    let (model, _, _) = tiny_model();
    let c = model.config();
    assert_eq!(c.num_layers, 4);
    assert_eq!(c.hidden_dim, 16);
    assert_eq!(c.unpadded_vocab_size, 30);
    assert_eq!(c.num_experts, 4);
    assert_eq!(c.experts_used, 2);
    assert_eq!(c.shared_experts, 1);
    // Layer 2 is the one global layer.
    assert_eq!(
        (0..4).map(|i| c.is_local(i)).collect::<Vec<_>>(),
        vec![true, true, false, true]
    );
    assert_eq!(c.extent(0), 4);
    assert_eq!(c.extent(2), 8);
    assert!(!c.is_sparse(1) && c.is_sparse(2));
}

/// The `_exps.` infix splits streamed routed experts from the resident
/// block; `ffn_*_shexp` must land on the resident side.
#[test]
fn expert_bucketing_keeps_shared_experts_resident() {
    let (model, _, _) = tiny_model();
    assert!(model.expert_tensors(0).is_empty(), "layer 0 is dense");
    assert_eq!(model.expert_tensors(2).len(), 3, "gate/up/down _exps");
    assert!(
        model
            .dense_tensors()
            .iter()
            .any(|t| t.name == "blk.2.ffn_gate_shexp.weight"),
        "shared experts are resident, not streamed"
    );
    assert!(
        !model
            .expert_tensors(2)
            .iter()
            .any(|t| t.name.contains("shexp")),
        "shared experts must not be bucketed as routed"
    );
}

/// Per-layer head geometry is derived from `attn_k`'s shape, so the tiny
/// model's deliberate 1-vs-2 KV split survives the load.
#[test]
fn per_layer_kv_head_counts_come_from_tensor_shapes() {
    let (mut model, file, bytes) = tiny_model();
    let total = u64::try_from(bytes.len()).unwrap();
    model
        .load_all(&mut Cursor::new(bytes), &file, total)
        .expect("load");
    assert_eq!(model.layers[0].num_kv_heads, 2, "sliding layer");
    assert_eq!(model.layers[2].num_kv_heads, 1, "global layer");
    assert_eq!(model.layers[0].num_heads, 2);
    assert_eq!(model.layers[2].num_heads, 2);
}

/// The correction bias enters selection only. Forcing one expert's bias to
/// dominate must change `routed_experts` without changing the weight that
/// expert then receives — the `DeepSeek` loss-free-balancing semantics.
#[test]
fn correction_bias_moves_selection_but_not_weights() {
    let (mut model, file, bytes) = tiny_model();
    let total = u64::try_from(bytes.len()).unwrap();
    model
        .load_all(&mut Cursor::new(bytes), &file, total)
        .expect("load");

    let x: Vec<f32> = (0..16u16).map(|i| f32::from(i) * 0.05 - 0.4).collect();
    let before = model.route_normed(&x, 2);

    // Push a not-selected expert to the top of the selection key only.
    let victim = (0..4u32)
        .find(|e| !before.routed_experts.contains(e))
        .expect("top-2 of 4 leaves one out");
    let mut bias = model.layers[2].router_bias.to_vec();
    bias[victim as usize] += 100.0;
    model.layers[2].router_bias = bias.into();
    let after = model.route_normed(&x, 2);

    assert_eq!(
        after.routed_experts[0], victim,
        "a huge bias must win selection"
    );
    // Its weight is a bias-free sigmoid, so it is bounded by the scale the
    // whole set is normalized to — not inflated by the +100.
    let total_w: f32 =
        after.routed_weights.iter().sum::<f32>() + after.shared_weights.iter().sum::<f32>();
    let expect = model.config.expert_weights_scale * model.layers[2].gscale;
    assert!(
        (total_w - expect).abs() < 1e-4,
        "weights sum to route_scale*gscale = {expect}, got {total_w}"
    );
    assert!(
        after.routed_weights[0] < expect,
        "the biased expert's weight must stay a plain sigmoid share"
    );
}

/// Joint normalization means the shared expert competes for weight mass
/// with the routed ones — it is not a unit-weighted add-on.
#[test]
fn routing_weights_are_jointly_normalized_over_routed_and_shared() {
    let (mut model, file, bytes) = tiny_model();
    let total = u64::try_from(bytes.len()).unwrap();
    model
        .load_all(&mut Cursor::new(bytes), &file, total)
        .expect("load");
    let x: Vec<f32> = (0..16u16).map(|i| f32::from(i) * 0.03).collect();
    let dec = model.route_normed(&x, 3);
    assert_eq!(dec.routed_weights.len(), 2);
    assert_eq!(dec.shared_weights.len(), 1);
    let sum: f32 = dec.routed_weights.iter().sum::<f32>() + dec.shared_weights[0];
    let expect = model.config.expert_weights_scale * model.layers[3].gscale;
    assert!((sum - expect).abs() < 1e-5, "sum {sum} != {expect}");
}
