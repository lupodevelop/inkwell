use super::routing::{RoutePredictor, route_normed_impl};
use super::*;
use std::fs::File;
use std::path::Path;

fn tensor(name: &str, shape: Vec<u64>) -> TensorInfo {
    TensorInfo {
        name: name.to_string(),
        shape,
        ggml_type: inkwell_gguf::GgmlType::Q4K,
        offset: 0,
    }
}

#[test]
fn layer_index_extraction() {
    assert_eq!(layer_index_of("blk.0.attn_q.weight"), Some(0));
    assert_eq!(layer_index_of("blk.48.ffn_down_exps.weight"), Some(48));
    assert_eq!(layer_index_of("token_embd.weight"), None);
    assert_eq!(layer_index_of("output_norm.weight"), None);
}

/// Builds a synthetic GGUF with a dense layer 0, one `MoE` layer with
/// `_exps` tensors, and the cohere2moe metadata keys.
fn synthetic_northmini_gguf() -> GgufFile {
    use inkwell_gguf::GgufValue;
    use std::collections::HashMap;

    let mut metadata = HashMap::new();
    metadata.insert(
        "general.architecture".to_string(),
        GgufValue::String("cohere2moe".to_string()),
    );
    metadata.insert(format!("{ARCH_PREFIX}.block_count"), GgufValue::U32(2));
    metadata.insert(
        format!("{ARCH_PREFIX}.embedding_length"),
        GgufValue::U32(2048),
    );
    metadata.insert(format!("{ARCH_PREFIX}.expert_count"), GgufValue::U32(128));
    metadata.insert(
        format!("{ARCH_PREFIX}.expert_used_count"),
        GgufValue::U32(8),
    );
    metadata.insert(
        format!("{ARCH_PREFIX}.expert_feed_forward_length"),
        GgufValue::U32(768),
    );
    metadata.insert(
        format!("{ARCH_PREFIX}.attention.head_count"),
        GgufValue::U32(32),
    );
    metadata.insert(
        format!("{ARCH_PREFIX}.attention.head_count_kv"),
        GgufValue::U32(4),
    );
    metadata.insert(
        format!("{ARCH_PREFIX}.attention.key_length"),
        GgufValue::U32(128),
    );
    metadata.insert(
        format!("{ARCH_PREFIX}.attention.layer_norm_rms_epsilon"),
        GgufValue::F32(1e-6),
    );
    metadata.insert(format!("{ARCH_PREFIX}.logit_scale"), GgufValue::F32(1.0));
    metadata.insert(
        format!("{ARCH_PREFIX}.leading_dense_block_count"),
        GgufValue::U32(1),
    );
    metadata.insert(
        format!("{ARCH_PREFIX}.attention.sliding_window"),
        GgufValue::U32(4096),
    );
    metadata.insert(
        format!("{ARCH_PREFIX}.rope.freq_base"),
        GgufValue::F32(50000.0),
    );
    metadata.insert(
        format!("{ARCH_PREFIX}.rope.dimension_count"),
        GgufValue::U32(128),
    );
    metadata.insert(
        format!("{ARCH_PREFIX}.attention.sliding_window_pattern"),
        GgufValue::Array(vec![GgufValue::Bool(false), GgufValue::Bool(true)]),
    );

    let tensors = vec![
        tensor("token_embd.weight", vec![2048, 262_144]),
        tensor("blk.0.attn_q.weight", vec![2048, 4096]),
        tensor("blk.0.ffn_gate.weight", vec![2048, 3072]),
        tensor("blk.1.attn_q.weight", vec![2048, 4096]),
        tensor("blk.1.ffn_gate_inp.weight", vec![2048, 128]),
        tensor("blk.1.ffn_gate_exps.weight", vec![2048, 768, 128]),
        tensor("blk.1.ffn_up_exps.weight", vec![2048, 768, 128]),
        tensor("blk.1.ffn_down_exps.weight", vec![768, 2048, 128]),
    ];

    GgufFile {
        version: 3,
        metadata,
        tensors,
        alignment: inkwell_gguf::DEFAULT_ALIGNMENT,
        data_section_offset: inkwell_gguf::DEFAULT_ALIGNMENT,
    }
}

fn synthetic_router_model() -> NorthMiniModel {
    let mut file = synthetic_northmini_gguf();
    for (key, value) in [
        ("embedding_length", 2),
        ("expert_count", 3),
        ("expert_used_count", 2),
    ] {
        file.metadata
            .insert(metadata_key(key), inkwell_gguf::GgufValue::U32(value));
    }
    let mut model = NorthMiniModel::from_gguf(&file).expect("synthetic model");
    let logit = 3.0_f32.ln();
    model.router_weights[1] = Some(RouterWeights {
        hidden_dim: 2,
        num_experts: 3,
        data: vec![logit, 0.0, logit, 0.0, -logit, 0.0],
    });
    model.attn_norm_weights[1] = Some(vec![1.0, 1.0]);
    model
}

#[test]
fn routing_preserves_tie_order_and_unnormalized_sigmoid_weights() {
    let model = synthetic_router_model();
    let route = route_normed_impl(&model, &[1.0, 0.0], 1);
    assert_eq!(route.routed_experts, [0, 1]);
    for weight in route.routed_weights {
        assert!((weight - 0.75).abs() < 1e-6);
    }
    assert!(route.shared_experts.is_empty());
    assert!(route.shared_weights.is_empty());
}

#[test]
fn lookahead_uses_the_real_routing_order_without_consuming_predictions() {
    let model = synthetic_router_model();
    model.pilot_prediction.borrow_mut()[1] = vec![2];
    model.predict_next_layer_route(&[1.0, 0.0], None, 0, RoutePredictor::RouterLookaheadEarly);
    let predicted = model.pilot_early_prediction.borrow()[1].clone();
    assert_eq!(predicted, [0, 1]);
    assert_eq!(model.pilot_prediction.borrow()[1], [2]);
    let route = model.route(&[1.0, 0.0], 1);
    assert_eq!(predicted, route.routed_experts);
}

#[test]
fn from_gguf_reads_real_confirmed_hyperparameters() {
    let file = synthetic_northmini_gguf();
    let model = NorthMiniModel::from_gguf(&file).expect("parse config");
    assert_eq!(model.config.num_layers, 2);
    assert_eq!(model.config.hidden_dim, 2048);
    assert_eq!(model.config.num_experts, 128);
    assert_eq!(model.config.experts_used, 8);
    assert_eq!(model.config.expert_ffn_dim, 768);
    assert_eq!(model.config.num_heads, 32);
    assert_eq!(model.config.num_kv_heads, 4);
    assert_eq!(model.config.head_dim, 128);
    assert_eq!(model.config.leading_dense_block_count, 1);
    assert_eq!(model.config.sliding_window, 4096);
    assert_eq!(model.config.sliding_window_pattern, vec![false, true]);
    assert!((model.config.rope_freq_base - 50000.0).abs() < f32::EPSILON);
    assert_eq!(model.config.rope_dim, 128);
}

#[test]
fn layer_zero_has_no_expert_tensors() {
    let file = synthetic_northmini_gguf();
    let model = NorthMiniModel::from_gguf(&file).expect("parse config");
    assert!(model.expert_tensors(0).is_empty());
}

#[test]
fn layer_one_has_three_expert_tensors() {
    let file = synthetic_northmini_gguf();
    let model = NorthMiniModel::from_gguf(&file).expect("parse config");
    assert_eq!(model.expert_tensors(1).len(), 3);
}

#[test]
fn dense_tensors_exclude_expert_tensors() {
    let file = synthetic_northmini_gguf();
    let model = NorthMiniModel::from_gguf(&file).expect("parse config");
    assert!(
        model
            .dense_tensors()
            .iter()
            .all(|t| !t.name.contains("_exps."))
    );
    // token_embd + blk.0.attn_q + blk.0.ffn_gate + blk.1.attn_q + blk.1.ffn_gate_inp
    assert_eq!(model.dense_tensors().len(), 5);
}

#[test]
fn active_experts_per_token_has_no_shared_experts() {
    let file = synthetic_northmini_gguf();
    let model = NorthMiniModel::from_gguf(&file).expect("parse config");
    assert_eq!(model.active_experts_per_token(), (8, 0));
}

#[test]
fn missing_required_metadata_key_errors_instead_of_panicking() {
    let mut file = synthetic_northmini_gguf();
    file.metadata.remove(&format!("{ARCH_PREFIX}.block_count"));
    let err = NorthMiniModel::from_gguf(&file).unwrap_err();
    assert!(matches!(err, ModelError::MissingMetadata(_)));
}

/// End-to-end sigmoid routing on layer 1 of the real file, the first `MoE`
/// layer: layer 0 is dense and has no `ffn_gate_inp`.
#[test]
#[ignore = "requires the ~9.78GB North-Mini GGUF file under models/"]
fn routes_a_real_token_through_layer_one() {
    use std::fs::File;
    use std::io::BufReader;
    use std::path::Path;

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");

    if !path.exists() {
        eprintln!("skipping: {path:?} not present");

        return;
    }
    let gguf = {
        let f = File::open(&path)
            .expect("download the North-Mini GGUF file first — see module doc comment");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };

    let mut model = NorthMiniModel::from_gguf(&gguf).expect("build NorthMiniModel");
    assert_eq!(model.config.num_layers, 49);
    assert_eq!(model.config.hidden_dim, 2048);
    assert_eq!(model.config.num_experts, 128);
    assert_eq!(model.config.experts_used, 8);

    let mut backend = inkwell_backend_cpu::CpuBackend::new();
    let mut attn_cache = AttentionWeightCache::new();
    model
        .load_attention_layer(
            File::open(&path).unwrap(),
            &gguf,
            1,
            &mut backend,
            &mut attn_cache,
        )
        .expect("load layer 1 attn_norm + Q/K/V/O weights");
    model
        .load_router_layer(File::open(&path).unwrap(), &gguf, 1)
        .expect("load layer 1 router weights");

    let hidden_dim = model.config.hidden_dim;
    #[allow(clippy::cast_precision_loss)] // i % 7 < 7, always exact
    let hidden_state: Vec<f32> = (0..hidden_dim).map(|i| (i % 7) as f32 - 3.0).collect();

    let decision = model.route(&hidden_state, 1);
    let normalized = inkwell_core::rms_norm(
        &hidden_state,
        model.attn_norm_weights[1].as_ref().unwrap(),
        1,
        hidden_dim,
        model.config.rms_eps,
    );
    let normalized_decision = route_normed_impl(&model, &normalized, 1);
    assert_eq!(decision.routed_experts, normalized_decision.routed_experts);
    assert_eq!(decision.routed_weights, normalized_decision.routed_weights);
    assert_eq!(decision.routed_experts.len(), 8);
    assert!(decision.shared_experts.is_empty());

    let mut seen = decision.routed_experts.clone();
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), 8, "routed experts must be distinct");
    assert!(decision.routed_experts.iter().all(|&e| e < 128));

    // Unrenormalized sigmoid outputs: each weight is an independent
    // sigmoid(logit) in (0, 1), not a distribution summing to 1.
    for &w in &decision.routed_weights {
        assert!((0.0..=1.0).contains(&w), "sigmoid output out of range: {w}");
    }
}

/// End-to-end GQA attention block on real layer-1 weights. Checks the
/// output is finite and differs from the input; it is not compared
/// against a reference decoder.
#[test]
#[ignore = "requires the ~9.78GB North-Mini GGUF file under models/"]
fn attention_forward_runs_on_real_embeddings() {
    use inkwell_backend_cpu::CpuBackend;
    use std::fs::File;
    use std::io::BufReader;
    use std::path::Path;

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");

    if !path.exists() {
        eprintln!("skipping: {path:?} not present");

        return;
    }
    let gguf = {
        let f = File::open(&path)
            .expect("download the North-Mini GGUF file first — see module doc comment");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };

    let mut model = NorthMiniModel::from_gguf(&gguf).expect("build NorthMiniModel");
    let mut backend = CpuBackend::new();
    let mut attn_cache = AttentionWeightCache::new();
    model
        .load_attention_layer(
            File::open(&path).unwrap(),
            &gguf,
            1,
            &mut backend,
            &mut attn_cache,
        )
        .expect("load layer 1 attn_norm + Q/K/V/O weights");

    let hidden_dim = model.config.hidden_dim;
    let seq_len = 4;
    #[allow(clippy::cast_precision_loss)] // i % 11 < 11, always exact
    let x: Vec<f32> = (0..seq_len * hidden_dim)
        .map(|i| (i % 11) as f32 / 10.0 - 0.5)
        .collect();
    let normed = inkwell_core::rms_norm(
        &x,
        model.attn_norm_weights[1].as_ref().unwrap(),
        seq_len,
        hidden_dim,
        model.config.rms_eps,
    );

    let attn_out = model.attention_forward(&normed, seq_len, 1, &mut backend, None);

    assert_eq!(attn_out.len(), seq_len * hidden_dim);
    assert!(attn_out.iter().all(|v| v.is_finite()));
    assert!(
        attn_out.iter().zip(&x).any(|(a, b)| (a - b).abs() > 1e-6),
        "attention output should differ from the raw input"
    );
}

/// End-to-end dense `SwiGLU` FFN on real layer-0 weights, the only dense
/// layer. Checks finite and changed-from-input, not numeric correctness.
#[test]
#[ignore = "requires the ~9.78GB North-Mini GGUF file under models/"]
fn dense_ffn_forward_runs_on_real_layer_zero_weights() {
    use inkwell_backend_cpu::CpuBackend;
    use std::fs::File;
    use std::io::BufReader;
    use std::path::Path;

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");

    if !path.exists() {
        eprintln!("skipping: {path:?} not present");

        return;
    }
    let gguf = {
        let f = File::open(&path)
            .expect("download the North-Mini GGUF file first — see module doc comment");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };

    let mut model = NorthMiniModel::from_gguf(&gguf).expect("build NorthMiniModel");
    let mut backend = CpuBackend::new();
    let mut attn_cache = AttentionWeightCache::new();
    model
        .load_dense_ffn_layer(
            File::open(&path).unwrap(),
            &gguf,
            0,
            &mut backend,
            &mut attn_cache,
        )
        .expect("load layer 0 dense ffn_gate/up/down weights");

    let hidden_dim = model.config.hidden_dim;
    let seq_len = 3;
    #[allow(clippy::cast_precision_loss)] // i % 13 < 13, always exact
    let normed: Vec<f32> = (0..seq_len * hidden_dim)
        .map(|i| (i % 13) as f32 / 12.0 - 0.5)
        .collect();

    let ffn_out = model.dense_ffn_forward(&normed, seq_len, 0, &mut backend);

    assert_eq!(ffn_out.len(), seq_len * hidden_dim);
    assert!(ffn_out.iter().all(|v| v.is_finite()));
    assert!(
        ffn_out
            .iter()
            .zip(&normed)
            .any(|(a, b)| (a - b).abs() > 1e-6),
        "FFN output should differ from the normed input"
    );
}

/// End-to-end sigmoid-gated `MoE` FFN on real layer-1 weights: a real
/// routing decision, real expert slices, combined by sigmoid weights.
#[test]
#[ignore = "requires the ~9.78GB North-Mini GGUF file under models/"]
fn moe_ffn_forward_runs_on_real_layer_one_weights() {
    use inkwell_backend_cpu::CpuBackend;
    use std::fs::File;
    use std::io::BufReader;
    use std::path::Path;

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");

    if !path.exists() {
        eprintln!("skipping: {path:?} not present");

        return;
    }
    let gguf = {
        let f = File::open(&path)
            .expect("download the North-Mini GGUF file first — see module doc comment");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };

    let mut model = NorthMiniModel::from_gguf(&gguf).expect("build NorthMiniModel");
    let mut backend = CpuBackend::new();
    let mut attn_cache = AttentionWeightCache::new();
    model
        .load_attention_layer(
            File::open(&path).unwrap(),
            &gguf,
            1,
            &mut backend,
            &mut attn_cache,
        )
        .expect("load layer 1 attn_norm + Q/K/V/O weights");
    model
        .load_router_layer(File::open(&path).unwrap(), &gguf, 1)
        .expect("load layer 1 router weights");

    let hidden_dim = model.config.hidden_dim;
    #[allow(clippy::cast_precision_loss)] // i % 7 < 7, always exact
    let normed_row: Vec<f32> = (0..hidden_dim).map(|i| (i % 7) as f32 - 3.0).collect();

    let decision = model.route(&normed_row, 1);

    let mut expert_cache = inkwell_gguf::ByteQuotaCache::new(64 * 1024 * 1024);
    let mut gpu_expert_cache = inkwell_core::ExpertGpuCache::new(64 * 1024 * 1024);
    let ffn_out = model
        .moe_ffn_forward(
            &normed_row,
            1,
            &decision,
            &path,
            &gguf,
            &mut backend,
            &mut expert_cache,
            &mut gpu_expert_cache,
        )
        .expect("moe_ffn_forward should succeed");

    assert_eq!(ffn_out.len(), hidden_dim);
    assert!(ffn_out.iter().all(|v| v.is_finite()));
    assert!(
        ffn_out.iter().any(|&v| v != 0.0),
        "FFN output should be nonzero with 8 real routed experts contributing"
    );
}

/// End-to-end parallel-block layer forward on real layer-0 weights: norm
/// once, attention and the dense FFN from the same normed input, one
/// combined residual.
#[test]
#[ignore = "requires the ~9.78GB North-Mini GGUF file under models/"]
fn forward_layer_runs_on_real_dense_layer_zero() {
    use inkwell_backend_cpu::CpuBackend;
    use std::io::BufReader;

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");

    if !path.exists() {
        eprintln!("skipping: {path:?} not present");

        return;
    }
    let gguf = {
        let f = File::open(&path)
            .expect("download the North-Mini GGUF file first — see module doc comment");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };

    let mut model = NorthMiniModel::from_gguf(&gguf).expect("build NorthMiniModel");
    let mut backend = CpuBackend::new();
    let mut attn_cache = AttentionWeightCache::new();
    model
        .load_attention_layer(
            File::open(&path).unwrap(),
            &gguf,
            0,
            &mut backend,
            &mut attn_cache,
        )
        .expect("load layer 0 attn_norm + Q/K/V/O weights");
    model
        .load_dense_ffn_layer(
            File::open(&path).unwrap(),
            &gguf,
            0,
            &mut backend,
            &mut attn_cache,
        )
        .expect("load layer 0 dense ffn_gate/up/down weights");

    let hidden_dim = model.config.hidden_dim;
    let seq_len = 3;
    #[allow(clippy::cast_precision_loss)] // i % 11 < 11, always exact
    let x: Vec<f32> = (0..seq_len * hidden_dim)
        .map(|i| (i % 11) as f32 / 10.0 - 0.5)
        .collect();

    let mut expert_cache = inkwell_gguf::ByteQuotaCache::new(64 * 1024 * 1024);
    let mut gpu_expert_cache = inkwell_core::ExpertGpuCache::new(64 * 1024 * 1024);
    let out = model
        .forward_layer(
            &x,
            seq_len,
            0,
            &path,
            &gguf,
            &mut backend,
            None,
            &mut expert_cache,
            &mut gpu_expert_cache,
        )
        .expect("forward_layer should succeed");

    assert_eq!(out.len(), seq_len * hidden_dim);
    assert!(out.iter().all(|v| v.is_finite()));
    assert!(
        out.iter().zip(&x).any(|(a, b)| (a - b).abs() > 1e-6),
        "layer output should differ from the raw input"
    );
}

/// As `forward_layer_runs_on_real_dense_layer_zero`, but on the `MoE` path:
/// exercises routing and `moe_ffn_forward` per position.
#[test]
#[ignore = "requires the ~9.78GB North-Mini GGUF file under models/"]
fn forward_layer_runs_on_real_moe_layer_one() {
    use inkwell_backend_cpu::CpuBackend;
    use std::io::BufReader;

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");

    if !path.exists() {
        eprintln!("skipping: {path:?} not present");

        return;
    }
    let gguf = {
        let f = File::open(&path)
            .expect("download the North-Mini GGUF file first — see module doc comment");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };

    let mut model = NorthMiniModel::from_gguf(&gguf).expect("build NorthMiniModel");
    let mut backend = CpuBackend::new();
    let mut attn_cache = AttentionWeightCache::new();
    model
        .load_attention_layer(
            File::open(&path).unwrap(),
            &gguf,
            1,
            &mut backend,
            &mut attn_cache,
        )
        .expect("load layer 1 attn_norm + Q/K/V/O weights");
    model
        .load_router_layer(File::open(&path).unwrap(), &gguf, 1)
        .expect("load layer 1 router weights");

    let hidden_dim = model.config.hidden_dim;
    let seq_len = 2;
    #[allow(clippy::cast_precision_loss)] // i % 11 < 11, always exact
    let x: Vec<f32> = (0..seq_len * hidden_dim)
        .map(|i| (i % 11) as f32 / 10.0 - 0.5)
        .collect();

    let mut expert_cache = inkwell_gguf::ByteQuotaCache::new(64 * 1024 * 1024);
    let mut gpu_expert_cache = inkwell_core::ExpertGpuCache::new(64 * 1024 * 1024);
    let out = model
        .forward_layer(
            &x,
            seq_len,
            1,
            &path,
            &gguf,
            &mut backend,
            None,
            &mut expert_cache,
            &mut gpu_expert_cache,
        )
        .expect("forward_layer should succeed");

    assert_eq!(out.len(), seq_len * hidden_dim);
    assert!(out.iter().all(|v| v.is_finite()));
    assert!(
        out.iter().zip(&x).any(|(a, b)| (a - b).abs() > 1e-6),
        "layer output should differ from the raw input"
    );
}

/// Wraps a `CpuBackend` but panics if the decode residual path reaches
/// `rms_norm_device`, `add_device` or `matvec_device`: dispatching those
/// standalone costs more than the CPU loop they would replace.
/// Everything else delegates, so the wrapped pass still computes a real
/// result.
struct PanicsOnDeviceResidual(inkwell_backend_cpu::CpuBackend);

impl inkwell_core::ComputeBackend for PanicsOnDeviceResidual {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn upload(
        &mut self,
        weights: &[f32],
    ) -> Result<inkwell_core::DeviceHandle, inkwell_core::BackendError> {
        self.0.upload(weights)
    }

    fn matvec(
        &self,
        weights: inkwell_core::DeviceHandle,
        input: &[f32],
    ) -> Result<Vec<f32>, inkwell_core::BackendError> {
        self.0.matvec(weights, input)
    }

    fn align_requirements(&self) -> inkwell_core::AlignSpec {
        self.0.align_requirements()
    }

    fn free(
        &mut self,
        handle: inkwell_core::DeviceHandle,
    ) -> Result<(), inkwell_core::BackendError> {
        self.0.free(handle)
    }

    fn rms_norm_device(
        &mut self,
        _input: inkwell_core::DeviceHandle,
        _weight: inkwell_core::DeviceHandle,
        _rows: usize,
        _dim: usize,
        _eps: f32,
    ) -> Result<inkwell_core::DeviceHandle, inkwell_core::BackendError> {
        panic!("forward_layer's decode path must not call rms_norm_device")
    }

    fn add_device(
        &mut self,
        _lhs: inkwell_core::DeviceHandle,
        _rhs: inkwell_core::DeviceHandle,
        _len: usize,
    ) -> Result<inkwell_core::DeviceHandle, inkwell_core::BackendError> {
        panic!("forward_layer's decode path must not call add_device")
    }

    fn matvec_device(
        &mut self,
        _weights: inkwell_core::DeviceHandle,
        _input: inkwell_core::DeviceHandle,
        _rows: usize,
        _k_dim: usize,
    ) -> Result<inkwell_core::DeviceHandle, inkwell_core::BackendError> {
        panic!("forward_layer's decode path must not call matvec_device")
    }
}

/// Single-token decode (`seq_len == 1` with a live `KvCache`) must fall
/// through to the host `x + attn_out + ffn_out` loop.
#[test]
#[ignore = "requires the ~9.78GB North-Mini GGUF file under models/"]
fn forward_layer_decode_step_does_not_submit_device_residual() {
    use std::io::BufReader;

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");

    if !path.exists() {
        eprintln!("skipping: {path:?} not present");

        return;
    }
    let gguf = {
        let f = File::open(&path)
            .expect("download the North-Mini GGUF file first — see module doc comment");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };

    let mut model = NorthMiniModel::from_gguf(&gguf).expect("build NorthMiniModel");
    let mut backend = PanicsOnDeviceResidual(inkwell_backend_cpu::CpuBackend::new());
    let mut attn_cache = AttentionWeightCache::new();
    model
        .load_attention_layer(
            File::open(&path).unwrap(),
            &gguf,
            1,
            &mut backend,
            &mut attn_cache,
        )
        .expect("load layer 1 attn_norm + Q/K/V/O weights");
    model
        .load_router_layer(File::open(&path).unwrap(), &gguf, 1)
        .expect("load layer 1 router weights");

    let hidden_dim = model.config.hidden_dim;
    #[allow(clippy::cast_precision_loss)] // i % 11 < 11, always exact
    let x: Vec<f32> = (0..hidden_dim)
        .map(|i| (i % 11) as f32 / 10.0 - 0.5)
        .collect();

    let kv_dim = model.kv_dim();
    let head_dim = model.head_dim();
    let mut kv_cache =
        inkwell_core::KvCache::with_capacity(model.num_layers(), 8, kv_dim, head_dim);
    let mut expert_cache = inkwell_gguf::ByteQuotaCache::new(64 * 1024 * 1024);
    let mut gpu_expert_cache = inkwell_core::ExpertGpuCache::new(64 * 1024 * 1024);
    let out = model
        .forward_layer(
            &x,
            1,
            1,
            &path,
            &gguf,
            &mut backend,
            Some(kv_cache.layer_mut(1)),
            &mut expert_cache,
            &mut gpu_expert_cache,
        )
        .expect("forward_layer should succeed on the plain CPU fallback path");

    assert_eq!(out.len(), hidden_dim);
    assert!(out.iter().all(|v| v.is_finite()));
}

/// Smallest slice covering embedding lookup and the tied output
/// projection: token ids to `embed_tokens`, one dense layer,
/// `compute_logits`, `argmax`.
#[test]
#[ignore = "requires the ~9.78GB North-Mini GGUF file under models/"]
fn embed_forward_logits_round_trip_on_real_layer_zero() {
    use inkwell_backend_cpu::CpuBackend;
    use std::io::BufReader;

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");

    if !path.exists() {
        eprintln!("skipping: {path:?} not present");

        return;
    }
    let gguf = {
        let f = File::open(&path)
            .expect("download the North-Mini GGUF file first — see module doc comment");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };

    let mut model = NorthMiniModel::from_gguf(&gguf).expect("build NorthMiniModel");
    let mut backend = CpuBackend::new();
    let mut attn_cache = AttentionWeightCache::new();
    model
        .load_attention_layer(
            File::open(&path).unwrap(),
            &gguf,
            0,
            &mut backend,
            &mut attn_cache,
        )
        .expect("load layer 0 attn_norm + Q/K/V/O weights");
    model
        .load_dense_ffn_layer(
            File::open(&path).unwrap(),
            &gguf,
            0,
            &mut backend,
            &mut attn_cache,
        )
        .expect("load layer 0 dense ffn_gate/up/down weights");
    model
        .load_token_embd(&path, &gguf)
        .expect("load token_embd");

    // Arbitrary in-vocabulary token ids standing in for tokenizer output.
    let token_ids = [1u32, 2, 3, 42];
    let seq_len = token_ids.len();
    let hidden_dim = model.config.hidden_dim;

    let x = model.embed_tokens(&token_ids);
    assert_eq!(x.len(), seq_len * hidden_dim);
    assert!(x.iter().all(|v| v.is_finite()));

    let mut embd_handle = None;
    let mut expert_cache = inkwell_gguf::ByteQuotaCache::new(64 * 1024 * 1024);
    let mut gpu_expert_cache = inkwell_core::ExpertGpuCache::new(64 * 1024 * 1024);
    let hidden = model
        .forward_layer(
            &x,
            seq_len,
            0,
            &path,
            &gguf,
            &mut backend,
            None,
            &mut expert_cache,
            &mut gpu_expert_cache,
        )
        .expect("forward_layer should succeed");

    let logits = model
        .compute_logits(
            &hidden,
            seq_len,
            &path,
            &gguf,
            &mut backend,
            &mut embd_handle,
        )
        .expect("compute_logits should succeed");
    let vocab_size = logits.len() / seq_len;
    assert!(logits.iter().all(|v| v.is_finite()));

    let predicted = inkwell_core::argmax_rows(&logits, seq_len, vocab_size);
    assert_eq!(predicted.len(), seq_len);
    assert!(predicted.iter().all(|&id| id < vocab_size));
}

/// First generated token end to end over every layer: text, BPE tokens,
/// embeddings, `load_all_layers` and `forward_all_layers`, tied-embedding
/// logits, greedy argmax. The heaviest test in this crate; it takes
/// significant wall-clock time.
#[test]
#[ignore = "requires the ~9.78GB North-Mini GGUF file under models/"]
fn generates_one_real_token_from_real_text() {
    use inkwell_backend_cpu::CpuBackend;
    use inkwell_core::Tokenizer as _;
    use inkwell_tokenizer_bpe::BpeTokenizer;
    use std::io::BufReader;

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");

    if !path.exists() {
        eprintln!("skipping: {path:?} not present");

        return;
    }
    let gguf = {
        let f = File::open(&path)
            .expect("download the North-Mini GGUF file first — see module doc comment");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };

    let tokenizer = BpeTokenizer::from_gguf(&gguf).expect("build tokenizer from real vocab/merges");
    let text = "The capital of France is";
    let token_ids = tokenizer.encode(text);
    let seq_len = token_ids.len();
    println!("{text:?} -> {token_ids:?} ({seq_len} tokens)");

    let mut model = NorthMiniModel::from_gguf(&gguf).expect("build NorthMiniModel");
    let mut backend = CpuBackend::new();
    let mut attn_cache = AttentionWeightCache::new();
    model
        .load_all_layers(&path, &gguf, &mut backend, &mut attn_cache)
        .expect("load all 49 layers' weights");

    let x = model.embed_tokens(&token_ids);

    let mut embd_handle = None;
    let mut expert_cache = inkwell_gguf::ByteQuotaCache::new(64 * 1024 * 1024);
    let mut gpu_expert_cache = inkwell_core::ExpertGpuCache::new(64 * 1024 * 1024);
    let start = std::time::Instant::now();
    let hidden = model
        .forward_all_layers(
            &x,
            seq_len,
            &path,
            &gguf,
            &mut backend,
            None,
            &mut expert_cache,
            &mut gpu_expert_cache,
        )
        .expect("forward through all 49 layers");
    println!("forward_all_layers: {:.2}s", start.elapsed().as_secs_f64());

    let vocab_size = tokenizer.vocab_size();
    let logits = model
        .compute_logits(
            &hidden,
            seq_len,
            &path,
            &gguf,
            &mut backend,
            &mut embd_handle,
        )
        .expect("compute real logits");
    assert_eq!(logits.len(), seq_len * vocab_size);
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "logits must be finite"
    );

    let last_row = &logits[(seq_len - 1) * vocab_size..seq_len * vocab_size];
    let next_id = inkwell_core::argmax(last_row);
    let next_token = tokenizer.decode(&[u32::try_from(next_id).unwrap()]);
    println!("{text:?} + {next_token:?} (id {next_id})");

    let mut ranked: Vec<(usize, f32)> = last_row.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (rank, &(id, logit)) in ranked.iter().take(10).enumerate() {
        let tok = tokenizer.decode(&[u32::try_from(id).unwrap()]);
        println!("  #{rank}: id={id} logit={logit:.4} tok={tok:?}");
    }
    // llama.cpp on the same file and prompt at temperature 0 continues
    // "The capital of France is Paris."; check where " Paris" ranks here.
    let paris_ids = tokenizer.encode(" Paris");
    println!("  ' Paris' encodes as {paris_ids:?}");
    // `encode` prepends BOS, so the " Paris" token is the last id.
    if let Some(&first_paris_id) = paris_ids.last() {
        let paris_rank = ranked
            .iter()
            .position(|&(id, _)| id == first_paris_id as usize);
        println!(
            "  ' Paris' token id={first_paris_id} rank={paris_rank:?} logit={:?}",
            last_row.get(first_paris_id as usize)
        );
    }

    assert!(next_id < vocab_size);
}

/// Multi-step decode loop reusing one `ByteQuotaCache` with a budget
/// tight enough to force eviction.
///
/// Several steps are required: each layer's routed experts are read at
/// most once per token, so a cache hit is only possible when a later
/// token routes the same expert again.
#[test]
#[ignore = "requires the ~9.78GB North-Mini GGUF file under models/"]
#[allow(clippy::too_many_lines)]
fn generates_three_tokens_with_tight_expert_cache_budget() {
    use inkwell_backend_cpu::CpuBackend;
    use inkwell_core::Tokenizer as _;
    use inkwell_tokenizer_bpe::BpeTokenizer;
    use std::io::BufReader;

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");

    if !path.exists() {
        eprintln!("skipping: {path:?} not present");

        return;
    }
    let gguf = {
        let f = File::open(&path)
            .expect("download the North-Mini GGUF file first — see module doc comment");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };

    let tokenizer = BpeTokenizer::from_gguf(&gguf).expect("build tokenizer from real vocab/merges");
    let text = "The capital of France is";
    let mut token_ids = tokenizer.encode(text);
    let prompt_len = token_ids.len();

    let mut model = NorthMiniModel::from_gguf(&gguf).expect("build NorthMiniModel");
    let mut backend = CpuBackend::new();
    let mut attn_cache = AttentionWeightCache::new();
    model
        .load_all_layers(&path, &gguf, &mut backend, &mut attn_cache)
        .expect("load all 49 layers' weights");

    let mut embd_handle = None;
    // Small enough to hold only a handful of expert slices at a time, so
    // nearly every insert evicts.
    let mut expert_cache = inkwell_gguf::ByteQuotaCache::new(2 * 1024 * 1024);
    let mut gpu_expert_cache = inkwell_core::ExpertGpuCache::new(2 * 1024 * 1024);
    let mut kv_cache = inkwell_core::KvCache::new(model.config.num_layers);
    let vocab_size = tokenizer.vocab_size();

    // Step 0: prefill the whole prompt at once.
    let x = model.embed_tokens(&token_ids);
    let hidden = model
        .forward_all_layers(
            &x,
            prompt_len,
            &path,
            &gguf,
            &mut backend,
            Some(&mut kv_cache),
            &mut expert_cache,
            &mut gpu_expert_cache,
        )
        .expect("prefill forward should succeed");
    let logits = model
        .compute_logits(
            &hidden,
            prompt_len,
            &path,
            &gguf,
            &mut backend,
            &mut embd_handle,
        )
        .expect("compute logits should succeed");
    let last_row = &logits[(prompt_len - 1) * vocab_size..prompt_len * vocab_size];
    let mut next_id = inkwell_core::argmax(last_row);
    token_ids.push(u32::try_from(next_id).unwrap());

    // One new token at a time, reusing `kv_cache` and `expert_cache`:
    // this is where cross-step expert reuse or refetch can happen.
    for step in 1..=3 {
        let last_token = [*token_ids.last().unwrap()];
        let x = model.embed_tokens(&last_token);
        let hidden = model
            .forward_all_layers(
                &x,
                1,
                &path,
                &gguf,
                &mut backend,
                Some(&mut kv_cache),
                &mut expert_cache,
                &mut gpu_expert_cache,
            )
            .unwrap_or_else(|e| panic!("decode step {step} forward should succeed: {e}"));
        let logits = model
            .compute_logits(&hidden, 1, &path, &gguf, &mut backend, &mut embd_handle)
            .unwrap_or_else(|e| panic!("decode step {step} logits should succeed: {e}"));
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "step {step}: logits must be finite"
        );
        next_id = inkwell_core::argmax(&logits);
        assert!(
            next_id < vocab_size,
            "step {step}: token id must be in vocab"
        );
        token_ids.push(u32::try_from(next_id).unwrap());
    }

    let generated: String = tokenizer.decode(&token_ids[prompt_len..]);
    println!(
        "{text:?} + {generated:?} (4 new tokens: {:?})",
        &token_ids[prompt_len..]
    );
    println!(
        "expert_cache: {} hits, {} misses, {} resident bytes (budget {})",
        expert_cache.hits,
        expert_cache.misses,
        expert_cache.resident_bytes(),
        2 * 1024 * 1024,
    );

    assert!(
        expert_cache.resident_bytes() <= 2 * 1024 * 1024 * 2,
        "cache must stay near its budget even under real eviction pressure, got {} bytes",
        expert_cache.resident_bytes()
    );
    assert!(
        expert_cache.misses > 0,
        "expected at least some real reads through the cache"
    );
}
