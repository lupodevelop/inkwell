//! `ModelArchitecture` for `CohereLabs` North-Mini-Code-1.0
//! (`general.architecture = "cohere2moe"`), a 30B-total / 3B-active `MoE`.
//!
//! Constants and tensor-name patterns are read from the GGUF header of the
//! `unsloth/North-Mini-Code-1.0-GGUF` `UD-IQ2_XXS` variant. Attention is GQA
//! (32 query heads, 4 KV heads).
//!
//! `config.sliding_window_pattern` has two effects in llama.cpp's
//! `src/models/cohere2moe.cpp`:
//! 1. **Which layers get `RoPE`.** Sliding-window layers and the leading
//!    dense layers get `RoPE`-rotated Q/K; global-attention layers beyond the
//!    dense prefix get none (`NoPE`). Implemented by `attention_forward`'s
//!    `apply_rope_this_layer`. Getting this wrong silently produces
//!    plausible but wrong output at any prompt length.
//! 2. **Attention masking distance.** Sliding-window layers attend at most
//!    `sliding_window` tokens back. `attention_forward` and
//!    `attention_forward_begin` compute this per layer (`window`, `Some(
//!    sliding_window)` on a sliding layer, `None`/unbounded on a global one)
//!    and pass it through to `inkwell_core::causal_self_attention_with_cache`
//!    and the matching `ComputeBackend` attention methods, which mask
//!    accordingly (`crates/inkwell-core/src/attention.rs`). Numerically
//!    identical to the old unwindowed behavior below the window length,
//!    and now correct beyond it too.

mod attention;
mod chat_template;
mod ffn;
mod forward;
mod routing;
mod weights;

use routing::route_normed_impl;

use std::cell::RefCell;
use std::io;

pub use chat_template::Cohere2ChatTemplate;
use inkwell_core::{ModelArchitecture, ModelError, RoutingDecision};
use inkwell_gguf::{GgufFile, TensorInfo};

const ARCH_PREFIX: &str = "cohere2moe";

/// Hyperparameters read once from the GGUF header in `from_gguf`.
#[derive(Debug)]
pub struct NorthMiniConfig {
    pub num_layers: usize,
    pub hidden_dim: usize,
    pub num_experts: usize,
    pub experts_used: usize,
    pub expert_ffn_dim: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Number of leading layers that are dense rather than `MoE`: they use plain
    /// `ffn_gate`/`ffn_up`/`ffn_down` tensors instead of the `_exps` variants,
    /// and `expert_tensors` returns an empty slice for them.
    pub leading_dense_block_count: usize,
    /// `true` = sliding-window attention (window = `sliding_window`),
    /// `false` = global attention, indexed by layer.
    pub sliding_window_pattern: Vec<bool>,
    pub sliding_window: usize,
    pub rope_freq_base: f32,
    pub rope_dim: usize,
    /// `cohere2moe.attention.layer_norm_rms_epsilon`.
    ///
    /// Its presence selects `RMSNorm` over mean-subtracting `LayerNorm`:
    /// llama.cpp's `cohere2moe` graph uses `LLM_NORM` only when this key is
    /// absent or zero. The sibling `attention.layer_norm_epsilon` key is the
    /// `LLM_NORM` fallback epsilon and is unused for this architecture.
    pub rms_eps: f32,
    /// `cohere2moe.logit_scale`: a Cohere-family factor applied to the final
    /// logits before the softmax. Read from the file rather than assumed to
    /// be 1.0.
    pub logit_scale: f32,
}

#[derive(Debug)]
struct RouterWeights {
    hidden_dim: usize,
    num_experts: usize,
    /// Row-major: `data[e * hidden_dim..(e + 1) * hidden_dim]` is expert `e`.
    data: Vec<f32>,
}

/// A dense or attention weight kept as its original on-disk quantized bytes
/// rather than dequantized to `f32`.
///
/// Uploaded through [`inkwell_core::ComputeBackend::upload_quantized`] and
/// cached by [`AttentionWeightCache`]; a backend with a fused kernel for the
/// tensor's `ggml_type` never dequantizes it on the CPU at all.
#[derive(Debug)]
struct QuantizedTensor {
    raw: Vec<u8>,
    ggml_type: inkwell_gguf::GgmlType,
    element_count: u64,
}

/// One layer's attention-block projection `DeviceHandle`s, uploaded once by
/// [`NorthMiniModel::load_attention_layer`] and never re-read as raw bytes.
///
/// This architecture has no QK-norm tensors, hence no `q_norm`/`k_norm`
/// fields. Only handles are stored, so the weight bytes are resident exactly
/// once, inside the backend's buffer map.
#[derive(Debug)]
#[allow(clippy::struct_field_names)]
struct AttentionWeights {
    q_proj: inkwell_core::DeviceHandle,
    k_proj: inkwell_core::DeviceHandle,
    v_proj: inkwell_core::DeviceHandle,
    o_proj: inkwell_core::DeviceHandle,
}

/// A leading dense layer's `SwiGLU` FFN weights (`ffn_gate`/`ffn_up`/
/// `ffn_down`, without the `_exps` suffix).
///
/// The dense FFN's inner width is read from `ffn_gate.weight`'s own shape and
/// differs from `config.expert_ffn_dim`; the two are never assumed equal.
#[derive(Debug)]
struct DenseFfnWeights {
    gate: inkwell_core::DeviceHandle,
    up: inkwell_core::DeviceHandle,
    down: inkwell_core::DeviceHandle,
    ffn_dim: usize,
}

/// Which projection an [`AttentionWeightCache`] slot holds: attention's
/// `Q`/`K`/`V`/`O`, plus the dense FFN's `Gate`/`Up`/`Down`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ProjKind {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
}

/// Caches every layer's attention and dense-FFN projection `DeviceHandle`s by
/// `(layer, kind)`.
///
/// There is no eviction: the number of slots is bounded by
/// `num_layers * 4 + 3`, unlike the expert path's combinatorial space. The
/// original quantized bytes are uploaded via `upload_quantized`, so a backend
/// with a fused kernel for the format never holds an `f32` expansion.
pub struct AttentionWeightCache {
    handles: std::collections::HashMap<(usize, ProjKind), inkwell_core::DeviceHandle>,
}

impl Default for AttentionWeightCache {
    fn default() -> Self {
        Self::new()
    }
}

impl AttentionWeightCache {
    #[must_use]
    pub fn new() -> Self {
        Self {
            handles: std::collections::HashMap::new(),
        }
    }

    /// Number of `(layer, kind)` slots currently holding a handle.
    #[must_use]
    pub fn len(&self) -> usize {
        self.handles.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.handles.is_empty()
    }

    /// Returns the `DeviceHandle` for `layer`'s `kind` projection, uploading
    /// `tensor`'s quantized bytes on first request and reusing it afterwards.
    fn get_or_upload<B: inkwell_core::ComputeBackend>(
        &mut self,
        backend: &mut B,
        layer: usize,
        kind: ProjKind,
        tensor: &QuantizedTensor,
    ) -> inkwell_core::DeviceHandle {
        if let Some(&handle) = self.handles.get(&(layer, kind)) {
            return handle;
        }
        let raw = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&tensor.raw));
        let handle = backend
            .upload_quantized(tensor.ggml_type, raw, tensor.element_count)
            .expect("attention/dense-FFN weight upload should succeed");
        self.handles.insert((layer, kind), handle);
        handle
    }

    /// Frees every handle this cache holds. Nothing calls this automatically;
    /// call it at the end of a generation session or before switching models.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if any handle's `ComputeBackend::free` call
    /// fails.
    pub fn free_all<B: inkwell_core::ComputeBackend>(&mut self, backend: &mut B) -> io::Result<()> {
        for &handle in self.handles.values() {
            backend
                .free(handle)
                .map_err(|e| io::Error::other(e.to_string()))?;
        }
        self.handles.clear();
        Ok(())
    }
}

#[derive(Debug)]
pub struct NorthMiniModel {
    config: NorthMiniConfig,
    dense: Vec<TensorInfo>,
    experts_by_layer: Vec<Vec<TensorInfo>>,
    /// `None` until `load_router_layer` is called for that layer.
    router_weights: Vec<Option<RouterWeights>>,
    /// `None` until `load_attention_layer` is called for that layer.
    ///
    /// Cohere2's parallel-block architecture has one norm per layer,
    /// `attn_norm`, fed into both attention and the FFN/router; the GGUF has
    /// no `ffn_norm` tensor at all. Read by both `attention_forward` and
    /// `route`.
    attn_norm_weights: Vec<Option<Vec<f32>>>,
    /// `None` until `load_attention_layer` is called for that layer.
    attention_weights: Vec<Option<AttentionWeights>>,
    /// `None` until `load_dense_ffn_layer` is called. Indexed by layer, but
    /// only the leading dense layers are ever populated.
    dense_ffn_weights: Vec<Option<DenseFfnWeights>>,
    /// `token_embd.weight` as `(ggml_type, raw bytes, element count)`, the
    /// argument shape of `upload_quantized`. `None` until `load_token_embd`.
    ///
    /// The embedding is tied: the same tensor serves both `embed_tokens` and
    /// `compute_logits`'s output projection. It is cached once, still
    /// quantized, so neither path re-reads or re-dequantizes it per token.
    token_embd_quant: Option<(
        inkwell_gguf::GgmlType,
        std::sync::Arc<inkwell_core::GpuBytes>,
        u64,
    )>,
    /// `output_norm.weight`, cached by `load_token_embd` so `compute_logits`
    /// does not re-read it per generated token.
    output_norm: Option<Vec<f32>>,
    /// Optional GPU-resident decode KV caches. Populated lazily after a CPU
    /// prefill; the GPU cache becomes the length authority for later
    /// `seq_len == 1` decode steps.
    gpu_kv_state: RefCell<Option<GpuKvDecodeState>>,
    /// Per-layer expert IDs routed for the previous token. Measurement only:
    /// scored against the next actual route, never consulted for routing.
    route_history: RefCell<Vec<Vec<u32>>>,
    /// Per-layer expert IDs predicted by [`routing::RoutePredictor::RouterLookahead`],
    /// computed while the previous layer was still running its `MoE`.
    /// Measurement only, same contract as `route_history`.
    pilot_prediction: RefCell<Vec<Vec<u32>>>,
    /// [`routing::RoutePredictor::RouterLookaheadEarly`]'s per-layer prediction, kept
    /// separately so both variants can be scored in one run.
    pilot_early_prediction: RefCell<Vec<Vec<u32>>>,
}

#[derive(Debug)]
struct GpuKvDecodeState {
    caches: Vec<inkwell_core::KvCacheHandle>,
    len: usize,
    capacity: usize,
}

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

impl ModelArchitecture for NorthMiniModel {
    fn from_gguf(file: &GgufFile) -> Result<Self, ModelError> {
        let num_layers = require_u64(file, "block_count")?;
        let hidden_dim = require_u64(file, "embedding_length")?;
        let num_experts = require_u64(file, "expert_count")?;
        let experts_used = require_u64(file, "expert_used_count")?;
        let expert_ffn_dim = require_u64(file, "expert_feed_forward_length")?;
        let num_heads = require_u64(file, "attention.head_count")?;
        let num_kv_heads = require_u64(file, "attention.head_count_kv")?;
        let head_dim = require_u64(file, "attention.key_length")?;
        let leading_dense_block_count = require_u64(file, "leading_dense_block_count")?;
        let sliding_window = require_u64(file, "attention.sliding_window")?;
        let rope_freq_base = require_f32(file, "rope.freq_base")?;
        let rope_dim = require_u64(file, "rope.dimension_count")?;
        let rms_eps = require_f32(file, "attention.layer_norm_rms_epsilon")?;
        let logit_scale = require_f32(file, "logit_scale")?;

        let pattern_key = metadata_key("attention.sliding_window_pattern");
        let sliding_window_pattern = file
            .metadata
            .get(&pattern_key)
            .and_then(|v| match v {
                inkwell_gguf::GgufValue::Array(items) => Some(
                    items
                        .iter()
                        .map(|item| matches!(item, inkwell_gguf::GgufValue::Bool(true)))
                        .collect(),
                ),
                _ => None,
            })
            .ok_or(ModelError::MissingMetadata(pattern_key))?;

        // Layer 0 is dense-only (leading_dense_block_count = 1, confirmed
        // in the real header): ffn_gate/ffn_up/ffn_down, no `_exps`
        // suffix, no `ffn_gate_inp` router. Layers
        // `leading_dense_block_count..num_layers` are MoE.
        let mut dense = Vec::new();
        let mut experts_by_layer = vec![Vec::new(); num_layers];
        for tensor in &file.tensors {
            if let Some(layer) = layer_index_of(&tensor.name) {
                if tensor.name.contains("_exps.") {
                    if let Some(bucket) = experts_by_layer.get_mut(layer) {
                        bucket.push(tensor.clone());
                    }
                    continue;
                }
            }
            dense.push(tensor.clone());
        }

        let router_weights = (0..num_layers).map(|_| None).collect();
        let attn_norm_weights = (0..num_layers).map(|_| None).collect();
        let attention_weights = (0..num_layers).map(|_| None).collect();
        let dense_ffn_weights = (0..num_layers).map(|_| None).collect();

        Ok(Self {
            config: NorthMiniConfig {
                num_layers,
                hidden_dim,
                num_experts,
                experts_used,
                expert_ffn_dim,
                num_heads,
                num_kv_heads,
                head_dim,
                leading_dense_block_count,
                sliding_window_pattern,
                sliding_window,
                rope_freq_base,
                rope_dim,
                rms_eps,
                logit_scale,
            },
            dense,
            experts_by_layer,
            router_weights,
            attn_norm_weights,
            attention_weights,
            dense_ffn_weights,
            token_embd_quant: None,
            output_norm: None,
            gpu_kv_state: RefCell::new(None),
            route_history: RefCell::new(vec![Vec::new(); num_layers]),
            pilot_prediction: RefCell::new(vec![Vec::new(); num_layers]),
            pilot_early_prediction: RefCell::new(vec![Vec::new(); num_layers]),
        })
    }

    fn num_layers(&self) -> usize {
        self.config.num_layers
    }

    fn dense_tensors(&self) -> &[TensorInfo] {
        &self.dense
    }

    fn expert_tensors(&self, layer: usize) -> &[TensorInfo] {
        self.experts_by_layer.get(layer).map_or(&[], Vec::as_slice)
    }

    fn num_experts_per_layer(&self) -> usize {
        self.config.num_experts
    }

    fn active_experts_per_token(&self) -> (usize, usize) {
        // cohere2moe has no shared-expert tensors or metadata key: it routes
        // top-`expert_used_count` and nothing else.
        (self.config.experts_used, 0)
    }

    fn route(&self, hidden_state: &[f32], layer: usize) -> RoutingDecision {
        let attn_norm = self.attn_norm_weights[layer].as_ref().unwrap_or_else(|| {
            panic!("attn_norm for layer {layer} not loaded — call load_attention_layer first")
        });
        let normed = inkwell_core::rms_norm(
            hidden_state,
            attn_norm,
            1,
            hidden_state.len(),
            self.config.rms_eps,
        );
        route_normed_impl(self, &normed, layer)
    }
}

impl NorthMiniModel {
    /// Width of one position's cached key/value in [`inkwell_core::KvCache`].
    ///
    /// GQA-reduced: `num_kv_heads * head_dim`, not `num_heads * head_dim`.
    #[must_use]
    pub fn kv_dim(&self) -> usize {
        self.config.num_kv_heads * self.config.head_dim
    }

    /// Width of one attention head, which is also the int8 quantization group
    /// size expected by [`inkwell_core::KvCache::with_capacity`].
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.config.head_dim
    }

    /// Model width (`cohere2moe.embedding_length`). Part of the fingerprint a
    /// saved session is checked against, so a session from another checkpoint
    /// is refused rather than replayed into a differently shaped cache.
    #[must_use]
    pub fn hidden_dim(&self) -> usize {
        self.config.hidden_dim
    }
}

/// Extracts the layer index from a `blk.N.*` tensor name, or `None` for
/// tensors with no layer (`token_embd.weight`, `output_norm.weight`, ...).
fn layer_index_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

#[cfg(test)]
mod tests;
