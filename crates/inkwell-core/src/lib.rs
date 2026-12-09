//! Model-agnostic `MoE` inference engine core.
//!
//! Two traits define the crate's porting surfaces:
//! - [`ModelArchitecture`] — one implementation per model.
//! - [`ComputeBackend`] — one implementation per compute device.
//!
//! [`Engine`] is generic over both and holds no model- or backend-specific
//! logic.

mod activation;
mod attention;
mod backend;
mod expert_gpu_cache;
mod kv_cache;
mod linear;
mod model;
mod norm;
mod sampling;
mod shortconv;
mod storage;
mod tokenizer;

pub use activation::{silu, swiglu};
pub use attention::{
    AttentionParams, RelativePositionBias, RopeStyle, apply_rope, apply_rope_at,
    causal_self_attention, causal_self_attention_with_cache, log_length_tau, per_head_rms_norm,
    self_attention,
};
pub use backend::{
    AlignSpec, AttnPending, BackendError, ComputeBackend, DeviceHandle, KvCacheHandle, MoePending,
    QkvRopeParams, RoutedExpert,
};
pub use expert_gpu_cache::{ExpertGpuCache, ForwardProbe, ResidencyView};
pub use inkwell_bytes::{GpuBytes, GpuBytesPool};
pub use kv_cache::{KvCache, LayerKvCache};
pub use linear::{
    backend_linear, backend_linear_batch, backend_linear_cached, backend_linear_quantized, linear,
};
pub use model::{ModelArchitecture, ModelError, RoutingDecision};
pub use norm::rms_norm;
pub use sampling::{argmax, argmax_rows};
pub use shortconv::{ShortConvState, shortconv_prefill, shortconv_step};
pub use storage::{WeightSource, verify_section_checksum};
pub use tokenizer::Tokenizer;

use std::marker::PhantomData;

/// Pairs a model architecture with a compute backend.
///
/// Both are type parameters rather than trait objects: the combination is
/// fixed at compile time, never selected at runtime.
pub struct Engine<M: ModelArchitecture, B: ComputeBackend> {
    model: M,
    backend: B,
    _marker: PhantomData<(M, B)>,
}

impl<M: ModelArchitecture, B: ComputeBackend> Engine<M, B> {
    pub fn new(model: M, backend: B) -> Self {
        Self {
            model,
            backend,
            _marker: PhantomData,
        }
    }

    #[must_use]
    pub fn model(&self) -> &M {
        &self.model
    }

    #[must_use]
    pub fn backend(&self) -> &B {
        &self.backend
    }
}

// Easter egg, printed only when the undocumented `INKWELL_WOLF` env var is set.
#[doc(hidden)]
pub fn wolf_easter_egg() {
    if std::env::var_os("INKWELL_WOLF").is_some() {
        println!(
            r#"   ..   )      (\_
    LD  ((    _/{{  "-;
    SD   )..-' {{{{ ;'`
    **  ( (  ;._ \\"#
        );
    }
}
