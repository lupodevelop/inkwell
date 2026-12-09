//! The model porting surface. Adding a model means implementing
//! [`ModelArchitecture`] against its GGUF metadata; `inkwell-core` and the
//! backend crates are unchanged.

use inkwell_gguf::{GgufFile, TensorInfo};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("missing required gguf tensor: {0}")]
    MissingTensor(String),
    #[error("missing required gguf metadata key: {0}")]
    MissingMetadata(String),
}

/// Which experts a token activates at one layer: the router's picks plus
/// that layer's always-on ("shared") experts.
///
/// `routed_weights[i]` is the combine weight for `routed_experts[i]` — same
/// order, same length — typically a softmax over the full expert set
/// renormalized across the selected top-k so the weights sum to 1.
///
/// `shared_weights` is the analogous per-shared-expert weight. It is empty
/// for architectures whose shared experts are unit-weighted or absent
/// (North-Mini has none at all); Inkling's shared experts draw their weight
/// from the *same* router matrix as the routed ones and are normalized
/// jointly with them, so they are genuinely weighted and this field is not
/// optional there.
#[derive(Debug, Clone, Default)]
pub struct RoutingDecision {
    pub routed_experts: Vec<u32>,
    pub routed_weights: Vec<f32>,
    pub shared_experts: Vec<u32>,
    pub shared_weights: Vec<f32>,
}

/// A model architecture, as far as the engine needs to know it: which
/// tensors are always resident, which are per-expert, how many experts
/// exist, and how tokens route among them.
///
/// Implementations are built once from a parsed `GgufFile` and thereafter
/// only queried.
pub trait ModelArchitecture: Sized {
    /// # Errors
    ///
    /// Returns `ModelError::MissingMetadata`/`MissingTensor` if `file`
    /// lacks a key or tensor this architecture requires.
    fn from_gguf(file: &GgufFile) -> Result<Self, ModelError>;

    fn num_layers(&self) -> usize;

    /// Tensors resident for the whole run: attention, embeddings, norms, and
    /// any always-on ("shared") experts.
    fn dense_tensors(&self) -> &[TensorInfo];

    /// Tensors for the routed (non-shared) experts at `layer`.
    fn expert_tensors(&self, layer: usize) -> &[TensorInfo];

    fn num_experts_per_layer(&self) -> usize;

    /// `(routed, shared)` — how many experts of each kind activate per token
    /// at each layer.
    fn active_experts_per_token(&self) -> (usize, usize);

    /// Decides which experts a token activates at `layer`, given the
    /// hidden state entering that layer.
    fn route(&self, hidden_state: &[f32], layer: usize) -> RoutingDecision;
}
