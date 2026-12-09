//! The tokenizer porting surface, alongside [`crate::ModelArchitecture`]
//! and [`crate::ComputeBackend`].

/// Converts between text and token ids.
///
/// Implementations are built from one model's vocabulary, typically read
/// from its GGUF metadata; the trait itself is algorithm-agnostic.
pub trait Tokenizer {
    fn encode(&self, text: &str) -> Vec<u32>;
    fn decode(&self, ids: &[u32]) -> String;
    fn vocab_size(&self) -> usize;
}
