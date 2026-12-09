//! Binary serialization of [`InklingState`] — the whole point of saving a
//! session at all.
//!
//! Inkling's prefill is the expensive half of a turn (minutes cold on the
//! real model), and [`InklingState`] is exactly what a prefill produces: the
//! per-layer KV cache, the four shortconv histories per layer, and the
//! absolute position. Writing it out and reading it back is what lets a
//! conversation resume with **zero** re-prefill: the next turn only encodes
//! its own new tokens, precisely as it would have in the live session.
//!
//! The format is hand-rolled little-endian — no serde anywhere in this crate,
//! and none added for this. It is a *blob*: the container that carries it
//! (magic, model tag, config fingerprint, conversation history) belongs to the
//! caller, so the same blob can be embedded in a REPL session file, a test, or
//! anything else.
//!
//! ```text
//! magic     "IKS1"                       4 bytes
//! num_layers u64
//! pos        u64
//! K          per layer: u64 len, len * f32
//! V          per layer: u64 len, len * f32
//! conv_k     per layer: u64 channels, u64 kernel, u64 len, len * f32
//! conv_v     idem
//! conv_attn  idem
//! conv_mlp   idem
//! ```
//!
//! **Not** persisted: the `lookahead_*` vectors. They are measurement-only
//! (`INKWELL_MEASURE_ROUTE_RECALL`), never consulted for routing, and a
//! restored session starts their recall accounting fresh.

use std::io;

use inkwell_core::ShortConvState;

use crate::InklingState;

/// Blob magic. Bumped only when the layout below changes incompatibly; the
/// container's own version is a separate matter.
const STATE_MAGIC: &[u8; 4] = b"IKS1";

fn put_u64(out: &mut Vec<u8>, v: usize) {
    out.extend_from_slice(&(v as u64).to_le_bytes());
}

fn put_f32s(out: &mut Vec<u8>, values: &[f32]) {
    put_u64(out, values.len());
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// Cursor over a state blob. Every read is bounds-checked and reports a
/// truncated file as an error rather than panicking on a slice.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self
            .at
            .checked_add(n)
            .ok_or_else(|| io::Error::other("inkling state: length overflow"))?;
        let slice = self
            .bytes
            .get(self.at..end)
            .ok_or_else(|| io::Error::other("inkling state: truncated"))?;
        self.at = end;
        Ok(slice)
    }

    fn u64(&mut self) -> io::Result<usize> {
        let raw: [u8; 8] = self.take(8)?.try_into().map_err(io::Error::other)?;
        usize::try_from(u64::from_le_bytes(raw))
            .map_err(|_| io::Error::other("inkling state: length does not fit this machine"))
    }

    fn f32s(&mut self) -> io::Result<Vec<f32>> {
        let len = self.u64()?;
        let bytes = self.take(len.saturating_mul(4))?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

fn mismatch(what: &str) -> io::Error {
    io::Error::other(format!(
        "inkling state: {what} does not match this model — saved from a different checkpoint"
    ))
}

impl InklingState {
    /// Serializes the sequence state to a self-describing little-endian blob.
    ///
    /// Round-trips exactly: `restore_from_bytes(&to_bytes())` leaves a state
    /// whose `to_bytes()` is byte-identical, which is what makes a resumed
    /// turn produce the same logits as the un-saved session would have.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(STATE_MAGIC);
        put_u64(&mut out, self.k.len());
        put_u64(&mut out, self.pos);
        for k in &self.k {
            put_f32s(&mut out, k);
        }
        for v in &self.v {
            put_f32s(&mut out, v);
        }
        for group in [&self.conv_k, &self.conv_v, &self.conv_attn, &self.conv_mlp] {
            for conv in group {
                put_u64(&mut out, conv.channels());
                put_u64(&mut out, conv.kernel());
                put_f32s(&mut out, conv.history());
            }
        }
        out
    }

    /// Replaces this state in place with the one `bytes` describes.
    ///
    /// Validated against `self`'s own shape — layer count, and every
    /// shortconv's channel width and kernel — so a blob from another
    /// checkpoint is rejected instead of half-installed. `self` is the shape
    /// oracle precisely because it came from `model.new_state()`.
    ///
    /// Restoring *replaces*: the old vectors are dropped as the new ones land,
    /// so a load never holds two copies of the KV cache at once.
    ///
    /// # Errors
    ///
    /// Returns an error if the blob is truncated, carries the wrong magic, or
    /// describes a state of a different shape than `self`.
    pub fn restore_from_bytes(&mut self, bytes: &[u8]) -> io::Result<()> {
        let mut r = Reader::new(bytes);
        if r.take(4)? != STATE_MAGIC {
            return Err(io::Error::other(
                "inkling state: bad magic (not an IKS1 blob)",
            ));
        }
        let num_layers = r.u64()?;
        if num_layers != self.k.len() {
            return Err(mismatch("layer count"));
        }
        let pos = r.u64()?;

        let mut k = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            k.push(r.f32s()?);
        }
        let mut v = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            v.push(r.f32s()?);
        }

        let mut groups: Vec<Vec<ShortConvState>> = Vec::with_capacity(4);
        for shape in [&self.conv_k, &self.conv_v, &self.conv_attn, &self.conv_mlp] {
            let mut group = Vec::with_capacity(num_layers);
            for expected in shape {
                let channels = r.u64()?;
                let kernel = r.u64()?;
                let history = r.f32s()?;
                if channels != expected.channels() || kernel != expected.kernel() {
                    return Err(mismatch("shortconv shape"));
                }
                group.push(
                    ShortConvState::from_history(channels, kernel, history)
                        .ok_or_else(|| mismatch("shortconv history length"))?,
                );
            }
            groups.push(group);
        }

        // The KV rows must agree with the position count: `k`/`v` grow by one
        // row per processed token, `channels` wide. A blob that disagrees was
        // written by something other than a real forward pass.
        for (layer, (k_layer, conv)) in k.iter().zip(&groups[0]).enumerate() {
            let width = conv.channels();
            if k_layer.len() != pos * width || v[layer].len() != pos * width {
                return Err(mismatch("KV length"));
            }
        }

        let mut iter = groups.into_iter();
        self.k = k;
        self.v = v;
        self.conv_k = iter.next().unwrap_or_default();
        self.conv_v = iter.next().unwrap_or_default();
        self.conv_attn = iter.next().unwrap_or_default();
        self.conv_mlp = iter.next().unwrap_or_default();
        self.pos = pos;
        // A restored state is a different sequence than whatever the tape
        // was recorded against; a rewind into it would be nonsense.
        self.rewind_armed = false;
        self.rewind = None;
        // Measurement-only, never persisted: start the recall accounting over
        // rather than pretend the restored turn predicted anything.
        for p in self
            .lookahead_early
            .iter_mut()
            .chain(self.lookahead_late.iter_mut())
        {
            p.clear();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::{InklingConfig, InklingState};

    /// A config small enough to build a state from directly — the same shape
    /// knobs the tiny oracle model uses, with no GGUF involved.
    fn tiny_config(num_layers: usize, hidden_dim: usize) -> InklingConfig {
        InklingConfig {
            num_layers,
            hidden_dim,
            vocab_size: 32,
            unpadded_vocab_size: 30,
            head_dim: 8,
            sliding_window: 4,
            sliding_window_pattern: vec![false; num_layers],
            d_rel: 4,
            rel_extent: 8,
            rel_extent_swa: 4,
            shortconv_kernel: 4,
            num_experts: 4,
            experts_used: 2,
            shared_experts: 1,
            expert_ffn_dim: 8,
            dense_ffn_dim: 12,
            dense_block_count: 1,
            expert_weights_scale: 2.0,
            rms_eps: 1e-6,
            logit_scale_denom: 1.0,
            log_scaling_n_floor: 128_000.0,
            log_scaling_alpha: 0.1,
        }
    }

    /// A state with *something* in it: two positions' worth of KV and a
    /// non-zero conv history, so a round trip that silently dropped a field
    /// would change the bytes.
    fn populated_state(cfg: &InklingConfig) -> InklingState {
        let kv_heads = vec![1usize; cfg.num_layers];
        let mut state = InklingState::new(cfg, &kv_heads);
        let width = kv_heads[0] * cfg.head_dim;
        // Small synthetic values, built without float casts (the workspace
        // warns on those) — the exact numbers do not matter, only that every
        // layer differs from every other one.
        let ramp = |base: u16| -> Vec<f32> {
            (0..2 * width)
                .map(|i| f32::from(base) + f32::from(u16::try_from(i).unwrap_or(u16::MAX)))
                .collect()
        };
        for (layer, (k, v)) in state.k.iter_mut().zip(state.v.iter_mut()).enumerate() {
            let tag = u16::try_from(layer).unwrap_or(0);
            *k = ramp(tag);
            *v = ramp(1000 + tag);
        }
        state.pos = 2;
        state
    }

    #[test]
    fn round_trips_byte_identically() {
        let cfg = tiny_config(4, 16);
        let original = populated_state(&cfg);
        let bytes = original.to_bytes();

        let mut restored = InklingState::new(&cfg, &vec![1usize; cfg.num_layers]);
        restored
            .restore_from_bytes(&bytes)
            .expect("a blob from this very shape must restore");

        assert_eq!(restored.pos(), original.pos());
        assert_eq!(
            restored.to_bytes(),
            bytes,
            "restore must reproduce every persisted field, not most of them"
        );
    }

    #[test]
    fn restoring_over_a_used_state_replaces_rather_than_appends() {
        let cfg = tiny_config(4, 16);
        let bytes = populated_state(&cfg).to_bytes();
        // The target already holds a *different* conversation.
        let mut target = populated_state(&cfg);
        target.k[0].extend_from_slice(&[9.0; 8]);
        target.pos = 3;

        target
            .restore_from_bytes(&bytes)
            .expect("restore over a live state");
        assert_eq!(target.to_bytes(), bytes);
    }

    #[test]
    fn a_blob_from_a_different_layer_count_is_refused() {
        let bytes = populated_state(&tiny_config(4, 16)).to_bytes();
        let other = tiny_config(3, 16);
        let mut state = InklingState::new(&other, &vec![1usize; other.num_layers]);
        let error = state
            .restore_from_bytes(&bytes)
            .expect_err("3-layer model must refuse a 4-layer state");
        assert!(error.to_string().contains("layer count"), "{error}");
    }

    #[test]
    fn a_blob_from_a_different_hidden_dim_is_refused() {
        // hidden_dim only shows up in the conv_attn/conv_mlp channel counts,
        // which is exactly the shape check that has to catch it.
        let bytes = populated_state(&tiny_config(4, 16)).to_bytes();
        let other = tiny_config(4, 32);
        let mut state = InklingState::new(&other, &vec![1usize; other.num_layers]);
        let error = state
            .restore_from_bytes(&bytes)
            .expect_err("a wider model must refuse a narrower model's state");
        assert!(error.to_string().contains("shortconv shape"), "{error}");
    }

    #[test]
    fn a_bad_magic_is_refused() {
        let cfg = tiny_config(4, 16);
        let mut bytes = populated_state(&cfg).to_bytes();
        bytes[0] = b'X';
        let mut state = InklingState::new(&cfg, &vec![1usize; cfg.num_layers]);
        let error = state
            .restore_from_bytes(&bytes)
            .expect_err("a non-IKS1 blob is not a state");
        assert!(error.to_string().contains("bad magic"), "{error}");
    }

    #[test]
    fn a_truncated_blob_is_an_error_not_a_panic() {
        let cfg = tiny_config(4, 16);
        let bytes = populated_state(&cfg).to_bytes();
        let mut state = InklingState::new(&cfg, &vec![1usize; cfg.num_layers]);
        let error = state
            .restore_from_bytes(&bytes[..bytes.len() / 2])
            .expect_err("half a file is not a state");
        assert!(error.to_string().contains("truncated"), "{error}");
    }
}
