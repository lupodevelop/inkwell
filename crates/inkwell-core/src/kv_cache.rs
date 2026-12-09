//! Per-layer KV cache holding every position's post-`RoPE` keys and raw
//! values, so a decode step computes attention only for the new tokens.
//!
//! Entries are stored quantized to int8 with **one absmax scale per
//! `head_dim`-wide group**, not one per row: a whole-row scale is set by
//! whichever head has the largest magnitude, crushing every other head in
//! that row into a handful of int8 buckets, and the error compounds across
//! layers. The per-head boundary is the one attention already respects,
//! since heads do not interact until the weighted sum over `v`.
//!
//! [`LayerKvCache::keys`] and [`LayerKvCache::values`] dequantize back to
//! `f32` on every call, `O(kv_len * dim)` — the same order as the attention
//! step they feed. [`LayerKvCache::k_raw`] and friends expose the quantized
//! form for backends that dequantize inside their own kernel.

/// Appends `row` to `q_out` one absmax-scaled int8 group at a time —
/// `scale = max(|x|) / 127`, `q[i] = round(x[i] / scale)` clamped to `i8` —
/// pushing each group's scale onto `scales_out` in order.
///
/// An all-zero group stores zeros and a zero scale rather than dividing by
/// zero.
fn quantize_row(row: &[f32], group_size: usize, q_out: &mut Vec<i8>, scales_out: &mut Vec<f32>) {
    for group in row.chunks_exact(group_size) {
        let absmax = group.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        if absmax == 0.0 {
            q_out.extend(std::iter::repeat_n(0i8, group.len()));
            scales_out.push(0.0);
            continue;
        }
        let scale = absmax / 127.0;
        let inv_scale = 1.0 / scale;
        q_out.extend(group.iter().map(|&x| {
            #[allow(clippy::cast_possible_truncation)]
            let q = (x * inv_scale).round().clamp(-127.0, 127.0) as i8;
            q
        }));
        scales_out.push(scale);
    }
}

fn dequantize_rows(q: &[i8], scales: &[f32], group_size: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(q.len());
    for (group, &scale) in q.chunks_exact(group_size).zip(scales) {
        out.extend(group.iter().map(|&v| f32::from(v) * scale));
    }
    out
}

/// One layer's accumulated keys and values, int8-quantized with one scale
/// per head, growing one [`Self::append`] at a time.
#[derive(Default)]
pub struct LayerKvCache {
    k: Vec<i8>,
    k_scales: Vec<f32>,
    v: Vec<i8>,
    v_scales: Vec<f32>,
    len: usize,
    group_size: usize,
    capacity: usize,
}

impl LayerKvCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Same as [`Self::new`], but pre-reserves room for `max_len` positions
    /// of `dim`-wide keys/values quantized in groups of `head_dim` elements,
    /// so repeated [`Self::append`] calls do not reallocate.
    ///
    /// # Panics
    ///
    /// Panics if `dim == 0`, `head_dim == 0`, or `dim % head_dim != 0`.
    #[must_use]
    pub fn with_capacity(max_len: usize, dim: usize, head_dim: usize) -> Self {
        assert!(
            head_dim > 0 && dim % head_dim == 0,
            "dim ({dim}) must be a nonzero multiple of head_dim ({head_dim})"
        );
        let groups_per_row = dim / head_dim;
        Self {
            k: Vec::with_capacity(max_len * dim),
            k_scales: Vec::with_capacity(max_len * groups_per_row),
            v: Vec::with_capacity(max_len * dim),
            v_scales: Vec::with_capacity(max_len * groups_per_row),
            len: 0,
            group_size: head_dim,
            capacity: max_len,
        }
    }

    /// Positions accumulated so far.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Maximum number of positions reserved by [`Self::with_capacity`].
    /// Returns zero for a cache created with [`Self::new`].
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Dequantizes the whole cache back to `f32`, `[len, dim]` row-major.
    /// A full pass, not a view: the stored form is int8.
    #[must_use]
    pub fn keys(&self) -> Vec<f32> {
        dequantize_rows(&self.k, &self.k_scales, self.group_size)
    }

    /// Same as [`Self::keys`], for values.
    #[must_use]
    pub fn values(&self) -> Vec<f32> {
        dequantize_rows(&self.v, &self.v_scales, self.group_size)
    }

    /// Still-quantized keys: `[len, dim]` row-major int8, one
    /// [`Self::k_scales`] entry per `head_dim` elements.
    ///
    /// For backends that dequantize inside their attention kernel and so
    /// skip [`Self::keys`]'s CPU pass.
    #[must_use]
    pub fn k_raw(&self) -> &[i8] {
        &self.k
    }

    /// One `f32` scale per `head_dim`-element group of [`Self::k_raw`], so
    /// one per `(position, kv_head)` pair.
    #[must_use]
    pub fn k_scales(&self) -> &[f32] {
        &self.k_scales
    }

    /// Same as [`Self::k_raw`], for values.
    #[must_use]
    pub fn v_raw(&self) -> &[i8] {
        &self.v
    }

    /// Same as [`Self::k_scales`], for values.
    #[must_use]
    pub fn v_scales(&self) -> &[f32] {
        &self.v_scales
    }

    /// Appends `new_len` positions' keys and values, each `[new_len, dim]`,
    /// quantizing every row to int8 in groups of `head_dim` elements.
    ///
    /// # Panics
    ///
    /// Panics if `k_new.len() != new_len * dim`, `v_new.len() != new_len *
    /// dim`, `head_dim == 0`, or `dim % head_dim != 0`.
    pub fn append(
        &mut self,
        k_new: &[f32],
        v_new: &[f32],
        new_len: usize,
        dim: usize,
        head_dim: usize,
    ) {
        assert_eq!(k_new.len(), new_len * dim, "k_new must be new_len * dim");
        assert_eq!(v_new.len(), new_len * dim, "v_new must be new_len * dim");
        assert!(
            head_dim > 0 && dim % head_dim == 0,
            "dim ({dim}) must be a nonzero multiple of head_dim ({head_dim})"
        );
        self.group_size = head_dim;
        for row in k_new.chunks_exact(dim) {
            quantize_row(row, head_dim, &mut self.k, &mut self.k_scales);
        }
        for row in v_new.chunks_exact(dim) {
            quantize_row(row, head_dim, &mut self.v, &mut self.v_scales);
        }
        self.len += new_len;
    }
}

/// One [`LayerKvCache`] per transformer layer: the whole-model KV cache
/// threaded through a decode loop.
pub struct KvCache {
    layers: Vec<LayerKvCache>,
}

impl KvCache {
    #[must_use]
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: (0..num_layers).map(|_| LayerKvCache::new()).collect(),
        }
    }

    /// Same as [`Self::new`], but every layer pre-reserves capacity as in
    /// [`LayerKvCache::with_capacity`]. Prefer it whenever the total token
    /// budget — prompt length plus new tokens — is known up front.
    #[must_use]
    pub fn with_capacity(num_layers: usize, max_len: usize, dim: usize, head_dim: usize) -> Self {
        Self {
            layers: (0..num_layers)
                .map(|_| LayerKvCache::with_capacity(max_len, dim, head_dim))
                .collect(),
        }
    }

    /// # Panics
    ///
    /// Panics if `layer >= num_layers`.
    pub fn layer_mut(&mut self, layer: usize) -> &mut LayerKvCache {
        &mut self.layers[layer]
    }

    /// Shared access to one layer.
    ///
    /// # Panics
    ///
    /// Panics if `layer >= num_layers`.
    #[must_use]
    pub fn layer(&self, layer: usize) -> &LayerKvCache {
        &self.layers[layer]
    }

    /// Maximum number of positions reserved for each layer.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.layers.first().map_or(0, LayerKvCache::capacity)
    }

    /// Positions accumulated so far, the same across every layer.
    #[must_use]
    pub fn len(&self) -> usize {
        self.layers.first().map_or(0, LayerKvCache::len)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starts_empty() {
        let cache = KvCache::new(4);
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
    }

    /// int8 quantization is lossy, so the round trip must stay close rather
    /// than exact. The `0.05` tolerance is loose enough for real K/V
    /// magnitudes and tight enough to catch a broken scale/round/clamp.
    #[test]
    fn append_grows_length_and_roundtrips_within_int8_tolerance() {
        let mut cache = LayerKvCache::new();
        cache.append(&[1.0, 2.0], &[3.0, 4.0], 1, 2, 2);
        assert_eq!(cache.len(), 1);
        for (got, want) in cache.keys().iter().zip(&[1.0, 2.0]) {
            assert!((got - want).abs() < 0.05, "got {got}, want {want}");
        }
        for (got, want) in cache.values().iter().zip(&[3.0, 4.0]) {
            assert!((got - want).abs() < 0.05, "got {got}, want {want}");
        }

        cache.append(&[5.0, 6.0], &[7.0, 8.0], 1, 2, 2);
        assert_eq!(cache.len(), 2);
        for (got, want) in cache.keys().iter().zip(&[1.0, 2.0, 5.0, 6.0]) {
            assert!((got - want).abs() < 0.05, "got {got}, want {want}");
        }
        for (got, want) in cache.values().iter().zip(&[3.0, 4.0, 7.0, 8.0]) {
            assert!((got - want).abs() < 0.05, "got {got}, want {want}");
        }
    }

    /// Two heads in one row with magnitudes ~1.0 and ~1000.0: the failure
    /// mode of a per-row scale. Per-head grouping must keep both accurate.
    #[test]
    fn append_quantizes_each_head_independently() {
        let mut cache = LayerKvCache::new();
        let head_dim = 2;
        let row = [1.0, 0.5, 1000.0, -800.0]; // head 0, head 1
        cache.append(&row, &row, 1, 4, head_dim);
        let got = cache.keys();
        assert!(
            (got[0] - 1.0).abs() < 0.05 && (got[1] - 0.5).abs() < 0.05,
            "head 0 (small magnitude) must stay accurate despite head 1's much larger \
             range: got {got:?}"
        );
        assert!(
            (got[2] - 1000.0).abs() < 10.0 && (got[3] - (-800.0)).abs() < 10.0,
            "head 1 (large magnitude) must dequantize back close to original: got {got:?}"
        );
    }

    /// An all-zero group must dequantize back to exact zeros, not `NaN`.
    #[test]
    fn append_handles_all_zero_row() {
        let mut cache = LayerKvCache::new();
        cache.append(&[0.0, 0.0], &[0.0, 0.0], 1, 2, 2);
        assert_eq!(cache.keys(), vec![0.0, 0.0]);
        assert_eq!(cache.values(), vec![0.0, 0.0]);
    }

    #[test]
    fn different_layers_are_independent() {
        let mut cache = KvCache::new(2);
        cache.layer_mut(0).append(&[1.0], &[2.0], 1, 1, 1);
        assert_eq!(cache.layer_mut(0).len(), 1);
        assert_eq!(cache.layer_mut(1).len(), 0);
    }

    #[test]
    #[should_panic(expected = "k_new must be new_len * dim")]
    fn append_rejects_mismatched_k_length() {
        let mut cache = LayerKvCache::new();
        cache.append(&[1.0], &[1.0, 2.0], 1, 2, 1);
    }

    #[test]
    #[should_panic(expected = "must be a nonzero multiple of head_dim")]
    fn append_rejects_dim_not_multiple_of_head_dim() {
        let mut cache = LayerKvCache::new();
        cache.append(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0], 1, 3, 2);
    }
}
