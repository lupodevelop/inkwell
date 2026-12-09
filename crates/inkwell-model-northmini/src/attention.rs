//! North-Mini GQA, per-layer rotary embeddings, sliding windows, and GPU KV state.

use super::{GpuKvDecodeState, NorthMiniModel};

use std::io;

impl NorthMiniModel {
    /// Current decode position, or `None` before a persistent GPU KV cache
    /// exists.
    ///
    /// Once decode starts, single-token steps advance only this counter and
    /// never call `KvCache::append`, so callers tracking context length must
    /// read this rather than `KvCache::len` whenever it is `Some`.
    #[must_use]
    pub fn gpu_kv_len(&self) -> Option<usize> {
        self.gpu_kv_state.borrow().as_ref().map(|s| s.len)
    }

    /// Lazily mirrors a CPU-prefilled [`inkwell_core::KvCache`] into
    /// persistent device buffers. A backend without this capability keeps
    /// using the CPU cache path; it is optional, not required.
    pub(super) fn ensure_gpu_kv_state<B: inkwell_core::ComputeBackend>(
        &self,
        backend: &mut B,
        cpu_cache: &inkwell_core::KvCache,
    ) -> io::Result<()> {
        let capacity = cpu_cache.capacity();
        if capacity == 0 || cpu_cache.len() > capacity {
            return Ok(());
        }
        if let Some(state) = self.gpu_kv_state.borrow().as_ref() {
            if state.capacity == capacity && state.len >= cpu_cache.len() {
                return Ok(());
            }
        }
        // A different capacity means a new generation/session. Do not leave
        // the previous persistent allocation alive while replacing it.
        if self.gpu_kv_state.borrow().is_some() {
            self.free_gpu_kv_cache(backend)?;
        }

        let kv_dim = self.kv_dim();
        let mut caches = Vec::with_capacity(self.config.num_layers);
        for layer in 0..self.config.num_layers {
            let handle = match backend.alloc_kv_cache_device(capacity, kv_dim, self.head_dim()) {
                Ok(handle) => handle,
                Err(inkwell_core::BackendError::Unavailable(_)) => {
                    for cache in caches {
                        let _ = backend.free_kv_cache_device(cache);
                    }
                    return Ok(());
                }
                Err(error) => {
                    for cache in caches {
                        let _ = backend.free_kv_cache_device(cache);
                    }
                    return Err(io::Error::other(error.to_string()));
                }
            };
            let layer_cache = cpu_cache.layer(layer);
            if !layer_cache.is_empty() {
                let keys = layer_cache.keys();
                let values = layer_cache.values();
                let k_handle = match backend.upload(&keys) {
                    Ok(handle) => handle,
                    Err(error) => {
                        let _ = backend.free_kv_cache_device(handle);
                        for cache in caches {
                            let _ = backend.free_kv_cache_device(cache);
                        }
                        return Err(io::Error::other(error.to_string()));
                    }
                };
                let v_handle = match backend.upload(&values) {
                    Ok(handle) => handle,
                    Err(error) => {
                        let _ = backend.free(k_handle);
                        let _ = backend.free_kv_cache_device(handle);
                        for cache in caches {
                            let _ = backend.free_kv_cache_device(cache);
                        }
                        return Err(io::Error::other(error.to_string()));
                    }
                };
                let append = backend.kv_cache_append_device(
                    handle,
                    k_handle,
                    v_handle,
                    layer_cache.len(),
                    kv_dim,
                    self.head_dim(),
                );
                let _ = backend.free(k_handle);
                let _ = backend.free(v_handle);
                if let Err(error) = append {
                    let _ = backend.free_kv_cache_device(handle);
                    for cache in caches {
                        let _ = backend.free_kv_cache_device(cache);
                    }
                    if matches!(&error, inkwell_core::BackendError::Unavailable(_)) {
                        return Ok(());
                    }
                    return Err(io::Error::other(error.to_string()));
                }
            }
            caches.push(handle);
        }
        *self.gpu_kv_state.borrow_mut() = Some(GpuKvDecodeState {
            caches,
            len: cpu_cache.len(),
            capacity,
        });
        Ok(())
    }

    /// Releases the persistent GPU KV caches. The cache length is stateful
    /// across decode calls, so call this before reusing the model on a new
    /// prompt.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the backend rejects releasing a persistent
    /// cache handle.
    pub fn free_gpu_kv_cache<B: inkwell_core::ComputeBackend>(
        &self,
        backend: &mut B,
    ) -> io::Result<()> {
        let Some(state) = self.gpu_kv_state.borrow_mut().take() else {
            return Ok(());
        };
        let mut first_error = None;
        for cache in state.caches {
            if let Err(error) = backend.free_kv_cache_device(cache) {
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
        }
        first_error.map_or(Ok(()), |error| Err(io::Error::other(error.to_string())))
    }

    /// Async-begin counterpart of [`Self::attention_forward`]'s fused
    /// GPU-decode branch: commits the fused attention command buffer without
    /// waiting and returns the backend's pending token.
    ///
    /// Returns `None` whenever the fused path would not apply, in which case
    /// the caller must run [`Self::attention_forward`] instead.
    pub(super) fn attention_forward_begin<B: inkwell_core::ComputeBackend>(
        &self,
        normed: &[f32],
        layer: usize,
        backend: &mut B,
    ) -> Option<inkwell_core::AttnPending> {
        let w = self.attention_weights[layer].as_ref()?;
        let (gpu_cache, start_pos) = self
            .gpu_kv_state
            .borrow()
            .as_ref()
            .map(|state| (state.caches[layer], state.len))?;
        let head_dim = self.config.head_dim;
        // Same RoPE-per-layer rule as `attention_forward`.
        let apply_rope_this_layer = self.config.sliding_window_pattern[layer]
            || layer < self.config.leading_dense_block_count;
        let rope_params = apply_rope_this_layer.then_some(inkwell_core::QkvRopeParams {
            start_pos,
            num_heads: self.config.num_heads,
            num_kv_heads: self.config.num_kv_heads,
            head_dim,
            freq_base: self.config.rope_freq_base,
            style: inkwell_core::RopeStyle::Norm,
        });
        // Same masking-distance rule as `attention_forward`.
        let window =
            self.config.sliding_window_pattern[layer].then_some(self.config.sliding_window);
        backend
            .attention_block_device_cached_begin(
                w.q_proj,
                w.k_proj,
                w.v_proj,
                w.o_proj,
                normed,
                self.config.hidden_dim,
                rope_params,
                gpu_cache,
                self.config.num_kv_heads * head_dim,
                head_dim,
                self.config.num_heads,
                self.config.num_kv_heads,
                window,
            )
            .expect("fused attention begin should succeed")
    }

    /// Runs layer `layer`'s attention block on the already-normed hidden state
    /// `normed` (`[seq_len, hidden_dim]`) and returns the raw attention output
    /// (`[seq_len, hidden_dim]`), without the residual added.
    ///
    /// Cohere2's parallel-block architecture feeds the same normed input to
    /// attention and to the FFN and sums both into the residual once, so the
    /// norm and residual-add belong to the layer-level caller, not here.
    ///
    /// Attention is GQA: `attn_k`/`attn_v` project to `num_kv_heads * head_dim`,
    /// narrower than `attn_q`'s `num_heads * head_dim`. There is no QK-norm.
    ///
    /// # Panics
    ///
    /// Panics if `load_attention_layer` has not been called for `layer`, or if
    /// `normed.len() != seq_len * hidden_dim`.
    // Q/K/V, RoPE, KV append and the causal kernel share one set of
    // buffers and one fast path per backend capability; the length is the
    // branch table, not a missing abstraction.
    #[allow(clippy::too_many_lines)]
    pub fn attention_forward<B: inkwell_core::ComputeBackend>(
        &self,
        normed: &[f32],
        seq_len: usize,
        layer: usize,
        backend: &mut B,
        cache: Option<&mut inkwell_core::LayerKvCache>,
    ) -> Vec<f32> {
        let w = self.attention_weights[layer].as_ref().unwrap_or_else(|| {
            panic!(
                "attention weights for layer {layer} not loaded — call load_attention_layer first"
            )
        });
        assert_eq!(
            normed.len(),
            seq_len * self.config.hidden_dim,
            "normed must be seq_len * hidden_dim"
        );

        let head_dim = self.config.head_dim;
        // The GPU decode state owns the position once seeded from the CPU
        // prefill cache. Copy the handles and length out of the `RefCell` so
        // the borrow ends before calling into the mutable backend.
        let gpu_decode = if seq_len == 1 {
            self.gpu_kv_state
                .borrow()
                .as_ref()
                .map(|state| (state.caches[layer], state.len))
        } else {
            None
        };
        let start_pos =
            gpu_decode.map_or_else(|| cache.as_ref().map_or(0, |c| c.len()), |(_, len)| len);

        // llama.cpp's `src/models/cohere2moe.cpp` applies RoPE only on
        // sliding-window layers and the leading dense layers
        // (`is_swa || force_rope`); global-attention layers beyond the dense
        // prefix get no positional rotation at all. Applying it everywhere
        // silently corrupts positional information instead of failing.
        let apply_rope_this_layer = self.config.sliding_window_pattern[layer]
            || layer < self.config.leading_dense_block_count;
        // `RopeStyle::Norm`, not `Neox`: cohere2moe maps to
        // `LLAMA_ROPE_TYPE_NORM`, the adjacent-pair layout of the original
        // RoPE paper.
        //
        // Calling `qkv_with_rope` directly rather than building a `Graph` lets
        // a backend fuse the Q/K/V matmuls and the rotation into one command
        // buffer; other backends fall back to the equivalent trait default.
        let rope_params = apply_rope_this_layer.then_some(inkwell_core::QkvRopeParams {
            start_pos,
            num_heads: self.config.num_heads,
            num_kv_heads: self.config.num_kv_heads,
            head_dim,
            freq_base: self.config.rope_freq_base,
            style: inkwell_core::RopeStyle::Norm,
        });
        // llama.cpp's `attention_forward` also restricts sliding-window
        // layers to attending at most `sliding_window` positions back
        // (masking distance, independent of the RoPE rule above); a global
        // layer has no such restriction.
        let window =
            self.config.sliding_window_pattern[layer].then_some(self.config.sliding_window);
        // Fully fused decode attention block: QKV, RoPE, KV append, causal
        // attention and the O projection in one command buffer, avoiding a
        // separate GPU stall per stage. Returns `Ok(None)` when the backend
        // cannot do this, falling through to the sequential path below.
        if let Some((gpu_cache, _)) = gpu_decode {
            if let Some(output) = backend
                .attention_block_device_cached(
                    w.q_proj,
                    w.k_proj,
                    w.v_proj,
                    w.o_proj,
                    normed,
                    self.config.hidden_dim,
                    rope_params,
                    gpu_cache,
                    self.config.num_kv_heads * head_dim,
                    head_dim,
                    self.config.num_heads,
                    self.config.num_kv_heads,
                    window,
                )
                .expect("fused attention block should succeed")
            {
                return output;
            }
        }

        let (context, device_context) = if let Some((gpu_cache, _)) = gpu_decode {
            let qkv_start = std::time::Instant::now();
            let (q, k, v) = backend
                .qkv_with_rope_device_cached(
                    w.q_proj,
                    w.k_proj,
                    w.v_proj,
                    normed,
                    seq_len,
                    self.config.hidden_dim,
                    rope_params,
                    gpu_cache,
                    self.config.num_kv_heads * head_dim,
                    head_dim,
                )
                .expect("device qkv_with_rope should succeed");
            inkwell_telemetry::record_attn_qkv(
                u64::try_from(qkv_start.elapsed().as_micros()).unwrap_or(u64::MAX),
            );
            let kernel_start = std::time::Instant::now();
            let context_handle = backend
                .causal_self_attention_int8kv_device_cached(
                    q,
                    gpu_cache,
                    seq_len,
                    start_pos + seq_len,
                    start_pos,
                    self.config.num_heads,
                    self.config.num_kv_heads,
                    head_dim,
                    window,
                )
                .expect("device cached attention should succeed");
            inkwell_telemetry::record_attn_kernel(
                u64::try_from(kernel_start.elapsed().as_micros()).unwrap_or(u64::MAX),
            );
            for handle in [q, k, v] {
                backend
                    .free(handle)
                    .expect("device attention buffer free should succeed");
            }
            (Vec::new(), Some(context_handle))
        } else if let Some(cache) = cache {
            let (q, k, v) = backend
                .qkv_with_rope(
                    w.q_proj,
                    w.k_proj,
                    w.v_proj,
                    normed,
                    seq_len,
                    self.config.hidden_dim,
                    rope_params,
                )
                .expect("qkv_with_rope should succeed");
            let kv_dim = self.config.num_kv_heads * head_dim;
            cache.append(&k, &v, seq_len, kv_dim, head_dim);
            let kv_len = cache.len();
            // `ComputeBackend::causal_self_attention_int8kv` reads the
            // cache's raw int8 bytes and scales directly, avoiding a full CPU
            // dequant pass over the whole growing cache on every token.
            (
                backend
                    .causal_self_attention_int8kv(
                        &q,
                        cache.k_raw(),
                        cache.k_scales(),
                        cache.v_raw(),
                        cache.v_scales(),
                        seq_len,
                        kv_len,
                        start_pos,
                        self.config.num_heads,
                        self.config.num_kv_heads,
                        head_dim,
                        window,
                    )
                    .expect("fused causal attention should succeed"),
                None,
            )
        } else {
            let (q, k, v) = backend
                .qkv_with_rope(
                    w.q_proj,
                    w.k_proj,
                    w.v_proj,
                    normed,
                    seq_len,
                    self.config.hidden_dim,
                    rope_params,
                )
                .expect("qkv_with_rope should succeed");
            (
                inkwell_core::causal_self_attention_with_cache(
                    &q,
                    &k,
                    &v,
                    seq_len,
                    seq_len,
                    0,
                    self.config.num_heads,
                    self.config.num_kv_heads,
                    head_dim,
                    window,
                ),
                None,
            )
        };

        // `context`'s width is `num_heads * head_dim`, not `hidden_dim`: under
        // GQA the two differ, and `attn_output.weight` maps the context width
        // to `hidden_dim`.
        if let Some(context_handle) = device_context {
            let oproj_start = std::time::Instant::now();
            let output = match backend.matmul_device(
                w.o_proj,
                context_handle,
                seq_len,
                self.config.num_heads * head_dim,
            ) {
                Ok(output_handle) => {
                    let output = backend
                        .read_activation(output_handle)
                        .expect("device O-projection readback should succeed");
                    backend
                        .free(output_handle)
                        .expect("device O-projection buffer free should succeed");
                    inkwell_telemetry::record_attn_oproj(
                        u64::try_from(oproj_start.elapsed().as_micros()).unwrap_or(u64::MAX),
                    );
                    output
                }
                Err(inkwell_core::BackendError::Unavailable(_)) => {
                    let context = backend
                        .read_activation(context_handle)
                        .expect("device attention fallback readback should succeed");
                    backend
                        .matmul(
                            w.o_proj,
                            &context,
                            seq_len,
                            self.config.num_heads * head_dim,
                        )
                        .expect("cached o_proj fallback matmul should succeed")
                }
                Err(error) => panic!("device O-projection should succeed: {error}"),
            };
            backend
                .free(context_handle)
                .expect("device attention context free should succeed");
            output
        } else {
            backend
                .matmul(
                    w.o_proj,
                    &context,
                    seq_len,
                    self.config.num_heads * head_dim,
                )
                .expect("cached o_proj matmul should succeed")
        }
    }
}
