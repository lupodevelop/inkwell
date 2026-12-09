//! North-Mini parallel attention/FFN residual blocks, embeddings, and logits.

use super::{GgufFile, NorthMiniModel};

use super::routing::{RoutePredictor, route_normed_impl};

use std::fs::File;
use std::io;
use std::path::Path;

impl NorthMiniModel {
    /// Runs one full layer: norm once, then attention and the FFN from that
    /// same normed input, summed into a single combined residual
    /// `x + attn_out + ffn_out` rather than two separate residual adds.
    ///
    /// Leading dense layers use `dense_ffn_forward`; `MoE` layers route and run
    /// `moe_ffn_forward` once per position, since routing is per-token.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if a `MoE` layer's expert reads fail.
    ///
    /// # Panics
    ///
    /// Panics if `load_attention_layer` (and, for `MoE` layers,
    /// `load_router_layer`) hasn't been called for `layer`, or if
    /// `x.len() != seq_len * hidden_dim`.
    #[allow(clippy::too_many_arguments)] // same shape as OlmoeModel::forward_all_layers
    #[allow(clippy::too_many_lines)]
    pub fn forward_layer<B: inkwell_core::ComputeBackend>(
        &self,
        x: &[f32],
        seq_len: usize,
        layer: usize,
        path: &Path,
        file: &GgufFile,
        backend: &mut B,
        cache: Option<&mut inkwell_core::LayerKvCache>,
        expert_cache: &mut inkwell_gguf::ByteQuotaCache,
        gpu_expert_cache: &mut inkwell_core::ExpertGpuCache,
    ) -> io::Result<Vec<f32>> {
        let hidden_dim = self.config.hidden_dim;
        assert_eq!(
            x.len(),
            seq_len * hidden_dim,
            "x must be seq_len * hidden_dim"
        );

        let attn_norm = self.attn_norm_weights[layer].as_ref().unwrap_or_else(|| {
            panic!("attn_norm for layer {layer} not loaded — call load_attention_layer first")
        });
        let normed = inkwell_core::rms_norm(x, attn_norm, seq_len, hidden_dim, self.config.rms_eps);

        // Cohere2's block is parallel: the router and MoE consume the same
        // pre-attention `normed`, and the attention output is not needed
        // until the residual sum. On the GPU-decode path the fused attention
        // command buffer is therefore committed without waiting, the whole
        // MoE phase runs while the GPU executes it, and the wait happens at
        // `_finish`. Dense layers, prefill, and backends without the fused
        // path fall back to the sequential order.
        //
        // The early router lookahead predicts layer L+1's route from this
        // layer's input, before anything is dispatched, so a speculative read
        // has the whole layer to land in rather than only the MoE window.
        if seq_len == 1
            && (expert_cache.prefetcher().is_some()
                || std::env::var_os("INKWELL_MEASURE_ROUTE_RECALL").is_some())
        {
            self.predict_next_layer_route(x, None, layer, RoutePredictor::RouterLookaheadEarly);
            if expert_cache.prefetcher().is_some() {
                let total_file_len = std::fs::metadata(path).map_or(0, |m| m.len());
                self.prefetch_predicted_experts(
                    layer,
                    file,
                    total_file_len,
                    expert_cache,
                    gpu_expert_cache,
                    true,
                );
            }
        }

        let attn_start = std::time::Instant::now();
        // `INKWELL_SYNC_ATTENTION` forces the sequential order. Diagnostic
        // only: it measures how much of the fused MoE call's cost comes from
        // contention with the concurrently running attention command buffer.
        let attn_pending = if seq_len == 1
            && layer >= self.config.leading_dense_block_count
            && std::env::var_os("INKWELL_SYNC_ATTENTION").is_none()
        {
            self.attention_forward_begin(&normed, layer, backend)
        } else {
            None
        };
        let mut attn_micros = u64::try_from(attn_start.elapsed().as_micros()).unwrap_or(u64::MAX);
        let attn_out = if attn_pending.is_none() {
            let out = self.attention_forward(&normed, seq_len, layer, backend, cache);
            attn_micros = u64::try_from(attn_start.elapsed().as_micros()).unwrap_or(u64::MAX);
            Some(out)
        } else {
            None
        };

        let ffn_start = std::time::Instant::now();
        let ffn_out = if layer < self.config.leading_dense_block_count {
            self.dense_ffn_forward(&normed, seq_len, layer, backend)
        } else {
            let mut out = vec![0.0f32; seq_len * hidden_dim];
            for pos in 0..seq_len {
                let row = &normed[pos * hidden_dim..(pos + 1) * hidden_dim];
                let route_start = std::time::Instant::now();
                let decision = route_normed_impl(self, row, layer);
                inkwell_telemetry::record_route(
                    u64::try_from(route_start.elapsed().as_micros()).unwrap_or(u64::MAX),
                );
                self.record_layer_hotset_recall(layer, gpu_expert_cache, &decision.routed_experts);
                let row_out = self.moe_ffn_forward(
                    row,
                    layer,
                    &decision,
                    path,
                    file,
                    backend,
                    expert_cache,
                    gpu_expert_cache,
                )?;
                out[pos * hidden_dim..(pos + 1) * hidden_dim].copy_from_slice(&row_out);
            }
            out
        };
        inkwell_telemetry::record_expert_ffn_forward(
            u64::try_from(ffn_start.elapsed().as_micros()).unwrap_or(u64::MAX),
        );

        let attn_out = match (attn_out, attn_pending) {
            (Some(out), _) => out,
            (None, Some(pending)) => {
                let finish_start = std::time::Instant::now();
                let out = backend
                    .attention_block_device_cached_finish(pending)
                    .map_err(|e| io::Error::other(e.to_string()))?;
                attn_micros = attn_micros.saturating_add(
                    u64::try_from(finish_start.elapsed().as_micros()).unwrap_or(u64::MAX),
                );
                out
            }
            (None, None) => unreachable!("attention either ran sync or was submitted"),
        };
        inkwell_telemetry::record_attn_forward(attn_micros);

        // The late lookahead is computed after this layer's MoE simply
        // because that is where both `x` and `attn_out` are in hand; its
        // recall does not depend on when it runs. It is computed when either
        // the measurement or the prefetcher asks for it.
        if seq_len == 1
            && (expert_cache.prefetcher().is_some()
                || std::env::var_os("INKWELL_MEASURE_ROUTE_RECALL").is_some())
        {
            self.predict_next_layer_route(
                x,
                Some(&attn_out),
                layer,
                RoutePredictor::RouterLookahead,
            );
        }

        Ok(x.iter()
            .zip(&attn_out)
            .zip(&ffn_out)
            .map(|((a, b), c)| a + b + c)
            .collect())
    }

    /// Runs every loaded layer in sequence on `x` (`[seq_len, hidden_dim]`),
    /// each layer's output feeding the next. Returns the final hidden
    /// states, same shape — one step short of logits (`compute_logits`).
    ///
    /// Requires [`Self::load_all_layers`] to have been called first.
    ///
    /// `kv_cache`, when given, makes this an incremental decode step: `x`
    /// holds only the new tokens and each layer's attention reuses its
    /// accumulated keys and values. `None` runs a full prefill pass.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if a `MoE` layer's expert reads fail.
    ///
    /// # Panics
    ///
    /// Panics if any layer's weights weren't loaded (see `load_all_layers`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_all_layers<B: inkwell_core::ComputeBackend>(
        &self,
        x: &[f32],
        seq_len: usize,
        path: &Path,
        file: &GgufFile,
        backend: &mut B,
        mut kv_cache: Option<&mut inkwell_core::KvCache>,
        expert_cache: &mut inkwell_gguf::ByteQuotaCache,
        gpu_expert_cache: &mut inkwell_core::ExpertGpuCache,
    ) -> io::Result<Vec<f32>> {
        if let Some(cache) = kv_cache.as_deref() {
            self.ensure_gpu_kv_state(backend, cache)?;
        }
        // Once a persistent GPU KV state exists it is the only length
        // authority, since the GPU-decode branch never touches the CPU
        // `KvCache`. A later batched call would therefore compute a stale
        // `start_pos` and skip everything generated since the last prefill,
        // so it is decomposed into single-token passes that all go through
        // the GPU-cached path.
        if self.gpu_kv_state.borrow().is_some() && seq_len > 1 {
            let hidden_dim = x.len() / seq_len;
            let mut out = Vec::with_capacity(x.len());
            for row in x.chunks_exact(hidden_dim) {
                gpu_expert_cache.on_token();
                let mut hidden = row.to_vec();
                for layer in 0..self.config.num_layers {
                    hidden = self.forward_layer(
                        &hidden,
                        1,
                        layer,
                        path,
                        file,
                        backend,
                        None,
                        expert_cache,
                        gpu_expert_cache,
                    )?;
                }
                if let Some(state) = self.gpu_kv_state.borrow_mut().as_mut() {
                    state.len = state
                        .len
                        .checked_add(1)
                        .ok_or_else(|| io::Error::other("GPU KV cache length overflow"))?;
                }
                out.extend_from_slice(&hidden);
            }
            return Ok(out);
        }
        // One decay tick per token position, prefill or decode alike.
        for _ in 0..seq_len {
            gpu_expert_cache.on_token();
        }
        let mut hidden = x.to_vec();
        for layer in 0..self.config.num_layers {
            let layer_kv_cache = kv_cache.as_mut().map(|c| c.layer_mut(layer));
            hidden = self.forward_layer(
                &hidden,
                seq_len,
                layer,
                path,
                file,
                backend,
                layer_kv_cache,
                expert_cache,
                gpu_expert_cache,
            )?;
        }
        if seq_len == 1 {
            if let Some(state) = self.gpu_kv_state.borrow_mut().as_mut() {
                state.len = state
                    .len
                    .checked_add(seq_len)
                    .ok_or_else(|| io::Error::other("GPU KV cache length overflow"))?;
            }
        }
        Ok(hidden)
    }

    /// Looks up `token_ids`' embedding rows from the cached
    /// `token_embd.weight`, returning `[token_ids.len(), hidden_dim]`
    /// row-major.
    ///
    /// # Panics
    ///
    /// Panics if `load_token_embd`/`load_all_layers` hasn't been called, or
    /// if any `token_ids` entry is `>= vocab_size`.
    #[must_use]
    pub fn embed_tokens(&self, token_ids: &[u32]) -> Vec<f32> {
        let hidden_dim = self.config.hidden_dim;
        // Dequantize only the requested rows out of the still-quantized
        // `token_embd` bytes: one row is `row_bytes` of block-quantized data,
        // so this never scans the tensor, and the RAM an `f32` expansion
        // would need is worth far more to `ByteQuotaCache`.
        let (ggml_type, raw, element_count) = self
            .token_embd_quant
            .as_ref()
            .unwrap_or_else(|| panic!("token_embd not loaded — call load_token_embd first"));
        let rows = usize::try_from(*element_count).unwrap_or(0) / hidden_dim.max(1);
        let row_bytes = raw.len().checked_div(rows).unwrap_or(0);

        let mut x = Vec::with_capacity(token_ids.len() * hidden_dim);
        for &id in token_ids {
            let id = usize::try_from(id).unwrap_or(usize::MAX);
            let start = id.saturating_mul(row_bytes);
            let end = start.saturating_add(row_bytes);
            assert!(
                end <= raw.len(),
                "token id {id} is outside token_embd's {rows} rows"
            );
            let row = inkwell_gguf::dequantize(
                *ggml_type,
                &raw[start..end],
                u64::try_from(hidden_dim).unwrap_or(0),
            )
            .expect("token_embd row dequant");
            x.extend_from_slice(&row);
        }
        x
    }

    /// Projects `hidden` (`[seq_len, hidden_dim]`) to vocabulary logits:
    /// `output_norm`, then the tied embedding matrix, then `logit_scale`.
    /// Returns `[seq_len, vocab_size]` row-major.
    ///
    /// The embedding is tied: this architecture has no separate
    /// `output.weight` tensor, so `token_embd.weight` is reused as the output
    /// projection.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if `output_norm.weight`/`token_embd.weight` are
    /// missing or unreadable, or if a backend's `upload`/`matmul` call
    /// fails.
    ///
    /// # Panics
    ///
    /// Panics if `hidden.len() != seq_len * hidden_dim`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_logits<B: inkwell_core::ComputeBackend>(
        &self,
        hidden: &[f32],
        seq_len: usize,
        path: &Path,
        file: &GgufFile,
        backend: &mut B,
        embd_handle: &mut Option<inkwell_core::DeviceHandle>,
    ) -> io::Result<Vec<f32>> {
        let hidden_dim = self.config.hidden_dim;
        assert_eq!(
            hidden.len(),
            seq_len * hidden_dim,
            "hidden must be seq_len*hidden_dim"
        );

        // Cached by `load_token_embd`; the disk fallback keeps
        // `compute_logits` working for callers that never called it.
        let output_norm = if let Some(cached) = &self.output_norm {
            cached.clone()
        } else {
            let total_file_len = std::fs::metadata(path)?.len();
            let norm_tensor = file
                .tensor("output_norm.weight")
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "output_norm.weight"))?;
            inkwell_gguf::read_and_dequantize_tensor(
                &mut File::open(path)?,
                file,
                norm_tensor,
                total_file_len,
            )
            .map_err(io::Error::other)?
        };
        let normed = inkwell_core::rms_norm(
            hidden,
            &output_norm,
            seq_len,
            hidden_dim,
            self.config.rms_eps,
        );

        let (_, _, embd_elements) = self
            .token_embd_quant
            .as_ref()
            .unwrap_or_else(|| panic!("token_embd not loaded — call load_token_embd first"));
        let vocab_size = usize::try_from(*embd_elements).unwrap_or(0) / hidden_dim.max(1);
        // The tied output projection is uploaded once, into the caller-owned
        // `embd_handle`, as raw quantized bytes rather than an `f32` expansion
        // so a backend with a fused quantized kernel reads far less per token.
        // Backends without one dequantize inside `upload_quantized`'s default.
        let handle = match (&*embd_handle, &self.token_embd_quant) {
            (Some(h), _) => *h,
            (None, Some((ggml_type, raw, element_count))) => {
                let h = backend
                    .upload_quantized(*ggml_type, std::sync::Arc::clone(raw), *element_count)
                    .map_err(|e| io::Error::other(e.to_string()))?;
                *embd_handle = Some(h);
                h
            }
            (None, None) => {
                return Err(io::Error::other(
                    "token_embd not loaded — call load_token_embd first",
                ));
            }
        };
        let mut logits = backend
            .matmul(handle, &normed, seq_len, hidden_dim)
            .map_err(|e| io::Error::other(e.to_string()))?;
        debug_assert_eq!(logits.len(), seq_len * vocab_size);
        if (self.config.logit_scale - 1.0).abs() > f32::EPSILON {
            for l in &mut logits {
                *l *= self.config.logit_scale;
            }
        }
        Ok(logits)
    }
}
