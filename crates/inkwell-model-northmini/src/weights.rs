//! North-Mini loading of resident attention, router, dense FFN, and embedding weights.

use super::{
    AttentionWeightCache, AttentionWeights, DenseFfnWeights, GgufFile, NorthMiniModel, ProjKind,
    QuantizedTensor, RouterWeights, TensorInfo,
};

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

impl NorthMiniModel {
    /// Reads and caches layer `layer`'s router weight (`ffn_gate_inp`). Must
    /// be called before `route` for that layer, and is only defined for `MoE`
    /// layers: the leading dense layers have no `ffn_gate_inp` tensor.
    ///
    /// `attn_norm` is shared with the attention block and is loaded by
    /// [`Self::load_attention_layer`] instead.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the tensor is missing, if reading its bytes
    /// from `reader` fails, or if its `ggml_type` has no dequantization
    /// support yet.
    pub fn load_router_layer<R: Read + Seek>(
        &mut self,
        mut reader: R,
        file: &GgufFile,
        layer: usize,
    ) -> io::Result<()> {
        let router_name = format!("blk.{layer}.ffn_gate_inp.weight");
        let router_tensor = self
            .dense
            .iter()
            .find(|t| t.name == router_name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, router_name))?;

        let hidden_dim = usize::try_from(router_tensor.shape[0]).unwrap_or(0);
        let num_experts = usize::try_from(router_tensor.shape[1]).unwrap_or(0);
        let total_file_len = reader.seek(SeekFrom::End(0))?;
        let router_data = inkwell_gguf::read_and_dequantize_tensor(
            &mut reader,
            file,
            router_tensor,
            total_file_len,
        )
        .map_err(io::Error::other)?;

        self.router_weights[layer] = Some(RouterWeights {
            hidden_dim,
            num_experts,
            data: router_data,
        });
        Ok(())
    }

    /// Reads and caches layer `layer`'s attention-block weights: `attn_norm`
    /// and the Q/K/V/O projections. Every layer has these tensors, dense or
    /// `MoE`, and this is the only place `attn_norm` is loaded, so it must be
    /// called before both `attention_forward` and `route` for that layer.
    ///
    /// This architecture has no `blk.N.attn_{q,k}_norm.weight` tensors.
    ///
    /// The Q/K/V/O bytes are uploaded through `attn_cache` during load and
    /// not retained afterwards.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if any required tensor is missing, if reading
    /// its bytes fails, or if its `ggml_type` has no dequantization support
    /// yet.
    pub fn load_attention_layer<R: Read + Seek, B: inkwell_core::ComputeBackend>(
        &mut self,
        mut reader: R,
        file: &GgufFile,
        layer: usize,
        backend: &mut B,
        attn_cache: &mut AttentionWeightCache,
    ) -> io::Result<()> {
        let total_file_len = reader.seek(SeekFrom::End(0))?;
        let find_tensor = |suffix: &str| -> io::Result<&TensorInfo> {
            let name = format!("blk.{layer}.{suffix}.weight");
            self.dense
                .iter()
                .find(|t| t.name == name)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, name))
        };
        // `attn_norm` is `F32` on disk, so there is no quantized format to
        // preserve; it stays a plain `Vec<f32>` like the other norm weights.
        let attn_norm_tensor = find_tensor("attn_norm")?;
        let attn_norm = inkwell_gguf::read_and_dequantize_tensor(
            &mut reader,
            file,
            attn_norm_tensor,
            total_file_len,
        )
        .map_err(io::Error::other)?;

        // Q/K/V/O projections are read as raw quantized bytes and uploaded
        // immediately; the local `QuantizedTensor` is scoped to this call.
        let mut load_and_upload = |suffix: &str,
                                   kind: ProjKind|
         -> io::Result<inkwell_core::DeviceHandle> {
            let tensor = find_tensor(suffix)?;
            let raw = inkwell_gguf::read_tensor_raw_span(&mut reader, file, tensor, total_file_len)
                .map_err(io::Error::other)?;
            let quantized = QuantizedTensor {
                raw,
                ggml_type: tensor.ggml_type,
                element_count: tensor.element_count(),
            };
            Ok(attn_cache.get_or_upload(backend, layer, kind, &quantized))
        };

        let q_proj = load_and_upload("attn_q", ProjKind::Q)?;
        let k_proj = load_and_upload("attn_k", ProjKind::K)?;
        let v_proj = load_and_upload("attn_v", ProjKind::V)?;
        let o_proj = load_and_upload("attn_output", ProjKind::O)?;

        self.attn_norm_weights[layer] = Some(attn_norm);
        self.attention_weights[layer] = Some(AttentionWeights {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
        });
        Ok(())
    }

    /// Reads and caches a leading dense layer's `SwiGLU` FFN weights
    /// (`ffn_gate`/`ffn_up`/`ffn_down`). `MoE` layers have `_exps`-suffixed
    /// expert tensors instead; see [`Self::moe_ffn_forward`].
    ///
    /// # Errors
    ///
    /// Returns an I/O error if any tensor is missing, if reading its bytes
    /// fails, or if its `ggml_type` has no dequantization support yet.
    pub fn load_dense_ffn_layer<R: Read + Seek, B: inkwell_core::ComputeBackend>(
        &mut self,
        mut reader: R,
        file: &GgufFile,
        layer: usize,
        backend: &mut B,
        attn_cache: &mut AttentionWeightCache,
    ) -> io::Result<()> {
        let total_file_len = reader.seek(SeekFrom::End(0))?;
        // Read as raw quantized bytes and uploaded immediately, as in
        // `load_attention_layer`. `out_dim` comes from the tensor's shape, so
        // no dequantization is needed to obtain it.
        let mut load_and_upload = |suffix: &str,
                                   kind: ProjKind|
         -> io::Result<(inkwell_core::DeviceHandle, usize)> {
            let name = format!("blk.{layer}.{suffix}.weight");
            let tensor = self
                .dense
                .iter()
                .find(|t| t.name == name)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, name))?;
            let out_dim = usize::try_from(tensor.shape[1]).unwrap_or(0);
            let raw = inkwell_gguf::read_tensor_raw_span(&mut reader, file, tensor, total_file_len)
                .map_err(io::Error::other)?;
            let quantized = QuantizedTensor {
                raw,
                ggml_type: tensor.ggml_type,
                element_count: tensor.element_count(),
            };
            let handle = attn_cache.get_or_upload(backend, layer, kind, &quantized);
            Ok((handle, out_dim))
        };

        let (gate, ffn_dim) = load_and_upload("ffn_gate", ProjKind::Gate)?;
        let (up, _) = load_and_upload("ffn_up", ProjKind::Up)?;
        let (down, _) = load_and_upload("ffn_down", ProjKind::Down)?;

        self.dense_ffn_weights[layer] = Some(DenseFfnWeights {
            gate,
            up,
            down,
            ffn_dim,
        });
        Ok(())
    }

    /// Loads every layer's weights: `load_attention_layer` for all layers,
    /// plus `load_dense_ffn_layer` for the leading dense layers and
    /// `load_router_layer` for the `MoE` ones. Must be called before
    /// `forward_all_layers`.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if any layer's tensor reads fail.
    pub fn load_all_layers<B: inkwell_core::ComputeBackend>(
        &mut self,
        path: &Path,
        file: &GgufFile,
        backend: &mut B,
        attn_cache: &mut AttentionWeightCache,
    ) -> io::Result<()> {
        for layer in 0..self.config.num_layers {
            self.load_attention_layer(File::open(path)?, file, layer, backend, attn_cache)?;
            if layer < self.config.leading_dense_block_count {
                self.load_dense_ffn_layer(File::open(path)?, file, layer, backend, attn_cache)?;
            } else {
                self.load_router_layer(File::open(path)?, file, layer)?;
            }
        }
        self.load_token_embd(path, file)?;
        Ok(())
    }

    /// Caches `token_embd.weight` and `output_norm.weight` so
    /// `embed_tokens` and `compute_logits` never re-read them per token.
    /// Calling it again replaces the cached copies.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if `token_embd.weight` is missing or unreadable.
    pub fn load_token_embd(&mut self, path: &Path, file: &GgufFile) -> io::Result<()> {
        let total_file_len = std::fs::metadata(path)?.len();
        let embd_tensor = file
            .tensor("token_embd.weight")
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "token_embd.weight"))?;
        // The embedding stays quantized: `compute_logits` uploads these bytes
        // directly, and `embed_tokens` dequantizes single rows on demand.
        let raw = inkwell_gguf::read_tensor_raw_span(
            &mut File::open(path)?,
            file,
            embd_tensor,
            total_file_len,
        )?;
        let element_count = embd_tensor.element_count();
        self.token_embd_quant = Some((
            embd_tensor.ggml_type,
            std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
            element_count,
        ));

        let norm_tensor = file
            .tensor("output_norm.weight")
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "output_norm.weight"))?;
        self.output_norm = Some(
            inkwell_gguf::read_and_dequantize_tensor(
                &mut File::open(path)?,
                file,
                norm_tensor,
                total_file_len,
            )
            .map_err(io::Error::other)?,
        );
        Ok(())
    }
}
