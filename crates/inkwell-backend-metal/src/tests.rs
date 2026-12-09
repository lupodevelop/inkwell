// Test fixtures build synthetic quantized blocks and index patterns
// from loop counters, so narrowing and precision casts are pervasive
// and deliberate here; the values are small constants chosen by the
// test itself, never data from a file.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::items_after_statements,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use super::moe::moe_fused_format_eligible;
use super::*;
use inkwell_backend_cpu::CpuBackend;
use inkwell_gguf::GgufFile;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

#[test]
fn moe_fused_format_includes_north_mini_ud_layers() {
    assert!(moe_fused_format_eligible(
        inkwell_gguf::GgmlType::Iq2S,
        inkwell_gguf::GgmlType::Iq2S,
        inkwell_gguf::GgmlType::Iq4Xs,
    ));
    assert!(!moe_fused_format_eligible(
        inkwell_gguf::GgmlType::Iq2S,
        inkwell_gguf::GgmlType::Iq2S,
        inkwell_gguf::GgmlType::Iq3Xxs,
    ));
}

/// Inkling-Small's dominant routed-expert format (27 of its 40 `MoE`
/// layers, per the real GGUF's tensor-info): `IQ1_S` gate/up paired
/// with an `IQ3_XXS` down. `IQ1_S` never appears as a down format in
/// that model, so that direction is deliberately left ineligible here.
#[test]
fn moe_fused_format_includes_inkling_majority_layers() {
    assert!(moe_fused_format_eligible(
        inkwell_gguf::GgmlType::Iq1S,
        inkwell_gguf::GgmlType::Iq1S,
        inkwell_gguf::GgmlType::Iq3Xxs,
    ));
    assert!(!moe_fused_format_eligible(
        inkwell_gguf::GgmlType::Iq3Xxs,
        inkwell_gguf::GgmlType::Iq1S,
        inkwell_gguf::GgmlType::Iq1S,
    ));
}

/// Inkling-Small's *shared* experts, 2 per layer across all 40 `MoE`
/// layers, in exactly two triples: `Q5_K`/`Q5_K`/`Q6_K` (39 layers) and
/// `Q6_K`/`Q6_K`/`Q8_0` (layer 41). Neighbouring K-quant triples stay
/// ineligible — the grouped kernels exist for these formats in these
/// roles and no others.
#[test]
fn moe_fused_format_includes_inkling_shared_experts() {
    assert!(moe_fused_format_eligible(
        inkwell_gguf::GgmlType::Q5K,
        inkwell_gguf::GgmlType::Q5K,
        inkwell_gguf::GgmlType::Q6K,
    ));
    assert!(moe_fused_format_eligible(
        inkwell_gguf::GgmlType::Q6K,
        inkwell_gguf::GgmlType::Q6K,
        inkwell_gguf::GgmlType::Q8_0,
    ));
    // Mixed gate/up, and the two triples' halves crossed over.
    assert!(!moe_fused_format_eligible(
        inkwell_gguf::GgmlType::Q5K,
        inkwell_gguf::GgmlType::Q6K,
        inkwell_gguf::GgmlType::Q8_0,
    ));
    assert!(!moe_fused_format_eligible(
        inkwell_gguf::GgmlType::Q5K,
        inkwell_gguf::GgmlType::Q5K,
        inkwell_gguf::GgmlType::Q8_0,
    ));
    assert!(!moe_fused_format_eligible(
        inkwell_gguf::GgmlType::Q6K,
        inkwell_gguf::GgmlType::Q6K,
        inkwell_gguf::GgmlType::Q6K,
    ));
    assert!(!moe_fused_format_eligible(
        inkwell_gguf::GgmlType::Q5K,
        inkwell_gguf::GgmlType::Q5K,
        inkwell_gguf::GgmlType::Q5K,
    ));
}

/// `matmul` (batched dispatch) must agree with looping `matvec`
/// row-by-row, across several row counts including the degenerate 0
/// and 1.
#[test]
#[ignore = "requires a Metal device"]
fn matmul_matches_per_row_matvec() {
    let mut metal = MetalBackend::new();
    let mut cpu = CpuBackend::new();

    let k_dim = 6usize;
    let n = 10usize;
    #[allow(clippy::cast_precision_loss)] // small deterministic values, exact in f32
    let weight: Vec<f32> = (0..n * k_dim)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.2)
        .collect();

    for rows in [0usize, 1, 2, 5, 17] {
        #[allow(clippy::cast_precision_loss)]
        let input: Vec<f32> = (0..rows * k_dim)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.3)
            .collect();

        let cpu_handle = cpu.upload(&weight).expect("cpu upload");
        let cpu_out = cpu
            .matmul(cpu_handle, &input, rows, k_dim)
            .expect("cpu matmul");

        let metal_handle = metal.upload(&weight).expect("metal upload");
        let metal_out = metal
            .matmul(metal_handle, &input, rows, k_dim)
            .expect("metal matmul");

        assert_eq!(
            cpu_out.len(),
            rows * n,
            "rows={rows}: cpu output length wrong"
        );
        assert_eq!(
            metal_out.len(),
            rows * n,
            "rows={rows}: metal output length wrong"
        );
        for (i, (c, m)) in cpu_out.iter().zip(&metal_out).enumerate() {
            assert!(
                (c - m).abs() < 1e-3,
                "rows={rows} idx={i}: cpu={c} metal={m}"
            );
        }
    }
    println!("matmul matches per-row matvec across rows in {{0,1,2,5,17}}");
}

/// Sweeps N across and around `maxTotalThreadsPerThreadgroup`, plus a
/// vocab-sized N. A dispatch that assumes N fits in one threadgroup is
/// silently wrong — not a crash, not NaN — once N exceeds that limit,
/// so correctness at one N proves nothing about the others.
#[test]
#[ignore = "requires a Metal device"]
fn matvec_matches_cpu_across_n_boundaries() {
    let mut metal = MetalBackend::new();
    let mut cpu = CpuBackend::new();

    let max_threads = metal.gemv_pipeline.maxTotalThreadsPerThreadgroup();
    println!("maxTotalThreadsPerThreadgroup = {max_threads}");

    let k_dim = 8usize; // small and fixed — this test sweeps N, not K
    let candidate_ns: Vec<usize> = vec![
        1,
        2,
        7,
        max_threads.saturating_sub(1).max(1),
        max_threads,
        max_threads + 1,
        max_threads * 2,
        max_threads * 2 + 1,
        max_threads * 3 + 5,
        50304, // vocab size — output.weight's real N, once Q6_K exists
    ];

    for n in candidate_ns {
        // Deterministic rather than random, for reproducible failures.
        #[allow(clippy::cast_precision_loss)] // i % 13 < 13, always exact
        let weight: Vec<f32> = (0..n * k_dim)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
            .collect();
        #[allow(clippy::cast_precision_loss)] // i % 5 < 5, always exact
        let input: Vec<f32> = (0..k_dim).map(|i| ((i % 5) as f32 - 2.0) * 0.3).collect();

        let cpu_handle = cpu.upload(&weight).expect("cpu upload");
        let cpu_out = cpu.matvec(cpu_handle, &input).expect("cpu matvec");

        let metal_handle = metal.upload(&weight).expect("metal upload");
        let metal_out = metal.matvec(metal_handle, &input).expect("metal matvec");

        assert_eq!(cpu_out.len(), n, "n={n}: cpu output length wrong");
        assert_eq!(metal_out.len(), n, "n={n}: metal output length wrong");
        for (i, (c, m)) in cpu_out.iter().zip(&metal_out).enumerate() {
            assert!((c - m).abs() < 1e-3, "n={n} idx={i}: cpu={c} metal={m}");
        }
    }
    println!("matvec matches CPU across every N boundary tested, up to vocab-sized N=50304");
}

/// `RMSNorm`, f32 matvec, and residual add chained device-resident:
/// nothing leaves Metal until the final explicit readback.
#[test]
#[ignore = "requires a Metal device"]
fn device_hidden_state_primitives_match_host_reference() {
    let mut metal = MetalBackend::new();
    let input = [1.0f32, -2.0, 3.0, -4.0];
    let norm_weight = [1.0f32, 0.5, 1.5, 2.0];
    let projection = [0.5f32, -1.0, 0.25, 2.0, -0.75, 0.5, 1.25, -0.25];
    let residual = [0.25f32, 0.5];
    let input_handle = metal.upload(&input).expect("input upload");
    let norm_weight_handle = metal.upload(&norm_weight).expect("norm upload");
    let projection_handle = metal.upload(&projection).expect("projection upload");
    let residual_handle = metal.upload(&residual).expect("residual upload");

    let normed_handle = metal
        .rms_norm_device(input_handle, norm_weight_handle, 1, 4, 1e-5)
        .expect("device RMSNorm");
    let projected_handle = metal
        .matvec_device(projection_handle, normed_handle, 1, 4)
        .expect("device matvec");
    let output_handle = metal
        .add_device(projected_handle, residual_handle, 2)
        .expect("device residual add");
    let output = metal.read_activation(output_handle).expect("read output");

    let mean_square = input.iter().map(|value| value * value).sum::<f32>() / 4.0;
    let inv_rms = 1.0 / (mean_square + 1e-5).sqrt();
    let normed: Vec<f32> = input
        .iter()
        .zip(norm_weight)
        .map(|(&value, weight)| value * inv_rms * weight)
        .collect();
    let projected = [
        (0..4).map(|i| projection[i] * normed[i]).sum::<f32>(),
        (0..4).map(|i| projection[4 + i] * normed[i]).sum::<f32>(),
    ];
    let expected = [projected[0] + residual[0], projected[1] + residual[1]];
    for (index, (actual, expected)) in output.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() < 1e-4,
            "index {index}: {actual} vs {expected}"
        );
    }
}

/// `matmul`'s tiled `simdgroup_matrix` path (`gemm_tiled_f16`) engages
/// only when `k_dim % 8 == 0 && n % 32 == 0`; these dimensions are
/// chosen to hit it, and `rows` sweeps across the tile's 32-row
/// padding boundary to catch off-by-one padding/truncation errors.
///
/// Tolerance is `f16`-sized, not `1e-3` like the f32 tests: this path
/// deliberately rounds weights and activations to `half` to use the
/// GPU's matrix units.
#[test]
#[ignore = "requires a Metal device"]
fn matmul_tiled_f16_matches_cpu_naive() {
    let mut metal = MetalBackend::new();
    let mut cpu = CpuBackend::new();

    let k_dim = 64usize; // multiple of 8
    let n = 64usize; // multiple of 32 (TILE)
    #[allow(clippy::cast_precision_loss)]
    let weight: Vec<f32> = (0..n * k_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();

    for rows in [0usize, 1, 17, 31, 32, 33] {
        #[allow(clippy::cast_precision_loss)]
        let input: Vec<f32> = (0..rows * k_dim)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.15)
            .collect();

        let cpu_handle = cpu.upload(&weight).expect("cpu upload");
        let cpu_out = cpu
            .matmul(cpu_handle, &input, rows, k_dim)
            .expect("cpu matmul");

        let metal_handle = metal.upload(&weight).expect("metal upload");
        let metal_out = metal
            .matmul(metal_handle, &input, rows, k_dim)
            .expect("metal tiled matmul");

        assert_eq!(
            cpu_out.len(),
            rows * n,
            "rows={rows}: cpu output length wrong"
        );
        assert_eq!(
            metal_out.len(),
            rows * n,
            "rows={rows}: metal output length wrong"
        );

        let max_abs_diff = cpu_out
            .iter()
            .zip(&metal_out)
            .map(|(c, m)| (c - m).abs())
            .fold(0.0f32, f32::max);
        println!("rows={rows}: max |cpu - metal(tiled f16)| = {max_abs_diff}");
        assert!(
            max_abs_diff < 0.2,
            "rows={rows}: tiled f16 matmul diverges too much from CPU: {max_abs_diff}"
        );
    }
}

/// `matmul_batch` (three weights sharing one input, the Q/K/V shape)
/// must produce exactly the results of three separate `matmul` calls:
/// batching changes when the GPU does the work, not what it computes.
/// Dimensions are chosen to hit the tiled batch path.
#[test]
#[ignore = "requires a Metal device"]
fn matmul_batch_matches_separate_matmul_calls() {
    let mut metal = MetalBackend::new();

    let k_dim = 64usize;
    let n = 64usize;
    #[allow(clippy::cast_precision_loss)]
    let weight_q: Vec<f32> = (0..n * k_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let weight_k: Vec<f32> = (0..n * k_dim)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.1)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let weight_v: Vec<f32> = (0..n * k_dim)
        .map(|i| ((i % 9) as f32 - 4.0) * 0.1)
        .collect();

    for rows in [1usize, 5, 33] {
        #[allow(clippy::cast_precision_loss)]
        let input: Vec<f32> = (0..rows * k_dim)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.15)
            .collect();

        let hq = metal.upload(&weight_q).expect("upload q");
        let hk = metal.upload(&weight_k).expect("upload k");
        let hv = metal.upload(&weight_v).expect("upload v");

        let separate_q = metal.matmul(hq, &input, rows, k_dim).expect("q matmul");
        let separate_k = metal.matmul(hk, &input, rows, k_dim).expect("k matmul");
        let separate_v = metal.matmul(hv, &input, rows, k_dim).expect("v matmul");

        let batched = metal
            .matmul_batch(&[hq, hk, hv], &input, rows, k_dim)
            .expect("batched qkv matmul");

        metal.free(hq).unwrap();
        metal.free(hk).unwrap();
        metal.free(hv).unwrap();

        assert_eq!(batched.len(), 3, "rows={rows}: expected 3 outputs");
        assert_eq!(batched[0], separate_q, "rows={rows}: Q mismatch");
        assert_eq!(batched[1], separate_k, "rows={rows}: K mismatch");
        assert_eq!(batched[2], separate_v, "rows={rows}: V mismatch");
    }
    println!("matmul_batch matches three separate matmul calls across rows in {{1,5,33}}");
}

/// `matmul_batch` on real quantized `Q5_K` Q/K/V handles must match
/// three separate `matmul` calls exactly, and must route through
/// `matmul_batch_same_format_quantized` rather than silently falling
/// back to the per-weight loop. The routing is checked via
/// `gpu::Gpu::commits()` (+1 batched vs +3
/// separate); numeric equality alone a silent fallback would satisfy.
#[test]
#[ignore = "needs the real North-Mini GGUF file + a Metal device"]
fn matmul_batch_quantized_qkv_matches_separate_calls_in_one_command_buffer() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();

    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    let q_tensor = gguf
        .tensor("blk.1.attn_q.weight")
        .expect("real Q5_K attn_q");
    let k_tensor = gguf
        .tensor("blk.1.attn_k.weight")
        .expect("real Q5_K attn_k");
    let v_tensor = gguf
        .tensor("blk.1.attn_v.weight")
        .expect("real Q5_K attn_v");
    for t in [q_tensor, k_tensor, v_tensor] {
        assert_eq!(t.ggml_type, inkwell_gguf::GgmlType::Q5K);
    }

    let hidden_dim = 2048;
    #[allow(clippy::cast_precision_loss)]
    let hidden_state: Vec<f32> = (0..hidden_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();

    let mut metal = MetalBackend::new();
    let mut upload = |tensor: &inkwell_gguf::TensorInfo| -> DeviceHandle {
        let mut reader = File::open(&path).expect("reopen");
        let raw = inkwell_gguf::read_tensor_raw_span(&mut reader, &gguf, tensor, total_file_len)
            .expect("read raw real tensor");
        metal
            .upload_quantized(
                inkwell_gguf::GgmlType::Q5K,
                std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                tensor.element_count(),
            )
            .expect("q5k upload")
    };
    let hq = upload(q_tensor);
    let hk = upload(k_tensor);
    let hv = upload(v_tensor);

    let commits_before_separate = metal.gpu.commits();
    let separate_q = metal
        .matmul(hq, &hidden_state, 1, hidden_dim)
        .expect("q matmul");
    let separate_k = metal
        .matmul(hk, &hidden_state, 1, hidden_dim)
        .expect("k matmul");
    let separate_v = metal
        .matmul(hv, &hidden_state, 1, hidden_dim)
        .expect("v matmul");
    let commits_after_separate = metal.gpu.commits();
    assert_eq!(
        commits_after_separate - commits_before_separate,
        3,
        "three separate matmul calls should cost three command-buffer commits"
    );

    let commits_before_batched = metal.gpu.commits();
    let batched = metal
        .matmul_batch(&[hq, hk, hv], &hidden_state, 1, hidden_dim)
        .expect("batched qkv matmul");
    let commits_after_batched = metal.gpu.commits();
    assert_eq!(
        commits_after_batched - commits_before_batched,
        1,
        "batched Q/K/V (same GgmlType, same input) must cost exactly ONE command-buffer \
         commit, not fall back to the per-weight loop"
    );

    assert_eq!(batched.len(), 3);
    assert_eq!(batched[0], separate_q, "Q mismatch");
    assert_eq!(batched[1], separate_k, "K mismatch");
    assert_eq!(batched[2], separate_v, "V mismatch");
    println!("matmul_batch on real Q5_K Q/K/V: matches separate calls, 3 commits -> 1 commit");
}

/// `attn_projections` must (a) cost exactly one command-buffer commit
/// for a *mixed-format* group — three real `Q5_K` projections plus a
/// `Q8_0` one, which `matmul_batch`'s same-format path cannot take —
/// and (b) agree with the per-weight `matmul` results.
///
/// Q/K/V go through the merged `gemm_qkv_q5k_fused_simd` kernel, whose
/// `simd_sum` reduction reassociates the dot product, so those three
/// are compared with a tolerance rather than bit-for-bit. The `Q8_0`
/// projection runs the same kernel and grid as `matmul` does and is
/// checked exactly — if it were silently reassociated too, that would
/// mean the group had taken some other path.
#[test]
#[ignore = "needs the real North-Mini GGUF file + a Metal device"]
fn attn_projections_merges_a_mixed_format_group_into_one_command_buffer() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();
    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };

    let hidden_dim = 2048;
    #[allow(clippy::cast_precision_loss)]
    let hidden_state: Vec<f32> = (0..hidden_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();

    let mut metal = MetalBackend::new();
    let mut upload_q5k = |name: &str| -> DeviceHandle {
        let tensor = gguf.tensor(name).expect("real Q5_K tensor");
        assert_eq!(tensor.ggml_type, inkwell_gguf::GgmlType::Q5K);
        let mut reader = File::open(&path).expect("reopen");
        let raw = inkwell_gguf::read_tensor_raw_span(&mut reader, &gguf, tensor, total_file_len)
            .expect("read raw real tensor");
        metal
            .upload_quantized(
                inkwell_gguf::GgmlType::Q5K,
                std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                tensor.element_count(),
            )
            .expect("q5k upload")
    };
    let hq = upload_q5k("blk.1.attn_q.weight");
    let hk = upload_q5k("blk.1.attn_k.weight");
    let hv = upload_q5k("blk.1.attn_v.weight");

    // A synthetic `Q8_0` fourth projection: Inkling's `attn_r` format,
    // which this file does not carry. 64 rows of `hidden_dim`, each a
    // run of 32-element blocks (fp16 scale + 32 int8).
    let r_rows = 64usize;
    let blocks_per_row = hidden_dim / Q80_QK;
    let mut r_raw = Vec::with_capacity(r_rows * blocks_per_row * Q80_BLOCK_SIZE);
    for row in 0..r_rows {
        for b in 0..blocks_per_row {
            // fp16 0.5, as raw bits, so no half-float encoder is needed.
            r_raw.extend_from_slice(&0x3800u16.to_le_bytes());
            for e in 0..Q80_QK {
                let q = u8::try_from((row + b + e) % 251).unwrap_or(0);
                // Reinterpreted as `i8` by the kernel; the byte is what
                // matters, so build the byte directly.
                r_raw.push(q.wrapping_sub(125));
            }
        }
    }
    let hr = metal
        .upload_quantized(
            inkwell_gguf::GgmlType::Q8_0,
            std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&r_raw)),
            (r_rows * hidden_dim) as u64,
        )
        .expect("q8_0 upload");

    let separate: Vec<Vec<f32>> = [hq, hk, hv, hr]
        .iter()
        .map(|&h| {
            metal
                .matmul(h, &hidden_state, 1, hidden_dim)
                .expect("matmul")
        })
        .collect();

    let before = metal.gpu.commits();
    let grouped = metal
        .attn_projections(&[hq, hk, hv, hr], &hidden_state, 1, hidden_dim)
        .expect("grouped projections");
    assert_eq!(
        metal.gpu.commits() - before,
        1,
        "a mixed Q5_K/Q8_0 projection group must cost ONE command-buffer commit"
    );

    assert_eq!(grouped.len(), 4);
    for (i, (got, want)) in grouped.iter().zip(&separate).enumerate() {
        assert_eq!(got.len(), want.len(), "projection {i} length");
        for (a, b) in got.iter().zip(want) {
            if i == 3 {
                assert!(
                    (a - b).abs() < f32::EPSILON,
                    "Q8_0 projection must be exact"
                );
            } else {
                assert!(
                    (a - b).abs() <= 1e-3 * b.abs().max(1.0),
                    "merged Q/K/V projection {i} drifted: {a} vs {b}"
                );
            }
        }
    }
    // A multi-row (prefill) call must NOT merge: the merged kernel
    // reads `x` from offset zero and would compute row 0 four times.
    // Still one command buffer, but bit-identical to `matmul`.
    let two_rows: Vec<f32> = hidden_state
        .iter()
        .chain(hidden_state.iter())
        .copied()
        .collect();
    let separate_two: Vec<Vec<f32>> = [hq, hk, hv, hr]
        .iter()
        .map(|&h| metal.matmul(h, &two_rows, 2, hidden_dim).expect("matmul"))
        .collect();
    let grouped_two = metal
        .attn_projections(&[hq, hk, hv, hr], &two_rows, 2, hidden_dim)
        .expect("grouped projections, 2 rows");
    assert_eq!(
        grouped_two, separate_two,
        "a multi-row projection group must fall back to per-weight dispatches, exactly"
    );

    println!(
        "attn_projections: 4 mixed-format projections in 1 commit, {} rows merged",
        separate[0].len() + separate[1].len() + separate[2].len()
    );
}

/// With the ports opted in, `attn_projections` must pick the ported
/// kernel **per weight**, not once for the group, and every output must
/// still be the CPU-dequant answer.
///
/// This is the contract behind the `attn_qkv` fix: Inkling's group is
/// three `Q5_K` plus one `Q8_0`, so a group-wide decision would either
/// leave the `Q8_0` `attn_r` on `gemm_batch_q8_0_fused` (the 13 ms/token
/// single-threadgroup dispatch this replaced) or hand a `Q5_K` matrix a
/// `Q8_0` kernel. Shapes are Inkling's own, at synthetic weights so no
/// GGUF download is needed: `attn_r` is `[k_dim, 512]` and 512 is exactly
/// the row count that made the old grid one threadgroup.
///
/// `rows == 2` re-checks the same group on the prefill path, where no
/// port is eligible at all.
#[test]
#[ignore = "requires a Metal device"]
#[allow(clippy::cast_precision_loss)]
fn attn_projections_picks_the_ported_kernel_per_weight() {
    let k_dim = 512usize; // 2 Q5_K super-blocks, 16 Q8_0 blocks
    let n_q = 128usize;
    let n_kv = 64usize;
    let n_r = 512usize;
    let x: Vec<f32> = (0..k_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();

    let mut metal = MetalBackend::new();
    metal.set_llamacpp_kernels(true);
    let mut expected = Vec::new();
    let mut handles = Vec::new();
    for (ty, n, seed) in [
        (inkwell_gguf::GgmlType::Q5K, n_q, 1usize),
        (inkwell_gguf::GgmlType::Q5K, n_kv, 2),
        (inkwell_gguf::GgmlType::Q5K, n_kv, 3),
        (inkwell_gguf::GgmlType::Q8_0, n_r, 4),
    ] {
        let raw = if ty == inkwell_gguf::GgmlType::Q5K {
            synthetic_q5k(n, k_dim, seed)
        } else {
            synthetic_q8_0_seeded(n, k_dim, seed)
        };
        let w_cpu = inkwell_gguf::dequantize(ty, &raw, u64::try_from(n * k_dim).expect("fits u64"))
            .expect("cpu dequant");
        expected.push(
            (0..n)
                .map(|r| {
                    w_cpu[r * k_dim..(r + 1) * k_dim]
                        .iter()
                        .zip(&x)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                })
                .collect::<Vec<f32>>(),
        );
        handles.push(
            metal
                .upload_quantized(
                    ty,
                    std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                    u64::try_from(n * k_dim).expect("fits u64"),
                )
                .expect("upload"),
        );
    }

    for rows in [1usize, 2] {
        let input: Vec<f32> = std::iter::repeat_n(x.iter().copied(), rows)
            .flatten()
            .collect();
        let got = metal
            .attn_projections(&handles, &input, rows, k_dim)
            .expect("mixed-format projection group");
        assert_eq!(got.len(), 4);
        for (i, (want, out)) in expected.iter().zip(&got).enumerate() {
            assert_eq!(out.len(), rows * want.len(), "projection {i} length");
            for r in 0..rows {
                for (j, (a, b)) in want.iter().zip(&out[r * want.len()..]).enumerate() {
                    assert!(
                        (a - b).abs() <= a.abs() * 1e-4 + 1e-2,
                        "rows {rows}, projection {i}, row {j}: {b} != CPU dequant {a}"
                    );
                }
            }
        }
    }
}

/// `qkv_with_rope`'s fused path (matmul + `RoPE` in one command
/// buffer) must match the sequential reference — `matmul_batch` then
/// CPU `apply_rope_at` on Q and K, V untouched — on real `Q5_K`
/// weights, and cost exactly one command-buffer commit.
#[test]
#[ignore = "requires the real North-Mini GGUF file and a Metal device"]
#[allow(clippy::too_many_lines)]
fn qkv_with_rope_fused_matches_sequential_reference() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();

    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    let q_tensor = gguf
        .tensor("blk.1.attn_q.weight")
        .expect("real Q5_K attn_q");
    let k_tensor = gguf
        .tensor("blk.1.attn_k.weight")
        .expect("real Q5_K attn_k");
    let v_tensor = gguf
        .tensor("blk.1.attn_v.weight")
        .expect("real Q5_K attn_v");

    let hidden_dim = 2048;
    let num_heads = 32;
    let num_kv_heads = 4;
    let head_dim = 128;
    #[allow(clippy::cast_precision_loss)]
    let hidden_state: Vec<f32> = (0..hidden_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();

    let mut metal = MetalBackend::new();
    let mut upload = |tensor: &inkwell_gguf::TensorInfo| -> DeviceHandle {
        let mut reader = File::open(&path).expect("reopen");
        let raw = inkwell_gguf::read_tensor_raw_span(&mut reader, &gguf, tensor, total_file_len)
            .expect("read raw real tensor");
        metal
            .upload_quantized(
                inkwell_gguf::GgmlType::Q5K,
                std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                tensor.element_count(),
            )
            .expect("q5k upload")
    };
    let hq = upload(q_tensor);
    let hk = upload(k_tensor);
    let hv = upload(v_tensor);

    let rope = inkwell_core::QkvRopeParams {
        start_pos: 3,
        num_heads,
        num_kv_heads,
        head_dim,
        freq_base: 10_000.0,
        style: RopeStyle::Norm,
    };

    let mut reference = metal
        .matmul_batch(&[hq, hk, hv], &hidden_state, 1, hidden_dim)
        .expect("reference matmul_batch");
    let ref_v = reference.pop().expect("3 outputs");
    let mut ref_k = reference.pop().expect("3 outputs");
    let mut ref_q = reference.pop().expect("3 outputs");
    inkwell_core::apply_rope_at(
        &mut ref_q,
        rope.start_pos,
        1,
        num_heads,
        head_dim,
        rope.freq_base,
        rope.style,
    );
    inkwell_core::apply_rope_at(
        &mut ref_k,
        rope.start_pos,
        1,
        num_kv_heads,
        head_dim,
        rope.freq_base,
        rope.style,
    );

    let commits_before = metal.gpu.commits();
    let (fused_q, fused_k, fused_v) = metal
        .qkv_with_rope(hq, hk, hv, &hidden_state, 1, hidden_dim, Some(rope))
        .expect("fused qkv_with_rope");
    let commits_after = metal.gpu.commits();

    assert_eq!(
        commits_after - commits_before,
        1,
        "fused matmul+RoPE must cost exactly ONE command-buffer commit"
    );
    for (i, (a, b)) in ref_q.iter().zip(fused_q.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-4,
            "Q mismatch at {i}: reference={a} fused={b}"
        );
    }
    for (i, (a, b)) in ref_k.iter().zip(fused_k.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-4,
            "K mismatch at {i}: reference={a} fused={b}"
        );
    }
    assert_eq!(
        fused_v, ref_v,
        "V must be untouched by RoPE and match exactly"
    );

    let (device_q, device_k, device_v) = metal
        .qkv_with_rope_device(hq, hk, hv, &hidden_state, 1, hidden_dim, Some(rope))
        .expect("device-resident qkv_with_rope");
    let resident_q = metal
        .buffers
        .get(&device_q.0)
        .expect("resident Q buffer")
        .as_slice();
    let resident_k = metal
        .buffers
        .get(&device_k.0)
        .expect("resident K buffer")
        .as_slice();
    let resident_v = metal
        .buffers
        .get(&device_v.0)
        .expect("resident V buffer")
        .as_slice();
    assert_eq!(resident_q, fused_q.as_slice(), "resident Q mismatch");
    assert_eq!(resident_k, fused_k.as_slice(), "resident K mismatch");
    assert_eq!(resident_v, fused_v.as_slice(), "resident V mismatch");

    let cache = metal
        .alloc_kv_cache_device(8, num_kv_heads * head_dim, head_dim)
        .expect("allocate fused-append cache");
    let commits_before_cached = metal.gpu.commits();
    let (cached_q, cached_k, cached_v) = metal
        .qkv_with_rope_device_cached(
            hq,
            hk,
            hv,
            &hidden_state,
            1,
            hidden_dim,
            Some(rope),
            cache,
            num_kv_heads * head_dim,
            head_dim,
        )
        .expect("fused qkv + kv append");
    let commits_after_cached = metal.gpu.commits();
    assert_eq!(
        commits_after_cached - commits_before_cached,
        1,
        "QKV+RoPE+KV append must cost exactly ONE command-buffer commit"
    );
    assert_eq!(
        metal.buffers.get(&cached_q.0).expect("cached Q").as_slice(),
        fused_q.as_slice(),
        "cached Q mismatch"
    );
    assert_eq!(
        metal.buffers.get(&cached_k.0).expect("cached K").as_slice(),
        fused_k.as_slice(),
        "cached K mismatch"
    );
    assert_eq!(
        metal.buffers.get(&cached_v.0).expect("cached V").as_slice(),
        fused_v.as_slice(),
        "cached V mismatch"
    );
    assert_eq!(metal.kv_caches.get(&cache.0).expect("cache").len, 1);
    println!("qkv_with_rope fused: matches sequential reference, 1 command-buffer commit");
}

/// The fully fused decode attention block
/// (`attention_block_device_cached`: QKV + `RoPE` + KV append + causal
/// attention + O-projection in one command buffer) must match the
/// 3-call sequential path (`qkv_with_rope_device_cached` ->
/// `causal_self_attention_int8kv_device_cached` -> `matmul_device` ->
/// `read_activation`) on real `Q5_K` attention weights. Two
/// identically seeded KV caches with 3 prior positions each, so a
/// non-zero append position is exercised, not just the first token.
#[test]
#[ignore = "requires the real North-Mini GGUF file and a Metal device"]
#[allow(clippy::too_many_lines)]
fn attention_block_device_cached_matches_sequential_reference() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();
    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    let q_tensor = gguf
        .tensor("blk.1.attn_q.weight")
        .expect("real Q5_K attn_q");
    let k_tensor = gguf
        .tensor("blk.1.attn_k.weight")
        .expect("real Q5_K attn_k");
    let v_tensor = gguf
        .tensor("blk.1.attn_v.weight")
        .expect("real Q5_K attn_v");
    let o_tensor = gguf
        .tensor("blk.1.attn_output.weight")
        .expect("real Q5_K attn_output");

    let hidden_dim = 2048;
    let num_heads = 32;
    let num_kv_heads = 4;
    let head_dim = 128;
    let kv_dim = num_kv_heads * head_dim;
    #[allow(clippy::cast_precision_loss)]
    let hidden_state: Vec<f32> = (0..hidden_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();

    let mut metal = MetalBackend::new();
    let mut upload = |tensor: &inkwell_gguf::TensorInfo| -> DeviceHandle {
        let mut reader = File::open(&path).expect("reopen");
        let raw = inkwell_gguf::read_tensor_raw_span(&mut reader, &gguf, tensor, total_file_len)
            .expect("read raw real tensor");
        metal
            .upload_quantized(
                inkwell_gguf::GgmlType::Q5K,
                std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                tensor.element_count(),
            )
            .expect("q5k upload")
    };
    let hq = upload(q_tensor);
    let hk = upload(k_tensor);
    let hv = upload(v_tensor);
    let ho = upload(o_tensor);
    let rope = inkwell_core::QkvRopeParams {
        start_pos: 3,
        num_heads,
        num_kv_heads,
        head_dim,
        freq_base: 10_000.0,
        style: RopeStyle::Norm,
    };

    // Seed 3 prior KV positions identically on two separate caches,
    // one for the sequential reference and one for the fused call.
    // Seeding goes through `qkv_with_rope_device_cached` rather than
    // the standalone `kv_cache_append_device`, which is known to
    // corrupt GPU-visible memory for later tests in the same binary.
    let seed_cache = |m: &mut MetalBackend| -> inkwell_core::KvCacheHandle {
        let cache = m
            .alloc_kv_cache_device(8, kv_dim, head_dim)
            .expect("alloc kv cache");
        for seed in 0..3u32 {
            #[allow(clippy::cast_precision_loss)]
            let seed_hidden: Vec<f32> = (0..hidden_dim)
                .map(|i| (((i + seed as usize) % 11) as f32 - 5.0) * 0.2)
                .collect();
            let (sq, sk, sv) = m
                .qkv_with_rope_device_cached(
                    hq,
                    hk,
                    hv,
                    &seed_hidden,
                    1,
                    hidden_dim,
                    None,
                    cache,
                    kv_dim,
                    head_dim,
                )
                .expect("seed qkv+append");
            m.free(sq).expect("free seed q");
            m.free(sk).expect("free seed k");
            m.free(sv).expect("free seed v");
        }
        cache
    };

    // Reference: 3-call sequential path.
    let ref_cache = seed_cache(&mut metal);
    let (rq, rk, rv) = metal
        .qkv_with_rope_device_cached(
            hq,
            hk,
            hv,
            &hidden_state,
            1,
            hidden_dim,
            Some(rope),
            ref_cache,
            kv_dim,
            head_dim,
        )
        .expect("reference qkv+rope+append");
    let context = metal
        .causal_self_attention_int8kv_device_cached(
            rq,
            ref_cache,
            1,
            4,
            3,
            num_heads,
            num_kv_heads,
            head_dim,
            None,
        )
        .expect("reference causal attention");
    let output_handle = metal
        .matmul_device(ho, context, 1, num_heads * head_dim)
        .expect("reference o-projection");
    let reference = metal
        .read_activation(output_handle)
        .expect("reference readback");
    for h in [rq, rk, rv, context, output_handle] {
        metal.free(h).expect("free reference intermediates");
    }
    // Fused: one command buffer.
    let fused_cache = seed_cache(&mut metal);
    let commits_before = metal.gpu.commits();
    let fused = metal
        .attention_block_device_cached(
            hq,
            hk,
            hv,
            ho,
            &hidden_state,
            hidden_dim,
            Some(rope),
            fused_cache,
            kv_dim,
            head_dim,
            num_heads,
            num_kv_heads,
            None,
        )
        .expect("fused attention block")
        .expect("fused path must be eligible for real Q5_K attention weights");
    let commits_after = metal.gpu.commits();

    assert_eq!(
        commits_after - commits_before,
        1,
        "QKV+RoPE+append+attention+O-proj must cost exactly ONE command-buffer commit"
    );
    assert_eq!(fused.len(), reference.len());
    for (i, (a, b)) in reference.iter().zip(&fused).enumerate() {
        assert!(
            (a - b).abs() < 1e-3,
            "fused attention block mismatch at {i}: reference={a} fused={b}"
        );
    }
    assert_eq!(
        metal
            .kv_caches
            .get(&fused_cache.0)
            .expect("fused cache")
            .len,
        4,
        "fused path must advance the cache length by exactly 1"
    );
    println!(
        "attention_block_device_cached: matches sequential reference, 1 command-buffer commit"
    );
}

/// `newBufferWithBytesNoCopy` accepts a `MAP_SHARED` file-backed
/// mapping (as llama.cpp does in production) and the resulting Metal
/// buffer reads back the file's magic bytes.
///
/// Small-file variant: passing here while the whole-file variant below
/// fails isolates the constraint to `device.maxBufferLength`, not
/// file-backed memory as such.
#[test]
#[ignore = "requires a Metal device"]
fn mmap_shared_small_file_registers_with_metal_no_copy() {
    let dir = std::env::temp_dir().join("inkwell-mmap-shared-test");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("small.bin");
    let mut payload = b"GGUF".to_vec();
    payload.extend(std::iter::repeat_n(0xA5u8, 1024 * 1024));
    std::fs::write(&path, &payload).expect("write temp file");

    let metal = MetalBackend::new();
    let mapped = inkwell_core::GpuBytes::map_readonly(&path).expect("mmap should succeed");
    println!("maxBufferLength = {}", metal.gpu.max_buffer_length());
    // SAFETY: `mapped` outlives this call.
    let buf = unsafe { metal.gpu.register_no_copy_buffer(&mapped) };
    assert_eq!(
        &buf.as_slice()[..4],
        b"GGUF",
        "registered zero-copy buffer must read back the file's magic"
    );
}

/// Whole-file zero-copy registration fails because the mapping exceeds
/// `device.maxBufferLength`. Supporting it would need llama.cpp's
/// overlapping-views split (`ggml-metal-device.m`); per-tensor windows
/// via `GpuByteSpan` are the natural fit here.
#[test]
#[ignore = "requires the real North-Mini GGUF file and a Metal device"]
fn mmap_whole_file_exceeds_max_buffer_length_and_fails() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let metal = MetalBackend::new();
    let mapped = inkwell_core::GpuBytes::map_readonly(&path).expect("mmap the North-Mini GGUF");
    assert!(
        mapped.padded_len() > metal.gpu.max_buffer_length(),
        "precondition changed: file now fits maxBufferLength — this \
         test is stale, whole-file registration may work"
    );
    let registration = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `mapped` outlives this call.
        let _ = unsafe { metal.gpu.register_no_copy_buffer(&mapped) };
    }));
    let message = registration.expect_err("whole-file registration must fail");
    let message = message
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| message.downcast_ref::<&str>().copied())
        .unwrap_or_default();
    assert!(
        message.contains("newBufferWithBytesNoCopy failed"),
        "{message}"
    );
}

/// Device-input O-projection must match the existing host-input path and
/// keep the context resident until the single output readback.
#[test]
#[ignore = "requires the real North-Mini GGUF file and a Metal device"]
fn matmul_device_o_projection_matches_host_input_path() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();
    let gguf = {
        let f = File::open(&path).expect("open North-Mini GGUF");
        GgufFile::parse(BufReader::new(f)).expect("parse North-Mini GGUF")
    };
    let tensor = gguf
        .tensor("blk.1.attn_output.weight")
        .expect("real Q5_K O projection");
    assert_eq!(tensor.ggml_type, inkwell_gguf::GgmlType::Q5K);

    let rows = 1;
    let k_dim = 32 * 128;
    #[allow(clippy::cast_precision_loss)]
    let context: Vec<f32> = (0..k_dim).map(|i| ((i % 17) as f32 - 8.0) * 0.03).collect();
    let mut metal = MetalBackend::new();
    let mut reader = File::open(&path).expect("reopen GGUF");
    let raw = inkwell_gguf::read_tensor_raw_span(&mut reader, &gguf, tensor, total_file_len)
        .expect("read O projection bytes");
    let weight = metal
        .upload_quantized(
            inkwell_gguf::GgmlType::Q5K,
            std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
            tensor.element_count(),
        )
        .expect("upload O projection");
    let context_handle = metal.upload(&context).expect("upload context");
    let host_output = metal
        .matmul(weight, &context, rows, k_dim)
        .expect("host-input O projection");
    let before = metal.gpu.commits();
    let output_handle = metal
        .matmul_device(weight, context_handle, rows, k_dim)
        .expect("device-input O projection");
    let after = metal.gpu.commits();
    assert_eq!(after - before, 1);
    let device_output = metal
        .read_activation(output_handle)
        .expect("read O projection output");
    assert_eq!(device_output.len(), host_output.len());
    for (i, (host, device)) in host_output.iter().zip(&device_output).enumerate() {
        assert!(
            (host - device).abs() < 1e-4,
            "O mismatch at {i}: {host} vs {device}"
        );
    }
}

/// The fused expert path must match separate gate/up/down matvecs plus
/// CPU `SwiGLU`. Uses real `IQ2_XXS` gate/up and `IQ3_XXS` down weights
/// rather than synthetic bytes: an arbitrary byte pattern can decode to
/// a NaN/Inf scale even when the shape is self-consistent, and a fusion
/// can pass on synthetic input while being wrong on real weights.
#[test]
#[ignore = "needs the real North-Mini GGUF file + a Metal device"]
#[allow(clippy::cast_precision_loss)]
#[allow(clippy::too_many_lines)]
fn fused_moe_experts_matches_separate_reference() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();
    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    let gate_tensor = gguf
        .tensor("blk.1.ffn_gate_exps.weight")
        .expect("real gate exps");
    let up_tensor = gguf
        .tensor("blk.1.ffn_up_exps.weight")
        .expect("real up exps");
    let down_tensor = gguf
        .tensor("blk.1.ffn_down_exps.weight")
        .expect("real down exps");
    assert_eq!(gate_tensor.ggml_type, inkwell_gguf::GgmlType::Iq2Xxs);
    assert_eq!(up_tensor.ggml_type, inkwell_gguf::GgmlType::Iq2Xxs);
    assert_eq!(down_tensor.ggml_type, inkwell_gguf::GgmlType::Iq3Xxs);

    let hidden_dim = 2048;
    let expert_ffn_dim = 768;
    // Real decode routes exactly 8 experts (top-8); testing with fewer
    // would exercise only the padding-to-8 branch.
    let expert_indices = [0usize, 5, 12, 19, 40, 63, 100, 127];

    let mut metal = MetalBackend::new();
    let mut handles = Vec::new();
    for &expert_index in &expert_indices {
        let mut upload = |tensor: &inkwell_gguf::TensorInfo, ty: inkwell_gguf::GgmlType| {
            let mut reader = File::open(&path).expect("reopen for expert read");
            let (raw, elements) = inkwell_gguf::read_expert_slice_raw(
                &mut reader,
                &gguf,
                tensor,
                expert_index,
                total_file_len,
            )
            .expect("read raw real expert slice");
            metal
                .upload_quantized(
                    ty,
                    std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                    elements,
                )
                .expect("expert upload")
        };
        let gate = upload(gate_tensor, inkwell_gguf::GgmlType::Iq2Xxs);
        let up = upload(up_tensor, inkwell_gguf::GgmlType::Iq2Xxs);
        let down = upload(down_tensor, inkwell_gguf::GgmlType::Iq3Xxs);
        handles.push((gate, up, down));
    }

    #[allow(clippy::cast_precision_loss)]
    let input: Vec<f32> = (0..hidden_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();

    let reference: Vec<Vec<f32>> = handles
        .iter()
        .map(|&(gate, up, down)| {
            let gate_out = metal.matvec(gate, &input).expect("gate reference");
            let up_out = metal.matvec(up, &input).expect("up reference");
            assert_eq!(gate_out.len(), expert_ffn_dim);
            assert_eq!(up_out.len(), expert_ffn_dim);
            let activated = inkwell_core::swiglu(&gate_out, &up_out);
            let out = metal.matvec(down, &activated).expect("down reference");
            assert_eq!(out.len(), hidden_dim);
            out
        })
        .collect();

    let before = metal.gpu.commits();
    let fused = metal
        .moe_experts_fused(&handles, &input, hidden_dim, expert_ffn_dim, hidden_dim)
        .expect("fused expert dispatch")
        .expect("real IQ2_XXS/IQ3_XXS fused expert path");
    let after = metal.gpu.commits();
    assert_eq!(
        after - before,
        1,
        "gate+up+SwiGLU+down for every expert must cost exactly ONE command-buffer commit"
    );
    for (expert, (expected, actual)) in reference.iter().zip(&fused).enumerate() {
        assert_eq!(expected.len(), actual.len());
        for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
            assert!(
                a.is_finite() && b.is_finite(),
                "expert {expert}, element {i}: non-finite (cpu={a}, fused={b})"
            );
            assert!(
                (a - b).abs() < 1e-3,
                "expert {expert}, element {i}: {a} vs {b}"
            );
        }
    }

    let weights = [0.05, 0.1, 0.15, 0.2, 0.15, 0.1, 0.1, 0.15];
    let expected_weighted: Vec<f32> = (0..hidden_dim)
        .map(|i| {
            reference
                .iter()
                .zip(weights)
                .map(|(output, weight)| output[i] * weight)
                .sum()
        })
        .collect();
    let before_weighted = metal.gpu.commits();
    let weighted = metal
        .moe_experts_fused_weighted(
            &handles,
            &weights,
            &input,
            hidden_dim,
            expert_ffn_dim,
            hidden_dim,
        )
        .expect("weighted fused expert dispatch")
        .expect("real weighted IQ2_XXS/IQ3_XXS fused expert path");
    let after_weighted = metal.gpu.commits();
    assert_eq!(
        after_weighted - before_weighted,
        1,
        "weighted expert reduction must stay in the same command buffer"
    );
    for (i, (expected, actual)) in expected_weighted.iter().zip(weighted).enumerate() {
        assert!(
            (expected - actual).abs() < 1e-3,
            "weighted output {i}: {expected} vs {actual}"
        );
    }
}

/// The UD layers are CPU-dequantized (`IQ2_S` gate/up, `IQ4_XS` down),
/// but their f32 buffers must still go through the same
/// one-command-buffer fusion as the zero-copy IQ path.
#[test]
#[ignore = "needs the real North-Mini GGUF file + a Metal device"]
#[allow(clippy::cast_precision_loss)]
#[allow(clippy::too_many_lines)]
fn fused_moe_ud_experts_matches_separate_reference() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();
    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    // Layer 24 is a UD layer: it must be CPU-dequantized before upload
    // because there is no Metal IQ2_S or IQ4_XS GEMV kernel.
    let gate_tensor = gguf
        .tensor("blk.24.ffn_gate_exps.weight")
        .expect("real UD gate exps");
    let up_tensor = gguf
        .tensor("blk.24.ffn_up_exps.weight")
        .expect("real UD up exps");
    let down_tensor = gguf
        .tensor("blk.24.ffn_down_exps.weight")
        .expect("real UD down exps");
    assert_eq!(gate_tensor.ggml_type, inkwell_gguf::GgmlType::Iq2S);
    assert_eq!(up_tensor.ggml_type, inkwell_gguf::GgmlType::Iq2S);
    assert_eq!(down_tensor.ggml_type, inkwell_gguf::GgmlType::Iq4Xs);

    let hidden_dim = 2048;
    let expert_ffn_dim = 768;
    let expert_indices = [0usize, 5, 12, 19, 40, 63, 100, 127];
    let mut metal = MetalBackend::new();
    let mut handles = Vec::new();
    for &expert_index in &expert_indices {
        let mut upload = |tensor: &inkwell_gguf::TensorInfo, ty: inkwell_gguf::GgmlType| {
            let mut reader = File::open(&path).expect("reopen for expert read");
            let (raw, elements) = inkwell_gguf::read_expert_slice_raw(
                &mut reader,
                &gguf,
                tensor,
                expert_index,
                total_file_len,
            )
            .expect("read raw real UD expert slice");
            let handle = metal
                .upload_quantized(
                    ty,
                    std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                    elements,
                )
                .expect("UD expert upload");
            // `upload_quantized` dequantizes these formats to f32 and
            // records the source format, the eligibility signal
            // `moe_experts_fused_dequantized` consumes.
            handle
        };
        handles.push((
            upload(gate_tensor, inkwell_gguf::GgmlType::Iq2S),
            upload(up_tensor, inkwell_gguf::GgmlType::Iq2S),
            upload(down_tensor, inkwell_gguf::GgmlType::Iq4Xs),
        ));
    }

    #[allow(clippy::cast_precision_loss)]
    let input: Vec<f32> = (0..hidden_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();
    let reference: Vec<Vec<f32>> = handles
        .iter()
        .map(|&(gate, up, down)| {
            let gate_out = metal.matvec(gate, &input).expect("UD gate reference");
            let up_out = metal.matvec(up, &input).expect("UD up reference");
            assert_eq!(gate_out.len(), expert_ffn_dim);
            assert_eq!(up_out.len(), expert_ffn_dim);
            let activated = inkwell_core::swiglu(&gate_out, &up_out);
            let out = metal.matvec(down, &activated).expect("UD down reference");
            assert_eq!(out.len(), hidden_dim);
            out
        })
        .collect();

    let before = metal.gpu.commits();
    let fused = metal
        .moe_experts_fused(&handles, &input, hidden_dim, expert_ffn_dim, hidden_dim)
        .expect("fused UD expert dispatch")
        .expect("real IQ2_S/IQ4_XS fused expert path");
    let after = metal.gpu.commits();
    assert_eq!(
        after - before,
        1,
        "UD gate+up+SwiGLU+down must cost exactly ONE command-buffer commit"
    );
    for (expert, (expected, actual)) in reference.iter().zip(&fused).enumerate() {
        assert_eq!(expected.len(), actual.len());
        for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
            assert!(
                a.is_finite() && b.is_finite(),
                "UD expert {expert}, element {i}: non-finite (reference={a}, fused={b})"
            );
            assert!(
                (a - b).abs() < 1e-4,
                "UD expert {expert}, element {i}: {a} vs {b}"
            );
        }
    }

    let weights = [0.05, 0.1, 0.15, 0.2, 0.15, 0.1, 0.1, 0.15];
    let expected_weighted: Vec<f32> = (0..hidden_dim)
        .map(|i| {
            reference
                .iter()
                .zip(weights)
                .map(|(output, weight)| output[i] * weight)
                .sum()
        })
        .collect();
    let before_weighted = metal.gpu.commits();
    let weighted = metal
        .moe_experts_fused_weighted(
            &handles,
            &weights,
            &input,
            hidden_dim,
            expert_ffn_dim,
            hidden_dim,
        )
        .expect("weighted UD expert dispatch")
        .expect("real weighted IQ2_S/IQ4_XS fused expert path");
    let after_weighted = metal.gpu.commits();
    assert_eq!(
        after_weighted - before_weighted,
        1,
        "weighted UD reduction must stay in the same command buffer"
    );
    for (i, (expected, actual)) in expected_weighted.iter().zip(weighted).enumerate() {
        assert!(
            (expected - actual).abs() < 1e-4,
            "weighted UD output {i}: {expected} vs {actual}"
        );
    }
}

/// Diagnostic, not a correctness check: splits the expert upload path
/// into separately timed phases — CPU allocate + memcpy
/// (`GpuBytes::from_slice`) versus Metal registration
/// (`upload_quantized` -> `newBufferWithBytesNoCopy`) — over many
/// iterations at real expert byte sizes, since a single call is too
/// fast to time reliably. Reproduces the path read-only rather than
/// touching the live one. Prints total and per-call times for each
/// phase and each expert tensor; run with `--nocapture`. Asserts
/// nothing beyond "ran without error".
#[test]
#[ignore = "diagnostic only — needs the real North-Mini GGUF file + a Metal device"]
#[allow(clippy::items_after_statements)]
fn diagnostic_upload_stage_breakdown() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();
    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };

    let cases: &[(&str, inkwell_gguf::GgmlType)] = &[
        ("blk.1.ffn_gate_exps.weight", inkwell_gguf::GgmlType::Iq2Xxs),
        ("blk.1.ffn_up_exps.weight", inkwell_gguf::GgmlType::Iq2Xxs),
        ("blk.1.ffn_down_exps.weight", inkwell_gguf::GgmlType::Iq3Xxs),
    ];
    const ITERS: usize = 200;

    for &(tensor_name, ggml_type) in cases {
        let tensor = gguf.tensor(tensor_name).expect("real expert tensor");
        assert_eq!(tensor.ggml_type, ggml_type);
        let mut reader = File::open(&path).expect("reopen");
        let (raw, _elements) =
            inkwell_gguf::read_expert_slice_raw(&mut reader, &gguf, tensor, 0, total_file_len)
                .expect("read real expert slice");

        let mut metal = MetalBackend::new();

        // Phase 1: CPU allocate + memcpy into a page-aligned buffer.
        let t0 = std::time::Instant::now();
        let mut gpu_bytes_vec = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            gpu_bytes_vec.push(std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(
                &raw,
            )));
        }
        let gpu_bytes_elapsed = t0.elapsed();

        // Phase 2: Metal registration, reusing the phase-1 buffers so
        // only the driver call is timed, not allocation.
        let t1 = std::time::Instant::now();
        let mut handles = Vec::with_capacity(ITERS);
        for gb in &gpu_bytes_vec {
            handles.push(
                metal
                    .upload_quantized(ggml_type, std::sync::Arc::clone(gb), raw.len() as u64)
                    .expect("upload_quantized"),
            );
        }
        let register_elapsed = t1.elapsed();

        for h in handles {
            metal.free(h).expect("free");
        }

        println!(
            "diagnostic_upload_stage_breakdown [{tensor_name}, {} bytes, {ITERS} iters]:\n\
             GpuBytes::from_slice (alloc+memcpy): {gpu_bytes_elapsed:?} total, {:?}/call\n\
             upload_quantized (register_no_copy_buffer + HashMap insert): {register_elapsed:?} \
             total, {:?}/call",
            raw.len(),
            gpu_bytes_elapsed / u32::try_from(ITERS).unwrap(),
            register_elapsed / u32::try_from(ITERS).unwrap(),
        );
    }
}

/// Diagnostic, not a correctness check: memory-roofline split for the
/// `MoE` gate/up kernel, the counterpart of
/// `diagnostic_q5k_projection_roofline`. Times the real kernel and a
/// do-nothing bandwidth-floor kernel over the same weights, subtracting
/// the empty-command-buffer cost from both, and prints each as
/// milliseconds and GB/s plus the real-to-floor ratio. A ratio near 1
/// means the kernel is memory-bound and further tuning cannot help;
/// a large ratio is headroom. Run with `--nocapture`.
#[test]
#[ignore = "requires the real North-Mini GGUF file and a Metal device"]
fn diagnostic_moe_gate_roofline() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();
    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    let metal = MetalBackend::new();
    let tensor = gguf
        .tensor("blk.1.ffn_gate_exps.weight")
        .expect("real gate exps");
    // One expert's slice, the shape the real kernel sees per expert.
    let mut reader = File::open(&path).expect("reopen");
    let (raw, _) =
        inkwell_gguf::read_expert_slice_raw(&mut reader, &gguf, tensor, 0, total_file_len)
            .expect("read expert slice");
    let bytes = raw.len();
    let arc = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw));
    let keep = std::sync::Arc::clone(&arc);
    // SAFETY: `keep` is leaked below so the buffer outlives every use.
    let w = unsafe { metal.gpu.register_no_copy_buffer(&arc) };
    std::mem::forget(keep);

    let k_dim = 2048usize;
    let n = 768usize;
    #[allow(clippy::cast_precision_loss)]
    let x: Vec<f32> = (0..k_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let x_buf = metal.gpu.buffer(&x);
    let y: gpu::Buffer<f32> = metal.gpu.alloc(n * 8);
    let k_buf = metal.gpu.buffer(&[u32::try_from(k_dim).unwrap()]);
    let n_buf = metal.gpu.buffer(&[u32::try_from(n).unwrap()]);
    let count_buf = metal.gpu.buffer(&[1u32]);
    let sg = simdgroups_for(&metal.gemv_iq2xxs_grouped8_simd_pipeline);
    let groups = n.div_ceil(sg * ROWS_PER_SIMDGROUP);

    const ITERS: usize = 200;
    let fixed_ms = {
        for _ in 0..10 {
            metal.gpu.run(|_| {});
        }
        let t = std::time::Instant::now();
        for _ in 0..ITERS {
            metal.gpu.run(|_| {});
        }
        t.elapsed().as_secs_f64() * 1000.0 / ITERS as f64
    };
    let time = |real: bool| -> f64 {
        let run = || {
            metal.gpu.run(|enc| {
                if real {
                    let mut bufs = vec![&*x_buf.raw];
                    for _ in 0..8 {
                        bufs.push(&*w.raw);
                    }
                    bufs.push(&*y.raw);
                    bufs.push(&*k_buf.raw);
                    bufs.push(&*n_buf.raw);
                    bufs.push(&*count_buf.raw);
                    gpu::dispatch(
                        enc,
                        &metal.gemv_iq2xxs_grouped8_simd_pipeline,
                        &bufs,
                        gpu::size(groups, 1),
                        gpu::size(sg * 32, 1),
                    );
                } else {
                    gpu::dispatch(
                        enc,
                        &metal.bandwidth_floor_iq2xxs_pipeline,
                        &[&*w.raw, &*y.raw, &*k_buf.raw, &*n_buf.raw],
                        gpu::size(groups, 1),
                        gpu::size(sg * 32, 1),
                    );
                }
            });
        };
        for _ in 0..10 {
            run();
        }
        let t = std::time::Instant::now();
        for _ in 0..ITERS {
            run();
        }
        t.elapsed().as_secs_f64() * 1000.0 / ITERS as f64
    };
    let real = (time(true) - fixed_ms).max(1e-6);
    let floor = (time(false) - fixed_ms).max(1e-6);
    #[allow(clippy::cast_precision_loss)]
    let mb = bytes as f64 / 1e6;
    println!(
        "MoE gate (1 expert, {mb:.2}MB): real {real:.3}ms ({:.1} GB/s) vs floor \
         {floor:.3}ms ({:.1} GB/s) => {:.1}x above the memory floor",
        mb / real,
        mb / floor,
        real / floor,
    );
}

/// Diagnostic, not a correctness check: drives its own
/// `ExpertGpuCache` at the real byte budget past steady state with
/// distinct synthetic keys, and prints insert cost per call in blocks
/// of 200 rather than one aggregate average. Per-call time that grows
/// with the resident count is the signature of a linear scan in
/// eviction; flat time means eviction is not the bottleneck. Run with
/// `--nocapture`; asserts nothing beyond "ran without error".
#[test]
#[ignore = "diagnostic only — needs the real North-Mini GGUF file + a Metal device"]
fn diagnostic_expert_gpu_cache_insert_breakdown() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();
    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    let tensor = gguf
        .tensor("blk.1.ffn_gate_exps.weight")
        .expect("real gate exps");
    assert_eq!(tensor.ggml_type, inkwell_gguf::GgmlType::Iq2Xxs);

    let mut reader = File::open(&path).expect("reopen");
    let (raw, _elements) =
        inkwell_gguf::read_expert_slice_raw(&mut reader, &gguf, tensor, 0, total_file_len)
            .expect("read real expert slice");
    let bytes_per_expert = raw.len();
    let elements_per_expert =
        usize::try_from(tensor.shape[0]).unwrap() * usize::try_from(tensor.shape[1]).unwrap();

    let real_budget_bytes: usize = 1024 * 1024 * 1024; // matches benchmark.rs
    let steady_state_count = real_budget_bytes / bytes_per_expert;
    let total_inserts = steady_state_count + 800; // run well past steady state

    let mut metal = MetalBackend::new();
    let mut cache = inkwell_core::ExpertGpuCache::new(real_budget_bytes);
    let checkpoints: Vec<usize> = (0..=total_inserts).step_by(200).collect();
    let mut checkpoint_times = Vec::new();
    let mut segment_start = std::time::Instant::now();

    for i in 0..total_inserts {
        let key = (format!("blk.{}.ffn_gate_exps.weight", i / 128), i % 128);
        let gpu_bytes = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw));
        cache
            .insert_bytes(
                &mut metal,
                &key,
                tensor.ggml_type,
                &gpu_bytes,
                elements_per_expert as u64,
            )
            .expect("insert_bytes");
        cache.unpin_all();

        if checkpoints.contains(&(i + 1)) {
            checkpoint_times.push((i + 1, segment_start.elapsed(), cache.resident_bytes()));
            segment_start = std::time::Instant::now();
        }
    }

    println!(
        "diagnostic_expert_gpu_cache_insert_breakdown [budget={real_budget_bytes}B, \
         {bytes_per_expert}B/expert, steady state ~{steady_state_count} resident]:"
    );
    let mut prev = 0usize;
    for (count, elapsed, resident) in &checkpoint_times {
        let segment_len = count - prev;
        let per_call = *elapsed / u32::try_from(segment_len).unwrap();
        println!(
            "  inserts [{prev:>5}..{count:>5}] (resident {resident}): {elapsed:>12?} total, {per_call:>10?}/call",
        );
        prev = *count;
    }
}

/// Diagnostic: splits attention QKV/O-projection cost into "memory" and
/// "dequant arithmetic" by running the real `Q5_K` kernel and a
/// byte-identical do-nothing kernel (`bandwidth_floor_q5k`) over the
/// SAME weights with the SAME dispatch shape.
///
/// Prints one row per projection with achieved GB/s for both kernels and
/// their ratio; a ratio near 1 means the access pattern is the ceiling, a
/// large ratio means the arithmetic is. Asserts nothing — run with
/// `--nocapture`.
#[test]
#[ignore = "requires the real North-Mini GGUF file and a Metal device"]
fn diagnostic_q5k_projection_roofline() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();
    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    let metal = MetalBackend::new();
    let load = |name: &str| -> (gpu::Buffer<u8>, usize) {
        let tensor = gguf.tensor(name).expect("real tensor");
        let mut reader = File::open(&path).expect("reopen");
        let raw = inkwell_gguf::read_tensor_raw_span(&mut reader, &gguf, tensor, total_file_len)
            .expect("read raw");
        let len = raw.len();
        let bytes = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw));
        // SAFETY: leaked on purpose — this diagnostic runs once and the
        // buffer must outlive every dispatch below.
        let arc = std::sync::Arc::clone(&bytes);
        std::mem::forget(bytes);
        let buf = unsafe { metal.gpu.register_no_copy_buffer(&arc) };
        std::mem::forget(arc);
        (buf, len)
    };

    const ITERS: usize = 100;
    // Every timed iteration commits its own command buffer, so each
    // measurement carries a fixed round-trip cost. Measure it with empty
    // commits and subtract it below, rather than assuming it away.
    let fixed_ms = {
        let dummy: gpu::Buffer<f32> = metal.gpu.alloc(1);
        for _ in 0..10 {
            metal.gpu.run(|_| {});
        }
        let t = std::time::Instant::now();
        for _ in 0..ITERS {
            metal.gpu.run(|_| {});
        }
        let e = t.elapsed().as_secs_f64() * 1000.0 / ITERS as f64;
        drop(dummy);
        e
    };
    println!("fixed command-buffer round trip: {fixed_ms:.3}ms (subtracted below)\n");
    println!(
        "{:<12} {:>7} {:>9} {:>9} {:>10} {:>10} {:>7}",
        "projection", "MB", "real ms", "floor ms", "real GB/s", "floor GB/s", "ratio"
    );
    let mut real_total = 0.0f64;
    let mut floor_total = 0.0f64;
    for (name, k_dim) in [
        ("blk.1.attn_q.weight", 2048usize),
        ("blk.1.attn_k.weight", 2048),
        ("blk.1.attn_v.weight", 2048),
        ("blk.1.attn_output.weight", 4096),
    ] {
        let (w, bytes) = load(name);
        let row_bytes = (k_dim / Q5K_QK) * Q5K_BLOCK_SIZE;
        let n = w.len / row_bytes;
        #[allow(clippy::cast_precision_loss)]
        let x: Vec<f32> = (0..k_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let x_buf = metal.gpu.buffer(&x);
        let y: gpu::Buffer<f32> = metal.gpu.alloc(n);
        let k_buf = metal.gpu.buffer(&[u32::try_from(k_dim).unwrap()]);
        let n_buf = metal.gpu.buffer(&[u32::try_from(n).unwrap()]);
        let sg = simdgroups_for(&metal.gemm_batch_q5k_simd_pipeline);
        let groups = n.div_ceil(sg);

        let time = |pipeline: &gpu::Pipeline, with_x: bool| -> f64 {
            for _ in 0..10 {
                metal.gpu.run(|enc| {
                    let bufs = if with_x {
                        vec![&*x_buf.raw, &*w.raw, &*y.raw, &*k_buf.raw, &*n_buf.raw]
                    } else {
                        vec![&*w.raw, &*y.raw, &*k_buf.raw, &*n_buf.raw]
                    };
                    gpu::dispatch(
                        enc,
                        pipeline,
                        &bufs,
                        gpu::size(groups, 1),
                        gpu::size(sg * 32, 1),
                    );
                });
            }
            let t = std::time::Instant::now();
            for _ in 0..ITERS {
                metal.gpu.run(|enc| {
                    let bufs = if with_x {
                        vec![&*x_buf.raw, &*w.raw, &*y.raw, &*k_buf.raw, &*n_buf.raw]
                    } else {
                        vec![&*w.raw, &*y.raw, &*k_buf.raw, &*n_buf.raw]
                    };
                    gpu::dispatch(
                        enc,
                        pipeline,
                        &bufs,
                        gpu::size(groups, 1),
                        gpu::size(sg * 32, 1),
                    );
                });
            }
            t.elapsed().as_secs_f64() * 1000.0 / ITERS as f64
        };

        let real = (time(&metal.gemm_batch_q5k_simd_pipeline, true) - fixed_ms).max(1e-6);
        let floor = (time(&metal.bandwidth_floor_q5k_pipeline, false) - fixed_ms).max(1e-6);
        #[allow(clippy::cast_precision_loss)]
        let mb = bytes as f64 / 1e6;
        println!(
            "{:<12} {mb:7.2} {real:9.3} {floor:9.3} {:10.1} {:10.1} {:6.1}x",
            name.trim_start_matches("blk.1.attn_"),
            mb / real,
            mb / floor,
            real / floor,
        );
        real_total += real;
        floor_total += floor;
    }
    println!(
        "\nQKV+O, fixed cost removed: real {real_total:.3}ms vs memory floor \
         {floor_total:.3}ms ({:.1}x) => the dequant ARITHMETIC is the ceiling, \
         not the access pattern: memory can deliver these bytes {:.0}x faster \
         than the kernel consumes them.",
        real_total / floor_total,
        real_total / floor_total,
    );
}

/// Diagnostic: the floor of `Gpu::run`'s `commit()` +
/// `waitUntilCompleted()` cost, measured by committing EMPTY command
/// buffers. Prints total and per-commit time; that per-commit figure is
/// the fixed overhead any dispatch-count comparison has to account for.
/// Asserts nothing — run with `--nocapture`.
#[test]
#[ignore = "diagnostic only — needs a Metal device"]
#[allow(clippy::items_after_statements)]
fn diagnostic_empty_commit_latency() {
    let metal = MetalBackend::new();
    const WARMUP: usize = 50;
    const ITERS: usize = 2000;

    for _ in 0..WARMUP {
        metal.gpu.run(|_enc| {});
    }

    let t0 = std::time::Instant::now();
    for _ in 0..ITERS {
        metal.gpu.run(|_enc| {});
    }
    let elapsed = t0.elapsed();
    let per_call = elapsed / u32::try_from(ITERS).unwrap();
    println!(
        "diagnostic_empty_commit_latency [{ITERS} empty command buffers]: \
         {elapsed:?} total, {per_call:?}/commit"
    );
}

/// Diagnostic: marginal cost of one extra dispatch inside a command
/// buffer that is already open, as opposed to
/// [`Self::diagnostic_empty_commit_latency`]'s cost of the buffer
/// itself.
///
/// Dispatches a deliberately trivial kernel (a 1-element `SwiGLU`, one
/// threadgroup of one thread) N times in one buffer and reports the
/// slope. If the slope is large, a fused block's cost is its dispatch
/// count and merging kernels is what pays; if it is small, the cost is
/// real compute inside those kernels.
///
/// Asserts nothing — run with `--nocapture`.
#[test]
#[ignore = "requires a Metal device"]
fn diagnostic_dispatch_marginal_cost() {
    let metal = MetalBackend::new();
    const WARMUP: usize = 20;
    const ITERS: usize = 300;

    let a = metal.gpu.buffer(&[1.0f32]);
    let b = metal.gpu.buffer(&[1.0f32]);
    let out = metal.gpu.buffer(&[0.0f32]);
    let n = metal.gpu.buffer(&[1u32]);

    for &count in &[0usize, 1, 2, 4, 8, 16] {
        let once = || {
            metal.gpu.run(|enc| {
                for _ in 0..count {
                    gpu::dispatch(
                        enc,
                        &metal.swiglu_pipeline,
                        &[&a.raw, &b.raw, &out.raw, &n.raw],
                        gpu::size(1, 1),
                        gpu::size(1, 1),
                    );
                }
            });
        };
        for _ in 0..WARMUP {
            once();
        }
        let t0 = std::time::Instant::now();
        for _ in 0..ITERS {
            once();
        }
        let per_call = t0.elapsed() / u32::try_from(ITERS).unwrap();
        println!("{count:3} trivial dispatches in one command buffer: {per_call:?}/commit");
    }
}

/// Diagnostic: times the fused attention block over a sweep of KV-cache
/// depths. The causal-attention kernels scale with `kv_len`, the
/// QKV/O projections do not, so a flat curve means the projections
/// dominate and a rising one means the attention kernels matter at long
/// context.
///
/// Prints mean/p50/min per depth. Absolute numbers include one
/// command-buffer round trip per call — read the RATIOS between depths,
/// not the totals. Asserts nothing — run with `--nocapture`.
#[test]
#[ignore = "requires the real North-Mini GGUF file and a Metal device"]
fn diagnostic_attention_stage_breakdown() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();
    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    let hidden_dim = 2048usize;
    let num_heads = 32usize;
    let num_kv_heads = 4usize;
    let head_dim = 128usize;
    let kv_dim = num_kv_heads * head_dim;

    let mut metal = MetalBackend::new();
    let mut upload = |name: &str| -> DeviceHandle {
        let tensor = gguf.tensor(name).expect("real attention tensor");
        let mut reader = File::open(&path).expect("reopen");
        let raw = inkwell_gguf::read_tensor_raw_span(&mut reader, &gguf, tensor, total_file_len)
            .expect("read raw");
        metal
            .upload_quantized(
                inkwell_gguf::GgmlType::Q5K,
                std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                tensor.element_count(),
            )
            .expect("q5k upload")
    };
    let q = upload("blk.1.attn_q.weight");
    let k = upload("blk.1.attn_k.weight");
    let v = upload("blk.1.attn_v.weight");
    let o = upload("blk.1.attn_output.weight");

    let cache = metal
        .alloc_kv_cache_device(4096, kv_dim, head_dim)
        .expect("alloc kv cache");
    #[allow(clippy::cast_precision_loss)]
    let input: Vec<f32> = (0..hidden_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();
    let rope = Some(inkwell_core::QkvRopeParams {
        start_pos: 0,
        num_heads,
        num_kv_heads,
        head_dim,
        freq_base: 50000.0,
        style: inkwell_core::RopeStyle::Norm,
    });

    const ITERS: usize = 200;
    let mut grown = 0usize;
    for depth in [64usize, 256, 1024, 2048] {
        while grown < depth {
            metal
                .attention_block_device_cached(
                    q,
                    k,
                    v,
                    o,
                    &input,
                    hidden_dim,
                    rope,
                    cache,
                    kv_dim,
                    head_dim,
                    num_heads,
                    num_kv_heads,
                    None,
                )
                .expect("attention")
                .expect("fused path");
            grown += 1;
        }
        // Timing runs advance the cache too, so re-read the depth after.
        let mut samples = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            let t = std::time::Instant::now();
            metal
                .attention_block_device_cached(
                    q,
                    k,
                    v,
                    o,
                    &input,
                    hidden_dim,
                    rope,
                    cache,
                    kv_dim,
                    head_dim,
                    num_heads,
                    num_kv_heads,
                    None,
                )
                .expect("attention")
                .expect("fused path");
            samples.push(t.elapsed().as_secs_f64() * 1000.0);
            grown += 1;
        }
        samples.sort_by(f64::total_cmp);
        let mean: f64 = samples.iter().sum::<f64>() / samples.len() as f64;
        println!(
            "kv_len ~{depth:5}: fused attention block mean {mean:.3}ms | p50 {:.3} | min {:.3}",
            samples[ITERS / 2],
            samples[0],
        );
    }
    metal.free_kv_cache_device(cache).expect("free kv cache");
}

/// Diagnostic: times `matmul_device`'s single-row `Q5_K` matvec at two
/// weight sizes (the minimum row count, and the real `attn_output.weight`
/// shape) to separate bandwidth-bound cost from fixed per-dispatch cost:
/// per-call time that scales with bytes means the former, roughly flat
/// means the latter.
///
/// Weight content is garbage bytes, never read back — only timing is
/// measured. Asserts nothing — run with `--nocapture`.
#[test]
#[ignore = "diagnostic only — needs a Metal device"]
#[allow(clippy::items_after_statements, clippy::cast_precision_loss)]
fn diagnostic_matvec_scaling_by_weight_size() {
    const QK: usize = 256;
    const BLOCK: usize = 176; // Q5_K
    const K_DIM: usize = 2048;
    const ROW_BYTES: usize = (K_DIM / QK) * BLOCK;
    const ITERS: usize = 500;

    for n in [8usize, 4096] {
        let mut metal = MetalBackend::new();
        let raw = vec![0u8; n * ROW_BYTES];
        let gpu_bytes = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw));
        let weight_handle = metal
            .upload_quantized(inkwell_gguf::GgmlType::Q5K, gpu_bytes, (n * K_DIM) as u64)
            .expect("upload garbage Q5_K weight");
        let input: Vec<f32> = (0..K_DIM).map(|i| (i % 7) as f32 * 0.1).collect();
        let input_handle = metal.upload(&input).expect("upload input activation");

        for _ in 0..10 {
            let out = metal
                .matmul_device(weight_handle, input_handle, 1, K_DIM)
                .expect("warm-up matmul_device");
            metal.free(out).expect("free warm-up output");
        }

        let t0 = std::time::Instant::now();
        for _ in 0..ITERS {
            let out = metal
                .matmul_device(weight_handle, input_handle, 1, K_DIM)
                .expect("matmul_device");
            metal.free(out).expect("free output");
        }
        let elapsed = t0.elapsed();
        let per_call = elapsed / u32::try_from(ITERS).unwrap();
        let bytes = n * ROW_BYTES;
        println!(
            "diagnostic_matvec_scaling_by_weight_size [N={n}, {bytes}B weight]: \
             {elapsed:?} total, {per_call:?}/call"
        );
    }
}

/// Diagnostic: isolated, repeated timing of the production fused-MoE
/// call with every expert already GPU-resident — no disk, no cache, no
/// routing — so it measures only what the GPU does per `MoE` layer.
/// End-to-end decode is too noisy (disk read time swings far more than
/// the kernel cost) to resolve changes at this scale.
///
/// Prints mean/min/p50/p90/max per layer for an ordinary
/// `IQ2_XXS`/`IQ3_XXS` layer and for the `IQ2_S`/`IQ4_XS` one, so their
/// relative cost is a number rather than a guess. Asserts nothing beyond
/// output shape — run with `--nocapture`.
#[test]
#[ignore = "requires the real North-Mini GGUF file and a Metal device"]
fn diagnostic_moe_fused_isolated_repeat() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();
    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    let hidden_dim = 2048;
    let expert_ffn_dim = 768;
    // 64 experts uploaded, 8 used per call: the loop below rotates the
    // window so consecutive iterations touch different weight memory,
    // like real routing does. A fixed set would measure a warm-cache
    // best case instead.
    let all_experts: Vec<usize> = (0..64).collect();

    // `blk.1` is an ordinary IQ2_XXS/IQ3_XXS layer; `blk.24` is the
    // IQ2_S/IQ4_XS one.
    for (layer, gate_ty, up_ty, down_ty) in [
        (
            1usize,
            inkwell_gguf::GgmlType::Iq2Xxs,
            inkwell_gguf::GgmlType::Iq2Xxs,
            inkwell_gguf::GgmlType::Iq3Xxs,
        ),
        (
            24usize,
            inkwell_gguf::GgmlType::Iq2S,
            inkwell_gguf::GgmlType::Iq2S,
            inkwell_gguf::GgmlType::Iq4Xs,
        ),
    ] {
        let gate_tensor = gguf
            .tensor(&format!("blk.{layer}.ffn_gate_exps.weight"))
            .expect("real gate exps");
        let up_tensor = gguf
            .tensor(&format!("blk.{layer}.ffn_up_exps.weight"))
            .expect("real up exps");
        let down_tensor = gguf
            .tensor(&format!("blk.{layer}.ffn_down_exps.weight"))
            .expect("real down exps");

        let mut metal = MetalBackend::new();
        let mut experts = Vec::new();
        for &expert_index in &all_experts {
            let mut upload = |tensor: &inkwell_gguf::TensorInfo, ty| {
                let mut reader = File::open(&path).expect("reopen for expert read");
                let (raw, elements) = inkwell_gguf::read_expert_slice_raw(
                    &mut reader,
                    &gguf,
                    tensor,
                    expert_index,
                    total_file_len,
                )
                .expect("read raw real expert slice");
                metal
                    .upload_quantized(
                        ty,
                        std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                        elements,
                    )
                    .expect("expert upload")
            };
            let g = upload(gate_tensor, gate_ty);
            let u = upload(up_tensor, up_ty);
            let d = upload(down_tensor, down_ty);
            experts.push((g, u, d));
        }
        #[allow(clippy::cast_precision_loss)]
        let input: Vec<f32> = (0..hidden_dim)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
            .collect();
        let weights = vec![0.125f32; 8];

        let window = |i: usize| -> Vec<(DeviceHandle, DeviceHandle, DeviceHandle)> {
            (0..8)
                .map(|j| experts[(i * 8 + j * 7) % experts.len()])
                .collect()
        };

        // Warm up (first dispatch pays pipeline/buffer-pool setup).
        for i in 0..20 {
            let batch = window(i);
            metal
                .moe_experts_fused_weighted(
                    &batch,
                    &weights,
                    &input,
                    hidden_dim,
                    expert_ffn_dim,
                    hidden_dim,
                )
                .expect("fused moe")
                .expect("layer must take the fused path");
        }

        const ITERS: usize = 200;
        let mut samples = Vec::with_capacity(ITERS);
        for i in 0..ITERS {
            let batch = window(i);
            let t = std::time::Instant::now();
            let out = metal
                .moe_experts_fused_weighted(
                    &batch,
                    &weights,
                    &input,
                    hidden_dim,
                    expert_ffn_dim,
                    hidden_dim,
                )
                .expect("fused moe")
                .expect("layer must take the fused path");
            samples.push(t.elapsed().as_secs_f64() * 1000.0);
            assert_eq!(out.len(), hidden_dim);
        }
        samples.sort_by(f64::total_cmp);
        let mean: f64 = samples.iter().sum::<f64>() / samples.len() as f64;
        println!(
            "blk.{layer} ({gate_ty:?}/{down_ty:?}) fused MoE, {ITERS} iters:                  mean {mean:.3}ms | min {:.3} | p50 {:.3} | p90 {:.3} | max {:.3}",
            samples[0],
            samples[ITERS / 2],
            samples[ITERS * 9 / 10],
            samples[ITERS - 1],
        );
    }
}

/// Diagnostic: reproduces the fused `MoE` path's stages (grouped8 gate/up,
/// `SwiGLU`, `grouped8_multix` down) as SEPARATE command buffers with a
/// forced GPU/CPU sync between each, so every stage's isolated cost is
/// visible. The real fused path shares one encoder and avoids these
/// syncs and readbacks, so these totals are not what it costs — the gap
/// between the printed stage sum and the real fused duration is what
/// sharing an encoder saves.
///
/// Prints one line per stage plus the sum. Asserts only output shape —
/// run with `--nocapture`.
#[test]
#[ignore = "diagnostic only — needs the real North-Mini GGUF file + a Metal device"]
#[allow(clippy::too_many_lines)]
fn diagnostic_moe_fused_stage_breakdown() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();
    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    let gate_tensor = gguf
        .tensor("blk.1.ffn_gate_exps.weight")
        .expect("real gate exps");
    let up_tensor = gguf
        .tensor("blk.1.ffn_up_exps.weight")
        .expect("real up exps");
    let down_tensor = gguf
        .tensor("blk.1.ffn_down_exps.weight")
        .expect("real down exps");

    let hidden_dim = 2048;
    let expert_ffn_dim = 768;
    let expert_indices = [0usize, 5, 12, 19, 40, 63, 100, 127];

    let mut metal = MetalBackend::new();
    let mut gate_weights = Vec::new();
    let mut up_weights = Vec::new();
    let mut down_weights = Vec::new();
    for &expert_index in &expert_indices {
        let mut upload = |tensor: &inkwell_gguf::TensorInfo, ty: inkwell_gguf::GgmlType| {
            let mut reader = File::open(&path).expect("reopen for expert read");
            let (raw, elements) = inkwell_gguf::read_expert_slice_raw(
                &mut reader,
                &gguf,
                tensor,
                expert_index,
                total_file_len,
            )
            .expect("read raw real expert slice");
            metal
                .upload_quantized(
                    ty,
                    std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                    elements,
                )
                .expect("expert upload")
        };
        gate_weights.push(upload(gate_tensor, inkwell_gguf::GgmlType::Iq2Xxs));
        up_weights.push(upload(up_tensor, inkwell_gguf::GgmlType::Iq2Xxs));
        down_weights.push(upload(down_tensor, inkwell_gguf::GgmlType::Iq3Xxs));
    }
    #[allow(clippy::cast_precision_loss)]
    let input: Vec<f32> = (0..hidden_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();

    let gate_bufs: Vec<&gpu::Buffer<u8>> = gate_weights
        .iter()
        .map(|&h| &metal.quantized_buffers.get(&h.0).expect("gate resident").1)
        .collect();
    let up_bufs: Vec<&gpu::Buffer<u8>> = up_weights
        .iter()
        .map(|&h| &metal.quantized_buffers.get(&h.0).expect("up resident").1)
        .collect();
    let down_bufs: Vec<&gpu::Buffer<u8>> = down_weights
        .iter()
        .map(|&h| &metal.quantized_buffers.get(&h.0).expect("down resident").1)
        .collect();

    let total_start = std::time::Instant::now();

    // Stage 1/2: gate/up grouped8, each its own command buffer. These
    // return `Vec<Vec<f32>>`, so a full GPU->host copy is included.
    let t0 = std::time::Instant::now();
    let gate_out = metal
        .matvec_grouped8_iq2xxs(&gate_bufs, &input)
        .expect("gate grouped8");
    let gate_elapsed = t0.elapsed();

    let t1 = std::time::Instant::now();
    let up_out = metal
        .matvec_grouped8_iq2xxs(&up_bufs, &input)
        .expect("up grouped8");
    let up_elapsed = t1.elapsed();

    // Stage 3a: re-upload gate/up outputs as flat device buffers — the
    // round trip the fused path's shared GPU-resident buffers avoid.
    let t2a = std::time::Instant::now();
    let flat_gate: Vec<f32> = gate_out.iter().flatten().copied().collect();
    let flat_up: Vec<f32> = up_out.iter().flatten().copied().collect();
    let gate_gpu = metal.gpu.buffer(&flat_gate);
    let up_gpu = metal.gpu.buffer(&flat_up);
    let activated_gpu: gpu::Buffer<f32> = metal.gpu.alloc(8 * expert_ffn_dim);
    let swiglu_total_buf = metal
        .gpu
        .buffer(&[u32::try_from(8 * expert_ffn_dim).unwrap()]);
    let reupload_elapsed = t2a.elapsed();

    // Stage 3b: SwiGLU on GPU, in its own command buffer, to isolate its
    // dispatch cost. Threads per threadgroup must be clamped to the
    // pipeline's own `maxTotalThreadsPerThreadgroup`: exceeding it does
    // not raise an error, it silently computes the wrong result.
    let t2b = std::time::Instant::now();
    let swiglu_threads = metal.swiglu_pipeline.maxTotalThreadsPerThreadgroup().max(1);
    let swiglu_groups = (8 * expert_ffn_dim).div_ceil(swiglu_threads);
    metal.gpu.run(|enc| {
        gpu::dispatch(
            enc,
            &metal.swiglu_pipeline,
            &[
                &gate_gpu.raw,
                &up_gpu.raw,
                &activated_gpu.raw,
                &swiglu_total_buf.raw,
            ],
            gpu::size(swiglu_groups, 1),
            gpu::size(swiglu_threads, 1),
        );
    });
    let swiglu_gpu_elapsed = t2b.elapsed();

    // Stage 3c: readback of the activations into the host
    // `Vec<Vec<f32>>` the unfused down-projection call needs.
    let t2c = std::time::Instant::now();
    let activated_flat = activated_gpu.as_slice().to_vec();
    let activated: Vec<Vec<f32>> = activated_flat
        .chunks_exact(expert_ffn_dim)
        .map(<[f32]>::to_vec)
        .collect();
    let activation_readback_elapsed = t2c.elapsed();

    // Stage 4: down grouped8_multix.
    let t3 = std::time::Instant::now();
    let activated_refs: Vec<&[f32]> = activated.iter().map(Vec::as_slice).collect();
    let down_out = metal
        .matvec_grouped8_multix_iq3xxs(&down_bufs, &activated_refs)
        .expect("down grouped8_multix");
    let down_elapsed = t3.elapsed();

    let total_elapsed = total_start.elapsed();
    let sum = gate_elapsed
        + up_elapsed
        + reupload_elapsed
        + swiglu_gpu_elapsed
        + activation_readback_elapsed
        + down_elapsed;

    println!(
        "diagnostic_moe_fused_stage_breakdown (SEPARATE command buffers per stage, forced \
         sync between each — real 8-expert IQ2/IQ3 North-Mini shape):\n\
         gate grouped8 (GPU + readback):       {gate_elapsed:?}\n\
         up grouped8 (GPU + readback):         {up_elapsed:?}\n\
         gate/up re-upload to GPU:             {reupload_elapsed:?}\n\
         SwiGLU (GPU dispatch):                {swiglu_gpu_elapsed:?}\n\
         activated readback to host:           {activation_readback_elapsed:?}\n\
         down grouped8_multix (GPU + readback): {down_elapsed:?}\n\
         sum of stages (separate buffers):      {sum:?}\n\
         total (incl. Rust-side setup):         {total_elapsed:?}\n\
         ---\n\
         compare against: real fused path (1 shared command buffer, from \
         inkwell_expert_moe_fused_duration_seconds in a real benchmark run) — the gap \
         between `sum of stages` here and that number is what's hidden/absorbed by \
         sharing one encoder (saved command-buffer commit overhead MINUS any real \
         same-encoder dependency wait)."
    );
    assert_eq!(down_out.len(), 8);
    assert_eq!(down_out[0].len(), hidden_dim);
}

/// `causal_self_attention_int8kv_device` leaves its output GPU-resident;
/// that output must match value-returning `causal_self_attention_int8kv`
/// on the same Q and K/V.
#[test]
#[ignore = "requires a Metal device"]
fn attention_device_consumes_resident_q_without_readback() {
    let mut metal = MetalBackend::new();
    let q_values = [1.0f32, 0.5, -0.25, 2.0, 0.0, -1.0, 1.5, -0.5];
    let q = metal.upload(&q_values).expect("upload q");
    let num_heads = 2;
    let num_kv_heads = 2;
    let head_dim = 4;
    let start_pos = 3;
    let kv_len = start_pos + 1;
    // The cache holds `kv_len * num_kv_heads` groups of `head_dim`
    // values, with one scale per group. Anything shorter used to be
    // read past the end of the Metal buffer, which is why this test
    // passed alone and failed after other tests had dirtied the pages.
    let kv_elements = kv_len * num_kv_heads * head_dim;
    let kv_groups = kv_len * num_kv_heads;
    #[allow(clippy::cast_possible_truncation)]
    let k: Vec<i8> = (0..kv_elements).map(|i| ((i % 7) as i8) - 3).collect();
    #[allow(clippy::cast_possible_truncation)]
    let v: Vec<i8> = (0..kv_elements).map(|i| ((i % 5) as i8) - 2).collect();
    #[allow(clippy::cast_precision_loss)]
    let scales: Vec<f32> = (0..kv_groups).map(|i| 0.25 + (i as f32) * 0.25).collect();

    let reference = metal
        .causal_self_attention_int8kv(
            &q_values,
            &k,
            &scales,
            &v,
            &scales,
            1,
            kv_len,
            start_pos,
            num_heads,
            num_kv_heads,
            head_dim,
            None,
        )
        .expect("reference attention");

    let context = metal
        .causal_self_attention_int8kv_device(
            q,
            &k,
            &scales,
            &v,
            &scales,
            1,
            kv_len,
            start_pos,
            num_heads,
            num_kv_heads,
            head_dim,
            None,
        )
        .expect("device attention");
    let output = metal
        .buffers
        .get(&context.0)
        .expect("resident attention output")
        .as_slice();

    assert_eq!(output.len(), reference.len());
    for (i, (a, b)) in reference.iter().zip(output.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-4,
            "mismatch at {i}: reference={a} device={b}"
        );
    }
}

/// GPU-resident KV-cache append must produce the same int8 values and
/// scales as `inkwell_core::LayerKvCache::append`. Appends twice
/// (`start_pos` 0 then 2) so the offset-write path is covered too.
#[test]
#[ignore = "requires a Metal device"]
fn kv_quantize_append_matches_cpu_layer_kv_cache() {
    let dim = 8;
    let head_dim = 4;
    let rows_a = [
        1.0f32, 0.5, -0.25, 2.0, 0.0, -1.0, 1.5, -0.5, 3.0, -2.0, 0.1, 0.9, -4.0, 4.0, 2.5, -1.5,
    ];
    let rows_b = [
        0.3f32, -0.7, 1.2, -1.8, 2.2, -0.4, 0.6, -0.9, 5.0, -3.5, 0.0, 0.0, -0.05, 0.05, 1.1, -1.1,
    ];

    let mut cpu_cache = inkwell_core::LayerKvCache::new();
    cpu_cache.append(&rows_a, &rows_a, 2, dim, head_dim);
    cpu_cache.append(&rows_b, &rows_b, 2, dim, head_dim);

    let mut metal = MetalBackend::new();
    let cache = metal
        .alloc_kv_cache_device(8, dim, head_dim)
        .expect("alloc kv cache");
    let a_handle = metal.upload(&rows_a).expect("upload a");
    metal
        .kv_cache_append_device(cache, a_handle, a_handle, 2, dim, head_dim)
        .expect("append a");
    let b_handle = metal.upload(&rows_b).expect("upload b");
    metal
        .kv_cache_append_device(cache, b_handle, b_handle, 2, dim, head_dim)
        .expect("append b");

    let entry = metal.kv_caches.get(&cache.0).expect("cache entry");
    assert_eq!(entry.len, 4);
    let gpu_k = entry.k.as_slice();
    let gpu_k_scales = entry.k_scales.as_slice();
    let groups_per_row = dim / head_dim;

    let cpu_k = cpu_cache.k_raw();
    let k_scale_ref = cpu_cache.k_scales();
    let cpu_v_values = cpu_cache.v_raw();
    let v_scale_ref = cpu_cache.v_scales();
    for i in 0..4 * dim {
        assert_eq!(gpu_k[i], cpu_k[i], "int8 value mismatch at {i}");
    }
    for i in 0..4 * groups_per_row {
        assert!(
            (gpu_k_scales[i] - k_scale_ref[i]).abs() < 1e-6,
            "scale mismatch at {i}: cpu={} gpu={}",
            k_scale_ref[i],
            gpu_k_scales[i]
        );
    }
    let entry = metal.kv_caches.get(&cache.0).expect("cache entry");
    for (i, &cpu_value) in cpu_v_values.iter().enumerate().take(4 * dim) {
        assert_eq!(
            entry.v.as_slice()[i],
            cpu_value,
            "V int8 value mismatch at {i}"
        );
    }
    for (i, &cpu_scale) in v_scale_ref.iter().enumerate().take(4 * groups_per_row) {
        assert!(
            (entry.v_scales.as_slice()[i] - cpu_scale).abs() < 1e-6,
            "V scale mismatch at {i}: cpu={} gpu={}",
            cpu_scale,
            entry.v_scales.as_slice()[i]
        );
    }
}

/// `causal_self_attention_int8kv_device_cached` reads K/V straight out of
/// a `GpuKvCache` with no readback; it must match
/// `causal_self_attention_int8kv` fed from an equivalent CPU
/// `LayerKvCache`. Also asserts the split-K attention phase and its
/// reduce share a single command buffer.
#[test]
#[ignore = "requires a Metal device"]
fn causal_self_attention_int8kv_device_cached_matches_reference() {
    let num_heads = 2;
    let num_kv_heads = 2;
    let head_dim = 4;
    let dim = num_kv_heads * head_dim;
    let k_rows = [
        1.0f32, 0.0, -2.0, 3.0, 0.0, 1.0, 2.0, -3.0, // row 0
        -1.0, 2.0, 0.0, 1.0, 3.0, -1.0, 1.0, 0.0, // row 1
        0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 0.25, -0.25, // row 2
        -3.0, 3.0, -0.1, 0.1, 1.0, -1.0, 4.0, -4.0, // row 3
    ];
    let v_rows = [
        2.0f32, -1.0, 0.0, 1.0, 1.0, 3.0, -2.0, 0.0, // row 0
        0.0, 1.0, 2.0, -1.0, -3.0, 0.0, 1.0, 2.0, // row 1
        -0.5, 0.5, -1.0, 1.0, 0.2, -0.2, 2.0, -2.0, // row 2
        1.0, -1.0, 0.0, 0.0, -2.0, 2.0, 0.5, -0.5, // row 3
    ];
    let q_values = [1.0f32, 0.5, -0.25, 2.0, 0.0, -1.0, 1.5, -0.5];
    let start_pos = 3;
    let kv_len = start_pos + 1;

    let mut cpu_cache = inkwell_core::LayerKvCache::new();
    cpu_cache.append(&k_rows, &v_rows, kv_len, dim, head_dim);

    let mut metal = MetalBackend::new();
    let reference = metal
        .causal_self_attention_int8kv(
            &q_values,
            cpu_cache.k_raw(),
            cpu_cache.k_scales(),
            cpu_cache.v_raw(),
            cpu_cache.v_scales(),
            1,
            kv_len,
            start_pos,
            num_heads,
            num_kv_heads,
            head_dim,
            None,
        )
        .expect("reference attention");

    let cache = metal
        .alloc_kv_cache_device(8, dim, head_dim)
        .expect("alloc kv cache");
    let k_handle = metal.upload(&k_rows).expect("upload k");
    let v_handle = metal.upload(&v_rows).expect("upload v");
    metal
        .kv_cache_append_device(cache, k_handle, v_handle, kv_len, dim, head_dim)
        .expect("append kv");
    let q = metal.upload(&q_values).expect("upload q");
    let commits_before = metal.gpu.commits();
    let context = metal
        .causal_self_attention_int8kv_device_cached(
            q,
            cache,
            1,
            kv_len,
            start_pos,
            num_heads,
            num_kv_heads,
            head_dim,
            None,
        )
        .expect("device cached attention");
    let commits_after = metal.gpu.commits();
    assert_eq!(
        commits_after - commits_before,
        1,
        "split-K attention phase and reduce must share one command buffer"
    );
    let output = metal
        .buffers
        .get(&context.0)
        .expect("resident attention output")
        .as_slice();

    assert_eq!(output.len(), reference.len());
    for (i, (a, b)) in reference.iter().zip(output.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-4,
            "mismatch at {i}: reference={a} device={b}"
        );
    }
}

/// The fused `Q2_K` path (dequantizing inside the kernel) must agree
/// with the dequantize-on-CPU-then-upload path on a real `Q2_K` expert
/// tensor. Tolerance is 1e-2 absolute: both paths dequantize the same
/// bits, so only float summation order differs.
#[test]
#[ignore = "requires the ~2.56GB OLMoE GGUF file under models/ and a Metal device"]
fn fused_q2k_matvec_matches_cpu_dequant_path() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/OLMoE-1B-7B-0125-Q2_K.gguf");
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();

    let gguf = {
        let f = File::open(&path).expect("download the OLMoE GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    let tensor = gguf
        .tensor("blk.0.ffn_gate_exps.weight")
        .expect("real Q2_K expert tensor present");
    assert_eq!(tensor.ggml_type, inkwell_gguf::GgmlType::Q2K);

    let hidden_dim = 2048;
    #[allow(clippy::cast_precision_loss)]
    let hidden_state: Vec<f32> = (0..hidden_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();

    for expert_index in [0usize, 5, 63] {
        // CPU reference: dequantize on CPU (already-validated path),
        // upload plain f32, matvec.
        let mut cpu_reader = File::open(&path).expect("reopen for cpu path");
        let dequantized = inkwell_gguf::read_and_dequantize_expert_slice(
            &mut cpu_reader,
            &gguf,
            tensor,
            expert_index,
            total_file_len,
        )
        .expect("cpu dequant real expert slice");
        let mut cpu_backend = CpuBackend::new();
        let cpu_handle = cpu_backend.upload(&dequantized).expect("cpu upload");
        let cpu_out = cpu_backend
            .matvec(cpu_handle, &hidden_state)
            .expect("cpu matvec");

        // Fused path: raw Q2_K bytes straight to the device, dequant
        // happens inside the kernel.
        let mut metal_reader = File::open(&path).expect("reopen for metal path");
        let (raw, elements) = inkwell_gguf::read_expert_slice_raw(
            &mut metal_reader,
            &gguf,
            tensor,
            expert_index,
            total_file_len,
        )
        .expect("read raw real expert slice");
        let mut metal_backend = MetalBackend::new();
        let metal_handle = metal_backend
            .upload_quantized(
                inkwell_gguf::GgmlType::Q2K,
                std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                elements,
            )
            .expect("fused q2k upload");
        let metal_out = metal_backend
            .matvec(metal_handle, &hidden_state)
            .expect("fused q2k matvec");

        assert_eq!(
            cpu_out.len(),
            metal_out.len(),
            "expert {expert_index}: length mismatch"
        );
        let max_abs_diff = cpu_out
            .iter()
            .zip(&metal_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("expert {expert_index}: max |cpu - fused_q2k| = {max_abs_diff}");
        assert!(
            max_abs_diff < 1e-2,
            "expert {expert_index}: fused Q2_K matvec diverges from CPU dequant: {max_abs_diff}"
        );
    }
}

/// The fused `Q3_K` kernel must agree with the CPU dequant path on a real
/// `Q3_K` expert tensor.
#[test]
#[ignore = "needs the real OLMoE GGUF file + a Metal device"]
fn fused_q3k_matvec_matches_cpu_dequant_path() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/OLMoE-1B-7B-0125-Q2_K.gguf");
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();

    let gguf = {
        let f = File::open(&path).expect("download the OLMoE GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    let tensor = gguf
        .tensor("blk.0.ffn_down_exps.weight")
        .expect("real Q3_K expert tensor present");
    assert_eq!(tensor.ggml_type, inkwell_gguf::GgmlType::Q3K);

    // `ffn_down_exps` projects from the FFN intermediate size back to
    // hidden_dim, so its k_dim is 1024, not the model's hidden_dim.
    let ffn_hidden_dim = 1024;
    #[allow(clippy::cast_precision_loss)]
    let hidden_state: Vec<f32> = (0..ffn_hidden_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();

    for expert_index in [0usize, 5, 63] {
        let mut cpu_reader = File::open(&path).expect("reopen for cpu path");
        let dequantized = inkwell_gguf::read_and_dequantize_expert_slice(
            &mut cpu_reader,
            &gguf,
            tensor,
            expert_index,
            total_file_len,
        )
        .expect("cpu dequant real expert slice");
        let mut cpu_backend = CpuBackend::new();
        let cpu_handle = cpu_backend.upload(&dequantized).expect("cpu upload");
        let cpu_out = cpu_backend
            .matvec(cpu_handle, &hidden_state)
            .expect("cpu matvec");

        let mut metal_reader = File::open(&path).expect("reopen for metal path");
        let (raw, elements) = inkwell_gguf::read_expert_slice_raw(
            &mut metal_reader,
            &gguf,
            tensor,
            expert_index,
            total_file_len,
        )
        .expect("read raw real expert slice");
        let mut metal_backend = MetalBackend::new();
        let metal_handle = metal_backend
            .upload_quantized(
                inkwell_gguf::GgmlType::Q3K,
                std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                elements,
            )
            .expect("fused q3k upload");
        let metal_out = metal_backend
            .matvec(metal_handle, &hidden_state)
            .expect("fused q3k matvec");

        assert_eq!(
            cpu_out.len(),
            metal_out.len(),
            "expert {expert_index}: length mismatch"
        );
        let max_abs_diff = cpu_out
            .iter()
            .zip(&metal_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("expert {expert_index}: max |cpu - fused_q3k| = {max_abs_diff}");
        assert!(
            max_abs_diff < 1e-2,
            "expert {expert_index}: fused Q3_K matvec diverges from CPU dequant: {max_abs_diff}"
        );
    }
}

/// The fused `Q5_K` kernel must agree with the CPU dequant path on a real
/// `Q5_K` attention-projection tensor.
#[test]
#[ignore = "needs the real North-Mini GGUF file + a Metal device"]
fn fused_q5k_matvec_matches_cpu_dequant_path() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();

    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    // The attention Q/K/V/output projections and the layer-0 dense FFN
    // weights ship in Q5_K; this is a property of the file, not of the
    // GGUF format.
    let tensor = gguf
        .tensor("blk.1.attn_q.weight")
        .expect("real Q5_K attention tensor present");
    assert_eq!(tensor.ggml_type, inkwell_gguf::GgmlType::Q5K);

    let hidden_dim = 2048;
    #[allow(clippy::cast_precision_loss)]
    let hidden_state: Vec<f32> = (0..hidden_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();

    let mut cpu_reader = File::open(&path).expect("reopen for cpu path");
    let dequantized =
        inkwell_gguf::read_and_dequantize_tensor(&mut cpu_reader, &gguf, tensor, total_file_len)
            .expect("cpu dequant real attn_q.weight");
    let mut cpu_backend = CpuBackend::new();
    let cpu_handle = cpu_backend.upload(&dequantized).expect("cpu upload");
    let cpu_out = cpu_backend
        .matvec(cpu_handle, &hidden_state)
        .expect("cpu matvec");

    let mut metal_reader = File::open(&path).expect("reopen for metal path");
    let raw = inkwell_gguf::read_tensor_raw_span(&mut metal_reader, &gguf, tensor, total_file_len)
        .expect("read raw real attn_q.weight");
    let mut metal_backend = MetalBackend::new();
    let metal_handle = metal_backend
        .upload_quantized(
            inkwell_gguf::GgmlType::Q5K,
            std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
            tensor.element_count(),
        )
        .expect("fused q5k upload");
    let metal_out = metal_backend
        .matvec(metal_handle, &hidden_state)
        .expect("fused q5k matvec");

    assert_eq!(
        cpu_out.len(),
        metal_out.len(),
        "attn_q output length mismatch"
    );
    let max_abs_diff = cpu_out
        .iter()
        .zip(&metal_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("attn_q.weight: max |cpu - fused_q5k| = {max_abs_diff}");
    assert!(
        max_abs_diff < 1e-2,
        "fused Q5_K matvec diverges from CPU dequant: {max_abs_diff}"
    );
}

/// The fused `Q4_K` kernel must agree with the CPU dequant path on a real
/// `Q4_K` embedding tensor.
#[test]
#[ignore = "needs the real North-Mini GGUF file + a Metal device"]
fn fused_q4k_matvec_matches_cpu_dequant_path() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();

    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    // `token_embd.weight` ships in Q4_K in this file.
    let tensor = gguf
        .tensor("token_embd.weight")
        .expect("real Q4_K token_embd tensor present");
    assert_eq!(tensor.ggml_type, inkwell_gguf::GgmlType::Q4K);

    let hidden_dim = 2048;
    #[allow(clippy::cast_precision_loss)]
    let hidden_state: Vec<f32> = (0..hidden_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();

    let mut cpu_reader = File::open(&path).expect("reopen for cpu path");
    let dequantized =
        inkwell_gguf::read_and_dequantize_tensor(&mut cpu_reader, &gguf, tensor, total_file_len)
            .expect("cpu dequant real token_embd.weight");
    let mut cpu_backend = CpuBackend::new();
    let cpu_handle = cpu_backend.upload(&dequantized).expect("cpu upload");
    let cpu_out = cpu_backend
        .matvec(cpu_handle, &hidden_state)
        .expect("cpu matvec");

    let mut metal_reader = File::open(&path).expect("reopen for metal path");
    let raw = inkwell_gguf::read_tensor_raw_span(&mut metal_reader, &gguf, tensor, total_file_len)
        .expect("read raw real token_embd.weight");
    let mut metal_backend = MetalBackend::new();
    let metal_handle = metal_backend
        .upload_quantized(
            inkwell_gguf::GgmlType::Q4K,
            std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
            tensor.element_count(),
        )
        .expect("fused q4k upload");
    let metal_out = metal_backend
        .matvec(metal_handle, &hidden_state)
        .expect("fused q4k matvec");

    assert_eq!(
        cpu_out.len(),
        metal_out.len(),
        "token_embd output length mismatch"
    );
    let max_abs_diff = cpu_out
        .iter()
        .zip(&metal_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("token_embd.weight: max |cpu - fused_q4k| = {max_abs_diff}");
    assert!(
        max_abs_diff < 1e-2,
        "fused Q4_K matvec diverges from CPU dequant: {max_abs_diff}"
    );
}

/// The fused `Q6_K` kernel must agree with the CPU dequant path on a real
/// `Q6_K` output tensor.
#[test]
#[ignore = "needs the real OLMoE GGUF file + a Metal device"]
fn fused_q6k_matvec_matches_cpu_dequant_path() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/OLMoE-1B-7B-0125-Q2_K.gguf");
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();

    let gguf = {
        let f = File::open(&path).expect("download the OLMoE GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    let tensor = gguf
        .tensor("output.weight")
        .expect("real Q6_K output.weight tensor present");
    assert_eq!(tensor.ggml_type, inkwell_gguf::GgmlType::Q6K);

    let hidden_dim = 2048;
    #[allow(clippy::cast_precision_loss)]
    let hidden_state: Vec<f32> = (0..hidden_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();

    let mut cpu_reader = File::open(&path).expect("reopen for cpu path");
    let dequantized =
        inkwell_gguf::read_and_dequantize_tensor(&mut cpu_reader, &gguf, tensor, total_file_len)
            .expect("cpu dequant real output.weight");
    let mut cpu_backend = CpuBackend::new();
    let cpu_handle = cpu_backend.upload(&dequantized).expect("cpu upload");
    let cpu_out = cpu_backend
        .matvec(cpu_handle, &hidden_state)
        .expect("cpu matvec");

    let mut metal_reader = File::open(&path).expect("reopen for metal path");
    let raw = inkwell_gguf::read_tensor_raw_span(&mut metal_reader, &gguf, tensor, total_file_len)
        .expect("read raw real output.weight");
    let mut metal_backend = MetalBackend::new();
    let metal_handle = metal_backend
        .upload_quantized(
            inkwell_gguf::GgmlType::Q6K,
            std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
            tensor.element_count(),
        )
        .expect("fused q6k upload");
    let metal_out = metal_backend
        .matvec(metal_handle, &hidden_state)
        .expect("fused q6k matvec");

    assert_eq!(cpu_out.len(), metal_out.len(), "vocab length mismatch");
    let max_abs_diff = cpu_out
        .iter()
        .zip(&metal_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("output.weight: max |cpu - fused_q6k| = {max_abs_diff}");
    assert!(
        max_abs_diff < 1e-2,
        "fused Q6_K matvec diverges from CPU dequant: {max_abs_diff}"
    );
}

/// `matvec_multi`'s indirect-command-buffer path must match separate
/// `matvec` calls bit-for-bit. Uses real `Q2_K` expert tensors so the
/// fused-kernel dequant is exercised alongside the ICB scheduling; an
/// ICB that fails to declare a resource reads stale or zero memory
/// rather than erroring, so exact equality is the only useful check.
#[test]
#[ignore = "requires the ~2.56GB OLMoE GGUF file under models/ and a Metal device"]
fn matvec_multi_matches_separate_matvec_calls() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/OLMoE-1B-7B-0125-Q2_K.gguf");
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();

    let gguf = {
        let f = File::open(&path).expect("download the OLMoE GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    let tensor = gguf
        .tensor("blk.0.ffn_gate_exps.weight")
        .expect("real Q2_K expert tensor present");
    assert_eq!(tensor.ggml_type, inkwell_gguf::GgmlType::Q2K);

    let hidden_dim = 2048;
    let expert_indices = [0usize, 5, 12, 63];
    let mut metal_backend = MetalBackend::new();
    let mut handles = Vec::new();
    let mut inputs = Vec::new();
    for (i, &expert_index) in expert_indices.iter().enumerate() {
        let mut reader = File::open(&path).expect("reopen for expert read");
        let (raw, elements) = inkwell_gguf::read_expert_slice_raw(
            &mut reader,
            &gguf,
            tensor,
            expert_index,
            total_file_len,
        )
        .expect("read raw real expert slice");
        let handle = metal_backend
            .upload_quantized(
                inkwell_gguf::GgmlType::Q2K,
                std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                elements,
            )
            .expect("fused q2k upload");
        handles.push(handle);
        #[allow(clippy::cast_precision_loss)]
        let x: Vec<f32> = (0..hidden_dim)
            .map(|k| (((k + i * 3) % 13) as f32 - 6.0) * 0.1)
            .collect();
        inputs.push(x);
    }

    let separate: Vec<Vec<f32>> = handles
        .iter()
        .zip(&inputs)
        .map(|(&h, x)| metal_backend.matvec(h, x).expect("separate matvec"))
        .collect();

    let calls: Vec<(DeviceHandle, &[f32])> = handles
        .iter()
        .zip(&inputs)
        .map(|(&h, x)| (h, x.as_slice()))
        .collect();
    let batched = metal_backend
        .matvec_multi(&calls)
        .expect("matvec_multi (ICB path)");

    assert_eq!(batched.len(), separate.len());
    for (i, (b, s)) in batched.iter().zip(&separate).enumerate() {
        assert_eq!(
            b, s,
            "expert {}: matvec_multi diverges from separate matvec calls",
            expert_indices[i]
        );
    }
    println!(
        "matvec_multi matches separate matvec calls across {} real Q2_K experts",
        expert_indices.len()
    );
}

/// The `IQ2_S` GEMV kernel must agree with `inkwell_gguf::dequantize`,
/// the CPU reference. Synthetic blocks, so no model download is needed;
/// the byte patterns exercise the aliased sign bytes (`qs[32..64]`), both
/// scale nibbles, and the 10-bit grid index built from `qs` + `qh`.
#[test]
#[ignore = "requires a Metal device"]
fn iq2s_grouped8_matches_cpu_dequant_path() {
    const BLOCK_IQ2_S_SIZE: usize = 82;
    const QK_K: usize = 256;

    let nb = 2;
    let mut raw = vec![0u8; nb * BLOCK_IQ2_S_SIZE];
    for (b, block) in raw.chunks_exact_mut(BLOCK_IQ2_S_SIZE).enumerate() {
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // fp16 1.0
        for i in 0..64 {
            block[2 + i] = ((b * 64 + i) * 41 + 13) as u8;
        }
        for i in 0..8 {
            block[66 + i] = ((b * 8 + i) * 97 + 5) as u8;
        }
        for i in 0..8 {
            block[74 + i] = ((b * 8 + i) * 23 + 9) as u8;
        }
    }
    let element_count = (nb * QK_K) as u64;
    let cpu_dequantized =
        inkwell_gguf::dequantize(inkwell_gguf::GgmlType::Iq2S, &raw, element_count)
            .expect("cpu dequant synthetic iq2_s block");

    #[allow(clippy::cast_precision_loss)]
    let x: Vec<f32> = (0..nb * QK_K)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.13)
        .collect();
    let expected: f32 = cpu_dequantized.iter().zip(&x).map(|(w, v)| w * v).sum();

    let metal = MetalBackend::new();
    let raw_bytes = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw));
    // SAFETY: `raw_bytes` outlives every use of `w` here.
    let w = unsafe { metal.gpu.register_no_copy_buffer(&raw_bytes) };
    let x_buf = metal.gpu.buffer(&x);
    let y: gpu::Buffer<f32> = metal.gpu.alloc(8);
    let k_buf = metal.gpu.buffer(&[u32::try_from(nb * QK_K).unwrap()]);
    let n_buf = metal.gpu.buffer(&[1u32]);
    let count_buf = metal.gpu.buffer(&[1u32]);
    metal.gpu.run_labeled("iq2s_test", |enc| {
        let mut bufs = vec![&*x_buf.raw];
        for _ in 0..8 {
            bufs.push(&*w.raw);
        }
        bufs.push(&*y.raw);
        bufs.push(&*k_buf.raw);
        bufs.push(&*n_buf.raw);
        bufs.push(&*count_buf.raw);
        gpu::dispatch(
            enc,
            &metal.gemv_iq2s_grouped8_pipeline,
            &bufs,
            gpu::size(1, 1),
            gpu::size(1, 1),
        );
    });
    let got = y.as_slice()[0];
    assert!(
        (got - expected).abs() <= expected.abs() * 1e-4 + 1e-3,
        "IQ2_S fused GEMV {got} != CPU dequant reference {expected}"
    );
}

/// Synthetic `Q5_K` rows: valid fp16 `d`/`dmin` plus deterministic
/// scale/high-bit/quant bytes, so every field of the 176-byte block is
/// exercised without a model download. `seed` gives two experts
/// genuinely different weights, which is what a grouped kernel binding
/// the wrong slot would hide.
fn synthetic_q5k(rows: usize, k_dim: usize, seed: usize) -> Vec<u8> {
    const BLOCK: usize = 176;
    let nb = k_dim / 256;
    let mut raw = vec![0u8; rows * nb * BLOCK];
    for (b, block) in raw.chunks_exact_mut(BLOCK).enumerate() {
        block[..2].copy_from_slice(&0x3400u16.to_le_bytes()); // fp16 0.25
        block[2..4].copy_from_slice(&0x3000u16.to_le_bytes()); // fp16 0.125
        for (i, byte) in block[4..].iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let v = ((b * BLOCK + i) * 37 + seed * 101 + 11) as u8;
            *byte = v;
        }
    }
    raw
}

/// Synthetic `Q6_K` rows, same idea as [`synthetic_q5k`]: arbitrary
/// deterministic `ql`/`qh`/`sc` bytes and a valid fp16 `d` in the last
/// two bytes of the 210-byte block.
fn synthetic_q6k(rows: usize, k_dim: usize, seed: usize) -> Vec<u8> {
    const BLOCK: usize = 210;
    let nb = k_dim / 256;
    let mut raw = vec![0u8; rows * nb * BLOCK];
    for (b, block) in raw.chunks_exact_mut(BLOCK).enumerate() {
        for (i, byte) in block[..208].iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let v = ((b * BLOCK + i) * 53 + seed * 89 + 3) as u8;
            *byte = v;
        }
        block[208..210].copy_from_slice(&0x3400u16.to_le_bytes()); // fp16 0.25
    }
    raw
}

/// Runs one `*_grouped4_simd` kernel over four expert weight tensors in a
/// single dispatch and returns the flat `[slot, row]` output.
/// `x_stride` is the kernels' gate/up-vs-down switch: 0 makes every slot
/// read the same input row, `k_dim` gives each its own.
#[allow(clippy::too_many_arguments)]
fn grouped4_gemv(
    metal: &MetalBackend,
    pipeline: &gpu::Pipeline,
    x: &[f32],
    weights: [&[u8]; 4],
    k_dim: usize,
    rows: usize,
    x_stride: usize,
    rows_per_simdgroup: usize,
) -> Vec<f32> {
    let bytes: Vec<std::sync::Arc<inkwell_core::GpuBytes>> = weights
        .iter()
        .map(|w| std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(w)))
        .collect();
    // SAFETY: every `Arc` outlives all use of the registered buffers.
    let w: Vec<gpu::Buffer<u8>> = bytes
        .iter()
        .map(|b| unsafe { metal.gpu.register_no_copy_buffer(b) })
        .collect();
    let x_buf = metal.gpu.buffer(x);
    let y: gpu::Buffer<f32> = metal.gpu.alloc(4 * rows);
    let k_buf = metal
        .gpu
        .buffer(&[u32::try_from(k_dim).expect("k_dim fits u32")]);
    let n_buf = metal
        .gpu
        .buffer(&[u32::try_from(rows).expect("rows fits u32")]);
    let count_buf = metal.gpu.buffer(&[4u32]);
    let stride_buf = metal
        .gpu
        .buffer(&[u32::try_from(x_stride).expect("x_stride fits u32")]);
    let simdgroups = simdgroups_for(pipeline);
    metal.gpu.run_labeled("grouped4_test", |enc| {
        gpu::dispatch(
            enc,
            pipeline,
            &[
                &x_buf.raw,
                &w[0].raw,
                &w[1].raw,
                &w[2].raw,
                &w[3].raw,
                &y.raw,
                &k_buf.raw,
                &n_buf.raw,
                &count_buf.raw,
                &stride_buf.raw,
            ],
            gpu::size(rows.div_ceil(simdgroups * rows_per_simdgroup), 4),
            gpu::size(simdgroups * 32, 1),
        );
    });
    y.as_slice().to_vec()
}

/// Dequantizes `packed` on the CPU and checks the grouped kernel's
/// `[slot, row]` output against a plain dot product, for *all four*
/// bound slots. Four distinct seeds, so a kernel that mixed up its
/// weight bindings — read `w1` where it wanted `w3`, or collapsed the
/// select back to two-way — produces different numbers rather than
/// accidentally-equal ones. `x_stride` picks the role under test: 0 for
/// gate/up (every slot reads `x[..k_dim]`), `k_dim` for a down
/// projection (slot `e` reads `x[e * k_dim..]`).
#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
fn check_grouped4(
    metal: &MetalBackend,
    pipeline: &gpu::Pipeline,
    ggml_type: inkwell_gguf::GgmlType,
    packed: [&[u8]; 4],
    x: &[f32],
    rows: usize,
    k_dim: usize,
    x_stride: usize,
    // Output rows each simdgroup owns: 1 for the kernels this crate grew,
    // `nr0` for the llama.cpp-derived grouped ports. Only the dispatch
    // grid depends on it; the expected values do not.
    rows_per_simdgroup: usize,
) {
    let expected: Vec<Vec<f32>> = packed
        .iter()
        .enumerate()
        .map(|(e, raw)| {
            let w = inkwell_gguf::dequantize(ggml_type, raw, (rows * k_dim) as u64)
                .expect("cpu dequant synthetic blocks");
            let x_e = &x[e * x_stride..e * x_stride + k_dim];
            (0..rows)
                .map(|n| {
                    w[n * k_dim..(n + 1) * k_dim]
                        .iter()
                        .zip(x_e)
                        .map(|(a, b)| a * b)
                        .sum()
                })
                .collect()
        })
        .collect();

    let got = grouped4_gemv(
        metal,
        pipeline,
        x,
        packed,
        k_dim,
        rows,
        x_stride,
        rows_per_simdgroup,
    );
    for (e, expected) in expected.iter().enumerate() {
        for (n, &want) in expected.iter().enumerate() {
            let have = got[e * rows + n];
            // Relative + absolute: the synthetic weights are arbitrary
            // byte patterns, so the dot products land far outside a
            // trained model's range and the simdgroup reduction's
            // summation order alone accounts for the drift.
            assert!(
                (have - want).abs() <= want.abs() * 1e-4 + 1e-2,
                "{ggml_type:?} stride {x_stride}, expert {e} row {n}: \
                 grouped {have} != CPU dequant {want}"
            );
        }
    }
}

/// The grouped `Q5_K` kernel — two shared experts' gate matrices bound to
/// one dispatch against one shared input row — must agree row-for-row
/// with `inkwell_gguf::dequantize` plus a CPU dot product. `Q5_K` is
/// gate and up in 39 of Inkling's 40 shared-expert triples and never a
/// down projection, so only the `x_stride == 0` role is covered.
#[test]
#[ignore = "requires a Metal device"]
#[allow(clippy::cast_precision_loss)]
fn q5k_grouped4_matches_cpu_dequant_path() {
    let (rows, k_dim) = (5usize, 256usize);
    // Four distinct seeds: in production these four slots are
    // `[gate_0, gate_1, up_0, up_1]`, four genuinely different matrices.
    let packed: Vec<Vec<u8>> = (0..4).map(|s| synthetic_q5k(rows, k_dim, s)).collect();
    let x: Vec<f32> = (0..k_dim).map(|i| ((i % 11) as f32 - 5.0) * 0.07).collect();

    let metal = MetalBackend::new();
    check_grouped4(
        &metal,
        &metal.gemv_q5k_grouped4_simd_pipeline,
        inkwell_gguf::GgmlType::Q5K,
        [&packed[0], &packed[1], &packed[2], &packed[3]],
        &x,
        rows,
        k_dim,
        0,
        1,
    );
}

/// `Q6_K` is the one format Inkling uses in *both* shared-expert roles —
/// down projection in the 39 `Q5_K`/`Q5_K`/`Q6_K` layers, gate and up in
/// layer 41's `Q6_K`/`Q6_K`/`Q8_0` — so both `x_stride` settings are
/// checked here. A kernel that ignored `x_stride` would pass the first
/// call and fail the second.
#[test]
#[ignore = "requires a Metal device"]
#[allow(clippy::cast_precision_loss)]
fn q6k_grouped4_matches_cpu_dequant_path_in_both_roles() {
    let (rows, k_dim) = (5usize, 256usize);
    let packed: Vec<Vec<u8>> = (0..4).map(|s| synthetic_q6k(rows, k_dim, s)).collect();
    // Long enough for the strided role at all four slots; the shared
    // role reads the head.
    let x: Vec<f32> = (0..4 * k_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
        .collect();

    let metal = MetalBackend::new();
    for x_stride in [0, k_dim] {
        check_grouped4(
            &metal,
            &metal.gemv_q6k_grouped4_simd_pipeline,
            inkwell_gguf::GgmlType::Q6K,
            [&packed[0], &packed[1], &packed[2], &packed[3]],
            &x,
            rows,
            k_dim,
            x_stride,
            1,
        );
    }
}

/// `Q8_0` is only ever the down projection (layer 41), so it is checked
/// in the strided role: each expert reads its own row out of the flat
/// `[count, k_dim]` `SwiGLU` buffer.
#[test]
#[ignore = "requires a Metal device"]
#[allow(clippy::cast_precision_loss)]
fn q8_0_grouped4_matches_cpu_dequant_path() {
    let (rows, k_dim) = (5usize, 128usize);
    let raw_a = synthetic_q8_0(rows, k_dim);
    // Same fp16 deltas, different quants: a kernel that read slot 0's
    // bytes for any other slot would still produce plausible magnitudes,
    // so each slot gets its own perturbation factor.
    let packed = [
        raw_a.clone(),
        perturb_q8_0_quants(&raw_a, 3),
        perturb_q8_0_quants(&raw_a, 5),
        perturb_q8_0_quants(&raw_a, 11),
    ];

    let x: Vec<f32> = (0..4 * k_dim)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.031)
        .collect();

    let metal = MetalBackend::new();
    check_grouped4(
        &metal,
        &metal.gemv_q8zero_grouped4_simd_pipeline,
        inkwell_gguf::GgmlType::Q8_0,
        [&packed[0], &packed[1], &packed[2], &packed[3]],
        &x,
        rows,
        k_dim,
        k_dim,
        1,
    );
}

/// `synthetic_q8_0` takes no seed; this rewrites its quants (never the
/// fp16 deltas, which must stay valid) so each slot gets genuinely
/// different `Q8_0` weights.
fn perturb_q8_0_quants(raw: &[u8], factor: u8) -> Vec<u8> {
    raw.iter()
        .enumerate()
        .map(|(i, &b)| {
            if i % 34 < 2 {
                b
            } else {
                b.wrapping_mul(factor).wrapping_add(7)
            }
        })
        .collect()
}

/// A KV cache shorter than `kv_len` describes must be refused, not
/// handed to a kernel that indexes past the end of the buffer. Before
/// this check the GPU read whatever was in the next page, so the result
/// depended on which tests had run first.
#[test]
#[ignore = "requires a Metal device"]
fn causal_attention_refuses_a_kv_cache_shorter_than_kv_len() {
    let metal = MetalBackend::new();
    let q = [1.0f32, 0.5, -0.25, 2.0, 0.0, -1.0, 1.5, -0.5];
    let (num_heads, num_kv_heads, head_dim, kv_len) = (2usize, 2usize, 4usize, 4usize);
    // Half of what `kv_len * num_kv_heads * head_dim` requires.
    let short_k = vec![1i8; kv_len * num_kv_heads * head_dim / 2];
    let short_v = short_k.clone();
    let scales = vec![0.5f32; kv_len * num_kv_heads];

    let err = metal
        .causal_self_attention_int8kv(
            &q,
            &short_k,
            &scales,
            &short_v,
            &scales,
            1,
            kv_len,
            kv_len - 1,
            num_heads,
            num_kv_heads,
            head_dim,
            None,
        )
        .expect_err("a short KV cache must be an error, not an out-of-bounds read");
    let message = err.to_string();
    assert!(
        message.contains("k_i8") && message.contains("needs"),
        "the error should name the short slice and the required length: {message}"
    );
}

/// Synthetic `Q8_0` rows: a full-range fp16 delta and every one of the
/// 256 byte patterns as a quant, so the sign reinterpretation
/// (`as_type<char>`, GGML's `int8_t qs`) is exercised at both extremes
/// rather than only on small positive values.
fn synthetic_q8_0(rows: usize, k_dim: usize) -> Vec<u8> {
    const BLOCK: usize = 34;
    let nb = k_dim / 32;
    let mut raw = vec![0u8; rows * nb * BLOCK];
    for (b, block) in raw.chunks_exact_mut(BLOCK).enumerate() {
        // Alternating fp16 deltas 0.5 / -0.25, so a wrong sign or a
        // wrong block stride shows up as a large error.
        let d: u16 = if b % 2 == 0 { 0x3800 } else { 0xb400 };
        block[..2].copy_from_slice(&d.to_le_bytes());
        for i in 0..32 {
            block[2 + i] = u8::try_from((b * 32 + i) % 256).expect("mod 256 fits u8");
        }
    }
    raw
}

/// The `Q8_0` GEMV kernel must agree with `inkwell_gguf::dequantize`
/// followed by a CPU dot product. Until K1 `Q8_0` had no fused kernel,
/// so `upload_quantized` expanded it to `f32` — 419 MB of device memory
/// for Inkling's 42 `attn_r` matrices plus one `ffn_down_shexp`.
#[test]
#[ignore = "requires a Metal device"]
fn q8_0_matvec_matches_cpu_dequant_path() {
    let k_dim = 256usize;
    let rows = 5usize;
    let raw = synthetic_q8_0(rows, k_dim);
    let cpu = inkwell_gguf::dequantize(inkwell_gguf::GgmlType::Q8_0, &raw, (rows * k_dim) as u64)
        .expect("cpu dequant synthetic q8_0 blocks");

    #[allow(clippy::cast_precision_loss)]
    let x: Vec<f32> = (0..k_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.07).collect();
    let expected: Vec<f32> = (0..rows)
        .map(|n| {
            cpu[n * k_dim..(n + 1) * k_dim]
                .iter()
                .zip(&x)
                .map(|(w, v)| w * v)
                .sum()
        })
        .collect();

    let mut metal = MetalBackend::new();
    let bytes = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw));
    let handle = metal
        .upload_quantized(inkwell_gguf::GgmlType::Q8_0, bytes, (rows * k_dim) as u64)
        .expect("upload_quantized accepts Q8_0");

    let got = metal.matvec(handle, &x).expect("Q8_0 matvec");
    assert_eq!(got.len(), rows);
    for (n, (&g, &e)) in got.iter().zip(&expected).enumerate() {
        assert!(
            (g - e).abs() <= e.abs() * 1e-5 + 1e-4,
            "row {n}: Q8_0 matvec {g} != CPU dequant reference {e}"
        );
    }

    // Registered no-copy, so the device holds the packed bytes and not
    // a 4x `f32` expansion — the whole point of the kernel.
    assert_eq!(
        metal.device_bytes(handle),
        Some(raw.len()),
        "a Q8_0 weight must occupy its packed length on the device"
    );
}

/// The batched `Q8_0` kernel must agree row-for-row with the single-row
/// one, which the test above ties to the CPU dequant.
#[test]
#[ignore = "requires a Metal device"]
fn q8_0_matmul_matches_per_row_matvec() {
    let k_dim = 128usize;
    let n = 3usize;
    let batch = 4usize;
    let raw = synthetic_q8_0(n, k_dim);

    #[allow(clippy::cast_precision_loss)]
    let input: Vec<f32> = (0..batch * k_dim)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.031)
        .collect();

    let mut metal = MetalBackend::new();
    let bytes = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw));
    let handle = metal
        .upload_quantized(inkwell_gguf::GgmlType::Q8_0, bytes, (n * k_dim) as u64)
        .expect("upload_quantized accepts Q8_0");

    let batched = metal
        .matmul(handle, &input, batch, k_dim)
        .expect("Q8_0 matmul");
    assert_eq!(batched.len(), batch * n);
    for row in 0..batch {
        let one = metal
            .matvec(handle, &input[row * k_dim..(row + 1) * k_dim])
            .expect("Q8_0 matvec");
        for (col, &g) in one.iter().enumerate() {
            let b = batched[row * n + col];
            assert!(
                (g - b).abs() <= g.abs() * 1e-6 + 1e-5,
                "row {row} col {col}: batched {b} != single-row {g}"
            );
        }
    }
}

/// An `F32` weight handed to `upload_quantized` must be registered
/// no-copy and multiplied in place, giving bit-identical results to the
/// same weights uploaded through `upload` — same kernel, same bytes.
#[test]
#[ignore = "requires a Metal device"]
fn f32_upload_quantized_is_no_copy_and_matches_plain_upload() {
    let k_dim = 64usize;
    let n = 7usize;
    #[allow(clippy::cast_precision_loss)]
    let w: Vec<f32> = (0..n * k_dim)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.019)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let x: Vec<f32> = (0..k_dim).map(|i| ((i % 7) as f32 - 3.0) * 0.11).collect();

    let mut metal = MetalBackend::new();
    let plain = metal.upload(&w).expect("plain f32 upload");
    let want = metal.matvec(plain, &x).expect("plain f32 matvec");

    let raw: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bytes = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw));
    let handle = metal
        .upload_quantized(inkwell_gguf::GgmlType::F32, bytes, (n * k_dim) as u64)
        .expect("upload_quantized accepts F32");

    let got = metal.matvec(handle, &x).expect("registered f32 matvec");
    assert_eq!(got, want, "same kernel over the same bytes must be exact");
    assert_eq!(
        metal.device_bytes(handle),
        Some(raw.len()),
        "an F32 weight must occupy exactly its own bytes, not a second copy"
    );

    // And batched, against the same plain-upload reference.
    let batch = 3usize;
    let input: Vec<f32> = (0..batch).flat_map(|_| x.clone()).collect();
    let batched = metal
        .matmul(handle, &input, batch, k_dim)
        .expect("registered f32 matmul");
    let reference = metal
        .matmul(plain, &input, batch, k_dim)
        .expect("plain f32 matmul");
    assert_eq!(batched.len(), reference.len());
    for (i, (&g, &r)) in batched.iter().zip(&reference).enumerate() {
        assert!(
            (g - r).abs() <= r.abs() * 1e-5 + 1e-5,
            "element {i}: registered {g} != plain-upload {r}"
        );
    }
}

/// `matvec` must accept every quantized format the engine can load,
/// `IQ2_S` included. It is the only format with a grouped kernel but no
/// single-row one, so the single-row path used to fail at runtime on an
/// `IQ2_S` layer (`blk.24` in North-Mini) while the grouped `MoE` path
/// worked.
#[test]
#[ignore = "requires a Metal device"]
fn matvec_accepts_iq2s_like_every_other_loadable_format() {
    const BLOCK_IQ2_S_SIZE: usize = 82;
    const QK_K: usize = 256;

    let nb = 2;
    let mut raw = vec![0u8; nb * BLOCK_IQ2_S_SIZE];
    for (b, block) in raw.chunks_exact_mut(BLOCK_IQ2_S_SIZE).enumerate() {
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // fp16 1.0
        for i in 0..64 {
            block[2 + i] = ((b * 64 + i) * 41 + 13) as u8;
        }
        for i in 0..8 {
            block[66 + i] = ((b * 8 + i) * 97 + 5) as u8;
        }
        for i in 0..8 {
            block[74 + i] = ((b * 8 + i) * 23 + 9) as u8;
        }
    }
    let cpu_dequantized =
        inkwell_gguf::dequantize(inkwell_gguf::GgmlType::Iq2S, &raw, (nb * QK_K) as u64)
            .expect("cpu dequant synthetic iq2_s block");

    #[allow(clippy::cast_precision_loss)]
    let x: Vec<f32> = (0..nb * QK_K)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.13)
        .collect();
    let expected: f32 = cpu_dequantized.iter().zip(&x).map(|(w, v)| w * v).sum();

    let mut metal = MetalBackend::new();
    let raw_bytes = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw));
    let handle = metal
        .upload_quantized(inkwell_gguf::GgmlType::Iq2S, raw_bytes, (nb * QK_K) as u64)
        .expect("upload_quantized accepts IQ2_S");

    let got = metal.matvec(handle, &x).expect("IQ2_S matvec");
    assert_eq!(got.len(), 1);
    assert!(
        (got[0] - expected).abs() <= expected.abs() * 1e-4 + 1e-3,
        "IQ2_S matvec {} != CPU dequant reference {expected}",
        got[0]
    );
}

/// The `IQ4_XS` GEMV kernel must agree with `inkwell_gguf::dequantize`.
/// Synthetic blocks with varied `qs`/scale bytes, so both nibble halves
/// and the split 6-bit scale (low nibble in `scales_l`, high 2 bits in
/// `scales_h`, biased by -32) are exercised.
#[test]
#[ignore = "requires a Metal device"]
fn iq4xs_grouped8_multix_matches_cpu_dequant_path() {
    const BLOCK_IQ4_XS_SIZE: usize = 136;
    const QK_K: usize = 256;

    let nb = 2;
    let mut raw = vec![0u8; nb * BLOCK_IQ4_XS_SIZE];
    for (b, block) in raw.chunks_exact_mut(BLOCK_IQ4_XS_SIZE).enumerate() {
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // fp16 1.0
        // scales_h + scales_l: vary so ls spans below/above the -32 bias
        block[2] = 0x1Bu8.wrapping_add(b as u8);
        block[3] = 0xE4;
        for i in 0..4 {
            block[4 + i] = ((b * 4 + i) * 53 + 7) as u8;
        }
        for i in 0..128 {
            block[8 + i] = ((b * 128 + i) * 29 + 3) as u8;
        }
    }
    let element_count = (nb * QK_K) as u64;

    let cpu_dequantized =
        inkwell_gguf::dequantize(inkwell_gguf::GgmlType::Iq4Xs, &raw, element_count)
            .expect("cpu dequant synthetic iq4_xs block");
    assert_eq!(cpu_dequantized.len(), nb * QK_K);

    #[allow(clippy::cast_precision_loss)]
    let x: Vec<f32> = (0..nb * QK_K)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();
    let expected: f32 = cpu_dequantized.iter().zip(&x).map(|(w, v)| w * v).sum();

    let metal = MetalBackend::new();
    let raw_bytes = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw));
    // SAFETY: `raw_bytes` outlives every use of `w` in this function.
    let w = unsafe { metal.gpu.register_no_copy_buffer(&raw_bytes) };
    let x_buf = metal.gpu.buffer(&x);
    let y: gpu::Buffer<f32> = metal.gpu.alloc(8);
    let k_buf = metal.gpu.buffer(&[u32::try_from(nb * QK_K).unwrap()]);
    let n_buf = metal.gpu.buffer(&[1u32]);
    let count_buf = metal.gpu.buffer(&[1u32]);
    metal.gpu.run_labeled("iq4xs_test", |enc| {
        let mut bufs = Vec::new();
        for _ in 0..8 {
            bufs.push(&*x_buf.raw);
        }
        for _ in 0..8 {
            bufs.push(&*w.raw);
        }
        bufs.push(&*y.raw);
        bufs.push(&*k_buf.raw);
        bufs.push(&*n_buf.raw);
        bufs.push(&*count_buf.raw);
        gpu::dispatch(
            enc,
            &metal.gemv_iq4xs_grouped8_multix_pipeline,
            &bufs,
            gpu::size(1, 1),
            gpu::size(1, 1),
        );
    });
    let got = y.as_slice()[0];
    assert!(
        (got - expected).abs() <= expected.abs() * 1e-4 + 1e-3,
        "IQ4_XS fused GEMV {got} != CPU dequant reference {expected}"
    );
}

/// The fused `IQ2_XXS` path must agree with the CPU dequant path. The
/// kernel carries its own copies of the `iq2xxs_grid` / `ksigns_iq2xs`
/// codebooks, so it is checked against `inkwell_gguf::dequantize` rather
/// than assumed correct. Synthetic blocks — no model download needed.
#[test]
#[ignore = "requires a Metal device"]
fn fused_iq2xxs_matvec_matches_cpu_dequant_path() {
    const BLOCK_IQ2_XXS_SIZE: usize = 66;
    const QK_K: usize = 256;

    // Two super-blocks (512 elements) with varied `qs` bytes (grid
    // indices and sign-index bits) so every sign/codebook path in the
    // kernel is exercised, not just the all-zero degenerate case.
    let nb = 2;
    let mut raw = vec![0u8; nb * BLOCK_IQ2_XXS_SIZE];
    for (b, block) in raw.chunks_exact_mut(BLOCK_IQ2_XXS_SIZE).enumerate() {
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // fp16 1.0
        let qs = &mut block[2..66];
        for (i, byte) in qs.iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let v = ((b * 64 + i) * 37 + 11) as u8; // varied, deterministic
            *byte = v;
        }
    }
    let element_count = (nb * QK_K) as u64;

    let cpu_dequantized =
        inkwell_gguf::dequantize(inkwell_gguf::GgmlType::Iq2Xxs, &raw, element_count)
            .expect("cpu dequant synthetic iq2_xxs block");
    assert_eq!(cpu_dequantized.len(), nb * QK_K);

    #[allow(clippy::cast_precision_loss)]
    let hidden_state: Vec<f32> = (0..nb * QK_K)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();

    let mut cpu_backend = CpuBackend::new();
    let cpu_handle = cpu_backend.upload(&cpu_dequantized).expect("cpu upload");
    let cpu_out = cpu_backend
        .matvec(cpu_handle, &hidden_state)
        .expect("cpu matvec");

    let mut metal_backend = MetalBackend::new();
    let metal_handle = metal_backend
        .upload_quantized(
            inkwell_gguf::GgmlType::Iq2Xxs,
            std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
            element_count,
        )
        .expect("fused iq2_xxs upload");
    let metal_out = metal_backend
        .matvec(metal_handle, &hidden_state)
        .expect("fused iq2_xxs matvec");

    assert_eq!(cpu_out.len(), metal_out.len(), "length mismatch");
    let max_abs_diff = cpu_out
        .iter()
        .zip(&metal_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("max |cpu - fused_iq2xxs| = {max_abs_diff}");
    assert!(
        max_abs_diff < 1e-2,
        "fused IQ2_XXS matvec diverges from CPU dequant: {max_abs_diff}"
    );

    // The batched form must agree too: the weight is a single row, so
    // `matmul` over the same hidden state repeated twice must produce
    // the single matvec value once per input row.
    let batch_input: Vec<f32> = hidden_state
        .iter()
        .chain(hidden_state.iter())
        .copied()
        .collect();
    let metal_batched = metal_backend
        .matmul(metal_handle, &batch_input, 2, nb * QK_K)
        .expect("fused iq2_xxs matmul");
    assert_eq!(metal_batched, vec![metal_out[0], metal_out[0]]);
}

/// The fused `IQ1_S` path must agree with the CPU dequant path. The
/// kernel carries its own copy of the 2048-entry `iq1s_grid` codebook,
/// so it is checked against `inkwell_gguf::dequantize` rather than
/// assumed correct. Synthetic blocks with varied `qs`/`qh` bytes so the
/// grid-index, scale, and sign-delta paths are all exercised, not just
/// the all-zero degenerate case. No `matmul` leg (unlike the `IQ2_XXS`
/// version of this test): `IQ1_S` has no fused `matmul` kernel, same as
/// `IQ3_XXS`/`IQ4_XS`.
#[test]
#[ignore = "requires a Metal device"]
fn fused_iq1s_matvec_matches_cpu_dequant_path() {
    const BLOCK_IQ1_S_SIZE: usize = 50;
    const QK_K: usize = 256;

    // Two super-blocks (512 elements) with varied `qs`/`qh` bytes so
    // multiple grid indices, scales, and delta signs are exercised.
    let nb = 2;
    let mut raw = vec![0u8; nb * BLOCK_IQ1_S_SIZE];
    for (b, block) in raw.chunks_exact_mut(BLOCK_IQ1_S_SIZE).enumerate() {
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // fp16 1.0
        let qs = &mut block[2..34];
        for (i, byte) in qs.iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let v = ((b * 32 + i) * 37 + 11) as u8; // varied, deterministic
            *byte = v;
        }
        let qh = &mut block[34..50];
        for (i, pair) in qh.chunks_exact_mut(2).enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let bits = (((b * 8 + i) * 6151 + 977) & 0xFFFF) as u16; // varied, deterministic
            pair.copy_from_slice(&bits.to_le_bytes());
        }
    }
    let element_count = (nb * QK_K) as u64;

    let cpu_dequantized =
        inkwell_gguf::dequantize(inkwell_gguf::GgmlType::Iq1S, &raw, element_count)
            .expect("cpu dequant synthetic iq1_s block");
    assert_eq!(cpu_dequantized.len(), nb * QK_K);

    #[allow(clippy::cast_precision_loss)]
    let hidden_state: Vec<f32> = (0..nb * QK_K)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();

    let mut cpu_backend = CpuBackend::new();
    let cpu_handle = cpu_backend.upload(&cpu_dequantized).expect("cpu upload");
    let cpu_out = cpu_backend
        .matvec(cpu_handle, &hidden_state)
        .expect("cpu matvec");

    let mut metal_backend = MetalBackend::new();
    let metal_handle = metal_backend
        .upload_quantized(
            inkwell_gguf::GgmlType::Iq1S,
            std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
            element_count,
        )
        .expect("fused iq1_s upload");
    let metal_out = metal_backend
        .matvec(metal_handle, &hidden_state)
        .expect("fused iq1_s matvec");

    assert_eq!(cpu_out.len(), metal_out.len(), "length mismatch");
    let max_abs_diff = cpu_out
        .iter()
        .zip(&metal_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("max |cpu - fused_iq1s| = {max_abs_diff}");
    assert!(
        max_abs_diff < 1e-2,
        "fused IQ1_S matvec diverges from CPU dequant: {max_abs_diff}"
    );
}

/// `matmul` on a quantized format with no *batched* kernel must still
/// work: it falls back to one fused matvec per row. Checked against the
/// matvec directly, so the fallback cannot silently reorder or drop a
/// row. Before this fallback existed the call returned
/// `"no fused matmul kernel for Iq1S"`, which made every `IQ1_S` layer
/// unusable during prefill.
#[test]
#[ignore = "requires a Metal device"]
fn quantized_matmul_falls_back_to_per_row_matvec_for_iq1s() {
    const QK_K: usize = 256;
    let (rows, k_dim, batch) = (8usize, 2 * QK_K, 3usize);
    let raw = synthetic_iq1s_raw(rows, k_dim, 5);

    #[allow(clippy::cast_precision_loss)]
    let x: Vec<f32> = (0..batch * k_dim)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
        .collect();

    let mut backend = MetalBackend::new();
    let handle = backend
        .upload_quantized(
            inkwell_gguf::GgmlType::Iq1S,
            std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
            (rows * k_dim) as u64,
        )
        .expect("iq1_s upload");

    let batched = backend
        .matmul(handle, &x, batch, k_dim)
        .expect("matmul must not refuse a format without a batched kernel");
    assert_eq!(batched.len(), batch * rows);

    for r in 0..batch {
        let single = backend
            .matvec(handle, &x[r * k_dim..(r + 1) * k_dim])
            .expect("matvec");
        assert_eq!(
            &batched[r * rows..(r + 1) * rows],
            single.as_slice(),
            "row {r} of the batched result must equal its own matvec"
        );
    }
}

/// Deterministic, varied synthetic `IQ1_S` bytes for a `rows` x `k_dim`
/// weight matrix (`seed` distinguishes different tensors/experts so no
/// two calls in a test produce identical weights). `d` is fixed to an
/// exact fp16 `1.0` so the reference stays well-conditioned; `qs`/`qh`
/// vary per row/sub-block to exercise different grid indices, scales,
/// and delta signs, same approach as
/// `fused_iq1s_matvec_matches_cpu_dequant_path`.
fn synthetic_iq1s_raw(rows: usize, k_dim: usize, seed: usize) -> Vec<u8> {
    const BLOCK: usize = 50;
    const QK_K: usize = 256;
    let nb = k_dim / QK_K;
    let mut raw = vec![0u8; rows * nb * BLOCK];
    for (r, block) in raw.chunks_exact_mut(BLOCK).enumerate() {
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // fp16 1.0
        let qs = &mut block[2..34];
        for (i, byte) in qs.iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let v = ((seed * 997 + r * 32 + i) * 37 + 11) as u8;
            *byte = v;
        }
        let qh = &mut block[34..50];
        for (i, pair) in qh.chunks_exact_mut(2).enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let bits = (((seed * 131 + r * 8 + i) * 6151 + 977) & 0xFFFF) as u16;
            pair.copy_from_slice(&bits.to_le_bytes());
        }
    }
    raw
}

/// The SIMD-cooperative `IQ1_S` grouped kernel must agree with
/// `inkwell_gguf::dequantize`, the CPU reference, for every row of every
/// bound expert. Structured like
/// `iq2s_grouped8_matches_cpu_dequant_path` but multi-row and
/// multi-expert on purpose: the simdgroup geometry (one simdgroup owning
/// `ROWS_PER_SIMDGROUP` rows, lanes reducing with `simd_sum`, the
/// per-expert buffer slot) can only go wrong across rows and experts, not
/// on a single row of a single matrix. `rows` is deliberately not a
/// multiple of `ROWS_PER_SIMDGROUP` so the tail-row break is exercised.
#[test]
#[ignore = "requires a Metal device"]
#[allow(clippy::cast_precision_loss)]
fn iq1s_grouped8_simd_matches_cpu_dequant_path() {
    let rows = 10usize;
    let k_dim = 2 * IQ1S_QK;
    let experts = 3usize;

    let expert_raws: Vec<Vec<u8>> = (0..experts)
        .map(|e| synthetic_iq1s_raw(rows, k_dim, e * 7 + 1))
        .collect();
    let x: Vec<f32> = (0..k_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();

    // CPU reference: dequantize each expert's raw bytes and dot every
    // row against `x`, exactly the arithmetic the kernel claims to do.
    let expected: Vec<f32> = expert_raws
        .iter()
        .flat_map(|raw| {
            let w =
                inkwell_gguf::dequantize(inkwell_gguf::GgmlType::Iq1S, raw, (rows * k_dim) as u64)
                    .expect("cpu dequant synthetic iq1_s rows");
            (0..rows)
                .map(|r| {
                    w[r * k_dim..(r + 1) * k_dim]
                        .iter()
                        .zip(&x)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let metal = MetalBackend::new();
    let expert_bytes: Vec<std::sync::Arc<inkwell_core::GpuBytes>> = expert_raws
        .iter()
        .map(|raw| std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(raw)))
        .collect();
    // SAFETY: `expert_bytes` outlives every use of the registered buffers.
    let ws: Vec<_> = expert_bytes
        .iter()
        .map(|raw| unsafe { metal.gpu.register_no_copy_buffer(raw) })
        .collect();
    let x_buf = metal.gpu.buffer(&x);
    let y: gpu::Buffer<f32> = metal.gpu.alloc(experts * rows);
    let k_buf = metal.gpu.buffer(&[u32::try_from(k_dim).unwrap()]);
    let n_buf = metal.gpu.buffer(&[u32::try_from(rows).unwrap()]);
    let count_buf = metal.gpu.buffer(&[u32::try_from(experts).unwrap()]);

    let pipeline = &metal.gemv_iq1s_grouped8_simd_pipeline;
    let simdgroups = simdgroups_for(pipeline);
    let groups = rows.div_ceil(simdgroups * ROWS_PER_SIMDGROUP);
    metal.gpu.run_labeled("iq1s_grouped8_simd_test", |enc| {
        let mut bufs = vec![&*x_buf.raw];
        for slot in 0..8 {
            bufs.push(&*ws[slot.min(experts - 1)].raw);
        }
        bufs.push(&*y.raw);
        bufs.push(&*k_buf.raw);
        bufs.push(&*n_buf.raw);
        bufs.push(&*count_buf.raw);
        gpu::dispatch(
            enc,
            pipeline,
            &bufs,
            gpu::size(groups, experts),
            gpu::size(simdgroups * 32, 1),
        );
    });

    let got = y.as_slice();
    assert_eq!(got.len(), expected.len());
    for (i, (a, b)) in expected.iter().zip(got).enumerate() {
        assert!(
            (a - b).abs() <= a.abs() * 1e-4 + 1e-2,
            "expert {} row {}: SIMD IQ1_S grouped GEMV {b} != CPU dequant {a}",
            i / rows,
            i % rows
        );
    }
}

/// Deterministic, varied synthetic `IQ3_XXS` bytes, same shape/purpose
/// as `synthetic_iq1s_raw` above but for the down-projection format.
fn synthetic_iq3xxs_raw(rows: usize, k_dim: usize, seed: usize) -> Vec<u8> {
    const BLOCK: usize = 98;
    const QK_K: usize = 256;
    let nb = k_dim / QK_K;
    let mut raw = vec![0u8; rows * nb * BLOCK];
    for (r, block) in raw.chunks_exact_mut(BLOCK).enumerate() {
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // fp16 1.0
        let rest = &mut block[2..98];
        for (i, byte) in rest.iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let v = ((seed * 991 + r * 96 + i) * 41 + 7) as u8;
            *byte = v;
        }
    }
    raw
}

/// Inkling-Small's dominant routed-expert shape (27 of 40 `MoE` layers):
/// gate/up `IQ1_S`, down `IQ3_XXS`. The fused `moe_experts_fused` path
/// must take the zero-copy group-bind kernel (one command-buffer
/// commit for gate+up+`SwiGLU`+down across every expert) and agree with
/// separate gate/up/down `matvec` calls plus CPU `SwiGLU` — same
/// structure as `fused_moe_experts_matches_separate_reference`, but
/// synthetic (no Inkling GGUF available yet) rather than reading a real
/// North-Mini file.
#[test]
#[ignore = "requires a Metal device"]
#[allow(clippy::cast_precision_loss)]
fn fused_moe_experts_iq1s_iq3xxs_matches_separate_reference() {
    let hidden_dim = 256;
    let expert_ffn_dim = 256;
    let expert_count = 3; // < 8, exercises the pad-to-8-slots branch too

    let mut metal = MetalBackend::new();
    let mut handles = Vec::new();
    for e in 0..expert_count {
        let gate_raw = synthetic_iq1s_raw(expert_ffn_dim, hidden_dim, e * 3);
        let up_raw = synthetic_iq1s_raw(expert_ffn_dim, hidden_dim, e * 3 + 1);
        let down_raw = synthetic_iq3xxs_raw(hidden_dim, expert_ffn_dim, e * 3 + 2);

        let gate = metal
            .upload_quantized(
                inkwell_gguf::GgmlType::Iq1S,
                std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&gate_raw)),
                (expert_ffn_dim * hidden_dim) as u64,
            )
            .expect("gate upload");
        let up = metal
            .upload_quantized(
                inkwell_gguf::GgmlType::Iq1S,
                std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&up_raw)),
                (expert_ffn_dim * hidden_dim) as u64,
            )
            .expect("up upload");
        let down = metal
            .upload_quantized(
                inkwell_gguf::GgmlType::Iq3Xxs,
                std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&down_raw)),
                (hidden_dim * expert_ffn_dim) as u64,
            )
            .expect("down upload");
        handles.push((gate, up, down));
    }

    let input: Vec<f32> = (0..hidden_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();

    let reference: Vec<Vec<f32>> = handles
        .iter()
        .map(|&(gate, up, down)| {
            let gate_out = metal.matvec(gate, &input).expect("gate reference");
            let up_out = metal.matvec(up, &input).expect("up reference");
            assert_eq!(gate_out.len(), expert_ffn_dim);
            assert_eq!(up_out.len(), expert_ffn_dim);
            let activated = inkwell_core::swiglu(&gate_out, &up_out);
            let out = metal.matvec(down, &activated).expect("down reference");
            assert_eq!(out.len(), hidden_dim);
            out
        })
        .collect();

    assert!(metal.moe_experts_fused_eligible_format(
        inkwell_gguf::GgmlType::Iq1S,
        inkwell_gguf::GgmlType::Iq1S,
        inkwell_gguf::GgmlType::Iq3Xxs,
    ));

    let before = metal.gpu.commits();
    let fused = metal
        .moe_experts_fused(&handles, &input, hidden_dim, expert_ffn_dim, hidden_dim)
        .expect("fused expert dispatch")
        .expect("IQ1_S/IQ3_XXS fused expert path");
    let after = metal.gpu.commits();
    assert_eq!(
        after - before,
        1,
        "gate+up+SwiGLU+down for every expert must cost exactly ONE command-buffer commit"
    );

    assert_eq!(reference.len(), fused.len());
    for (expert, (expected, actual)) in reference.iter().zip(&fused).enumerate() {
        assert_eq!(expected.len(), actual.len());
        for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
            assert!(
                a.is_finite() && b.is_finite(),
                "expert {expert}, element {i}: non-finite (cpu={a}, fused={b})"
            );
            // Relative + absolute tolerance, not a fixed `1e-3`: the
            // synthetic weights (arbitrary deterministic byte patterns,
            // not trained values) push dot products into the millions,
            // where float summation order alone (grouped GEMV vs
            // sequential matvec accumulate in different orders)
            // produces absolute differences an untrained model would
            // never see. Same shape of check as
            // `iq4xs_grouped8_multix_matches_cpu_dequant_path`.
            assert!(
                (a - b).abs() <= a.abs() * 1e-4 + 1e-2,
                "expert {expert}, element {i}: {a} vs {b}"
            );
        }
    }

    // Same dispatch with the llama.cpp-derived kernels opted in, which
    // for `IQ1_S` gate/up means `gemv_iq1s_llamacpp_r4_staged` and its
    // 16KB threadgroup allocation. The pipeline swap changes the
    // threadgroup's memory footprint, not just its arithmetic, so it has
    // to be exercised at the production dispatch site and not only in
    // the standalone `iq1s_llamacpp_port_matches_cpu_dequant` fixture.
    metal.set_llamacpp_kernels(true);
    let before = metal.gpu.commits();
    let ported = metal
        .moe_experts_fused(&handles, &input, hidden_dim, expert_ffn_dim, hidden_dim)
        .expect("fused expert dispatch, ported kernels")
        .expect("IQ1_S/IQ3_XXS fused expert path, ported kernels");
    assert_eq!(
        metal.gpu.commits() - before,
        1,
        "the ported kernels must not cost an extra commit"
    );
    assert_eq!(reference.len(), ported.len());
    for (expert, (expected, actual)) in reference.iter().zip(&ported).enumerate() {
        assert_eq!(expected.len(), actual.len());
        for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
            assert!(
                a.is_finite() && b.is_finite(),
                "ported, expert {expert}, element {i}: non-finite (cpu={a}, fused={b})"
            );
            assert!(
                (a - b).abs() <= a.abs() * 1e-4 + 1e-2,
                "ported, expert {expert}, element {i}: {a} vs {b}"
            );
        }
    }
}

/// Inkling-Small's shared-expert triples, 2 experts per layer across all
/// 40 `MoE` layers: `Q5_K`/`Q5_K`/`Q6_K` in 39 of them and
/// `Q6_K`/`Q6_K`/`Q8_0` in layer 41. Before this path those 2 experts
/// cost 6 command buffers per layer on the per-expert fallback.
/// `moe_experts_fused_weighted` must take the grouped kernels — one
/// commit — and match separate gate/up/down `matvec` calls plus CPU
/// `SwiGLU` and a CPU weighted sum, for both triples.
#[test]
#[ignore = "requires a Metal device"]
#[allow(clippy::cast_precision_loss)]
fn fused_moe_experts_shared_k_quant_triples_match_separate_reference() {
    for (gate_type, up_type, down_type) in [
        (
            inkwell_gguf::GgmlType::Q5K,
            inkwell_gguf::GgmlType::Q5K,
            inkwell_gguf::GgmlType::Q6K,
        ),
        (
            inkwell_gguf::GgmlType::Q6K,
            inkwell_gguf::GgmlType::Q6K,
            inkwell_gguf::GgmlType::Q8_0,
        ),
    ] {
        let hidden_dim = 256;
        let expert_ffn_dim = 256;
        let expert_weights = [0.7f32, 0.3];

        let mut metal = MetalBackend::new();
        let mut handles = Vec::new();
        for e in 0..expert_weights.len() {
            // Two roles per format and two experts per role, all with
            // distinct bytes: a kernel binding the wrong weight slot or
            // reading the wrong input row cannot pass by coincidence.
            let synth = |ggml_type, rows, k_dim, seed: usize| match ggml_type {
                inkwell_gguf::GgmlType::Q5K => synthetic_q5k(rows, k_dim, seed),
                inkwell_gguf::GgmlType::Q6K => synthetic_q6k(rows, k_dim, seed),
                _ => {
                    #[allow(clippy::cast_possible_truncation)]
                    let factor = (1 + 2 * seed) as u8;
                    perturb_q8_0_quants(&synthetic_q8_0(rows, k_dim), factor)
                }
            };
            let gate_raw = synth(gate_type, expert_ffn_dim, hidden_dim, e * 3);
            let up_raw = synth(up_type, expert_ffn_dim, hidden_dim, e * 3 + 1);
            let down_raw = synth(down_type, hidden_dim, expert_ffn_dim, e * 3 + 2);

            let gate = metal
                .upload_quantized(
                    gate_type,
                    std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&gate_raw)),
                    (expert_ffn_dim * hidden_dim) as u64,
                )
                .expect("gate upload");
            let up = metal
                .upload_quantized(
                    up_type,
                    std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&up_raw)),
                    (expert_ffn_dim * hidden_dim) as u64,
                )
                .expect("up upload");
            let down = metal
                .upload_quantized(
                    down_type,
                    std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&down_raw)),
                    (hidden_dim * expert_ffn_dim) as u64,
                )
                .expect("down upload");
            handles.push((gate, up, down));
        }

        let input: Vec<f32> = (0..hidden_dim)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
            .collect();

        assert!(metal.moe_experts_fused_eligible_format(gate_type, up_type, down_type));

        // Both expert counts the function accepts. `count == 1` is not
        // dead defensive code — it packs gate/up into the grouped4 slots
        // as `[gate_0, up_0, dup, dup]` while `count == 2` packs them as
        // `[gate_0, gate_1, up_0, up_1]`, a genuinely different slot
        // layout, and only running both exercises both.
        for count in [1usize, 2] {
            let handles = &handles[..count];
            let expert_weights = &expert_weights[..count];

            let mut reference = vec![0.0f32; hidden_dim];
            for (&(gate, up, down), &weight) in handles.iter().zip(expert_weights) {
                let gate_out = metal.matvec(gate, &input).expect("gate reference");
                let up_out = metal.matvec(up, &input).expect("up reference");
                assert_eq!(gate_out.len(), expert_ffn_dim);
                assert_eq!(up_out.len(), expert_ffn_dim);
                let activated = inkwell_core::swiglu(&gate_out, &up_out);
                let out = metal.matvec(down, &activated).expect("down reference");
                assert_eq!(out.len(), hidden_dim);
                for (dst, src) in reference.iter_mut().zip(&out) {
                    *dst += weight * src;
                }
            }

            let before = metal.gpu.commits();
            let fused = metal
                .moe_experts_fused_weighted(
                    handles,
                    expert_weights,
                    &input,
                    hidden_dim,
                    expert_ffn_dim,
                    hidden_dim,
                )
                .expect("fused shared-expert dispatch")
                .expect("shared-expert K-quant fused path");
            let after = metal.gpu.commits();
            assert_eq!(
                after - before,
                1,
                "{gate_type:?}/{up_type:?}/{down_type:?} x{count}: gate+up+SwiGLU+down+\
                 weighted sum must cost exactly ONE command-buffer commit"
            );

            assert_eq!(reference.len(), fused.len());
            for (i, (a, b)) in reference.iter().zip(&fused).enumerate() {
                assert!(
                    a.is_finite() && b.is_finite(),
                    "{gate_type:?}/{up_type:?}/{down_type:?} x{count} element {i}: \
                     non-finite (reference={a}, fused={b})"
                );
                // Same relative+absolute shape as the IQ1_S test above:
                // the synthetic weights are arbitrary byte patterns, so
                // dot products land far outside a trained model's range
                // and summation order alone accounts for the drift.
                assert!(
                    (a - b).abs() <= a.abs() * 1e-4 + 1e-2,
                    "{gate_type:?}/{up_type:?}/{down_type:?} x{count} element {i}: {a} vs {b}"
                );
            }
        }
    }
}

/// `matvec_grouped8_iq2xxs` binds 8 expert weights into ONE dispatch
/// against a shared input row (one token's normed hidden state against
/// several routed experts); its result must match 8 separate `matvec`
/// calls on real `IQ2_XXS` experts.
#[test]
#[ignore = "needs the real North-Mini GGUF file + a Metal device"]
fn matvec_grouped8_iq2xxs_matches_separate_matvec_calls() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();

    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    let tensor = gguf
        .tensor("blk.1.ffn_gate_exps.weight")
        .expect("real IQ2_XXS expert tensor present");
    assert_eq!(tensor.ggml_type, inkwell_gguf::GgmlType::Iq2Xxs);

    let hidden_dim = 2048;
    let expert_indices = [0usize, 5, 12, 63, 100, 110, 120, 127];
    #[allow(clippy::cast_precision_loss)]
    let x: Vec<f32> = (0..hidden_dim)
        .map(|k| ((k % 13) as f32 - 6.0) * 0.1)
        .collect();

    let mut metal_backend = MetalBackend::new();
    let mut handles = Vec::new();
    for &expert_index in &expert_indices {
        let mut reader = File::open(&path).expect("reopen for expert read");
        let (raw, elements) = inkwell_gguf::read_expert_slice_raw(
            &mut reader,
            &gguf,
            tensor,
            expert_index,
            total_file_len,
        )
        .expect("read raw real expert slice");
        let handle = metal_backend
            .upload_quantized(
                inkwell_gguf::GgmlType::Iq2Xxs,
                std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                elements,
            )
            .expect("fused iq2xxs upload");
        handles.push(handle);
    }

    let separate: Vec<Vec<f32>> = handles
        .iter()
        .map(|&h| metal_backend.matvec(h, &x).expect("separate matvec"))
        .collect();

    let qws: Vec<&gpu::Buffer<u8>> = handles
        .iter()
        .map(|&h| {
            &metal_backend
                .quantized_buffers
                .get(&h.0)
                .expect("handle present")
                .1
        })
        .collect();
    let grouped = metal_backend
        .matvec_grouped8_iq2xxs(&qws, &x)
        .expect("grouped8 matvec");

    assert_eq!(grouped.len(), separate.len());
    for (i, (g, s)) in grouped.iter().zip(&separate).enumerate() {
        let max_abs_diff = g
            .iter()
            .zip(s)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "expert {}: max |grouped8 - separate| = {max_abs_diff}",
            expert_indices[i]
        );
        assert!(
            max_abs_diff < 1e-2,
            "expert {}: grouped8 diverges from separate matvec: {max_abs_diff}",
            expert_indices[i]
        );
    }
}

/// The differing-inputs form: `matvec_grouped8_multix_iq2xxs`'s ONE
/// dispatch, with each of 8 real `IQ2_XXS` experts fed its own distinct
/// input row, must match 8 separate `matvec` calls. Uses
/// `ffn_gate_exps`; the down-projection is `IQ3_XXS` and is covered by
/// `matvec_grouped8_multix_iq3xxs_matches_separate_matvec_calls`.
#[test]
#[ignore = "needs the real North-Mini GGUF file + a Metal device"]
fn matvec_grouped8_multix_iq2xxs_matches_separate_matvec_calls() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();

    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    let tensor = gguf
        .tensor("blk.1.ffn_gate_exps.weight")
        .expect("real IQ2_XXS expert tensor present");
    assert_eq!(tensor.ggml_type, inkwell_gguf::GgmlType::Iq2Xxs);

    let hidden_dim = 2048;
    let expert_indices = [0usize, 5, 12, 63, 100, 110, 120, 127];

    let mut metal_backend = MetalBackend::new();
    let mut handles = Vec::new();
    let mut inputs: Vec<Vec<f32>> = Vec::new();
    for (i, &expert_index) in expert_indices.iter().enumerate() {
        let mut reader = File::open(&path).expect("reopen for expert read");
        let (raw, elements) = inkwell_gguf::read_expert_slice_raw(
            &mut reader,
            &gguf,
            tensor,
            expert_index,
            total_file_len,
        )
        .expect("read raw real expert slice");
        let handle = metal_backend
            .upload_quantized(
                inkwell_gguf::GgmlType::Iq2Xxs,
                std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                elements,
            )
            .expect("fused iq2xxs upload");
        handles.push(handle);
        // Distinct per expert, standing in for that expert's own
        // SwiGLU output.
        #[allow(clippy::cast_precision_loss)]
        let x: Vec<f32> = (0..hidden_dim)
            .map(|k| (((k + i * 7) % 13) as f32 - 6.0) * 0.1)
            .collect();
        inputs.push(x);
    }

    let separate: Vec<Vec<f32>> = handles
        .iter()
        .zip(&inputs)
        .map(|(&h, x)| metal_backend.matvec(h, x).expect("separate matvec"))
        .collect();

    let qws: Vec<&gpu::Buffer<u8>> = handles
        .iter()
        .map(|&h| {
            &metal_backend
                .quantized_buffers
                .get(&h.0)
                .expect("handle present")
                .1
        })
        .collect();
    let input_slices: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
    let grouped = metal_backend
        .matvec_grouped8_multix_iq2xxs(&qws, &input_slices)
        .expect("grouped8 multix matvec");

    assert_eq!(grouped.len(), separate.len());
    for (i, (g, s)) in grouped.iter().zip(&separate).enumerate() {
        let max_abs_diff = g
            .iter()
            .zip(s)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "expert {}: max |grouped8_multix - separate| = {max_abs_diff}",
            expert_indices[i]
        );
        assert!(
            max_abs_diff < 1e-2,
            "expert {}: grouped8_multix diverges from separate matvec: {max_abs_diff}",
            expert_indices[i]
        );
    }
}

/// The real down-projection shape: `ffn_down_exps` is `IQ3_XXS`, and each
/// routed expert consumes its own `SwiGLU` output.
/// `matvec_grouped8_multix_iq3xxs`'s ONE dispatch must match 8 separate
/// `matvec` calls on real `IQ3_XXS` experts.
#[test]
#[ignore = "needs the real North-Mini GGUF file + a Metal device"]
fn matvec_grouped8_multix_iq3xxs_matches_separate_matvec_calls() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();

    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    let tensor = gguf
        .tensor("blk.1.ffn_down_exps.weight")
        .expect("real IQ3_XXS expert tensor present");
    assert_eq!(tensor.ggml_type, inkwell_gguf::GgmlType::Iq3Xxs);

    let hidden_dim = 2048;
    let expert_indices = [0usize, 5, 12, 63, 100, 110, 120, 127];

    let mut metal_backend = MetalBackend::new();
    let mut handles = Vec::new();
    let mut inputs: Vec<Vec<f32>> = Vec::new();
    for (i, &expert_index) in expert_indices.iter().enumerate() {
        let mut reader = File::open(&path).expect("reopen for expert read");
        let (raw, elements) = inkwell_gguf::read_expert_slice_raw(
            &mut reader,
            &gguf,
            tensor,
            expert_index,
            total_file_len,
        )
        .expect("read raw real expert slice");
        let handle = metal_backend
            .upload_quantized(
                inkwell_gguf::GgmlType::Iq3Xxs,
                std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                elements,
            )
            .expect("fused iq3xxs upload");
        handles.push(handle);
        // Distinct per expert, standing in for that expert's own
        // SwiGLU output.
        #[allow(clippy::cast_precision_loss)]
        let x: Vec<f32> = (0..hidden_dim)
            .map(|k| (((k + i * 7) % 13) as f32 - 6.0) * 0.1)
            .collect();
        inputs.push(x);
    }

    let separate: Vec<Vec<f32>> = handles
        .iter()
        .zip(&inputs)
        .map(|(&h, x)| metal_backend.matvec(h, x).expect("separate matvec"))
        .collect();

    let qws: Vec<&gpu::Buffer<u8>> = handles
        .iter()
        .map(|&h| {
            &metal_backend
                .quantized_buffers
                .get(&h.0)
                .expect("handle present")
                .1
        })
        .collect();
    let input_slices: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
    let grouped = metal_backend
        .matvec_grouped8_multix_iq3xxs(&qws, &input_slices)
        .expect("grouped8 multix matvec");

    assert_eq!(grouped.len(), separate.len());
    for (i, (g, s)) in grouped.iter().zip(&separate).enumerate() {
        let max_abs_diff = g
            .iter()
            .zip(s)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "expert {}: max |grouped8_multix - separate| = {max_abs_diff}",
            expert_indices[i]
        );
        assert!(
            max_abs_diff < 1e-2,
            "expert {}: grouped8_multix diverges from separate matvec: {max_abs_diff}",
            expert_indices[i]
        );
    }
}

/// `matvec_multi` over real `IQ3_XXS` down-projection handles must match
/// separate `matvec` calls and must route through
/// `matvec_grouped8_multix_iq3xxs`. Routing is checked indirectly:
/// `expert_icb_cache_len()` must not grow, since `IQ3_XXS` has no ICB
/// pipeline. Nine calls, one more than the 8-slot chunk size, so
/// chunking is exercised.
#[test]
#[ignore = "needs the real North-Mini GGUF file + a Metal device"]
fn matvec_multi_uses_multix_group_bind_for_real_iq3xxs_down_projection() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();

    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    let tensor = gguf
        .tensor("blk.1.ffn_down_exps.weight")
        .expect("real IQ3_XXS expert tensor present");
    assert_eq!(tensor.ggml_type, inkwell_gguf::GgmlType::Iq3Xxs);

    let hidden_dim = 2048;
    let expert_indices = [0usize, 5, 12, 24, 40, 63, 100, 110, 127]; // 9, > 8-slot chunk

    let mut metal_backend = MetalBackend::new();
    let mut handles = Vec::new();
    let mut inputs: Vec<Vec<f32>> = Vec::new();
    for (i, &expert_index) in expert_indices.iter().enumerate() {
        let mut reader = File::open(&path).expect("reopen for expert read");
        let (raw, elements) = inkwell_gguf::read_expert_slice_raw(
            &mut reader,
            &gguf,
            tensor,
            expert_index,
            total_file_len,
        )
        .expect("read raw real expert slice");
        let handle = metal_backend
            .upload_quantized(
                inkwell_gguf::GgmlType::Iq3Xxs,
                std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                elements,
            )
            .expect("fused iq3xxs upload");
        handles.push(handle);
        #[allow(clippy::cast_precision_loss)]
        let x: Vec<f32> = (0..hidden_dim)
            .map(|k| (((k + i * 7) % 13) as f32 - 6.0) * 0.1)
            .collect();
        inputs.push(x);
    }

    let separate: Vec<Vec<f32>> = handles
        .iter()
        .zip(&inputs)
        .map(|(&h, x)| metal_backend.matvec(h, x).expect("separate matvec"))
        .collect();

    let icb_entries_before = metal_backend.expert_icb_cache_len();
    let calls: Vec<(DeviceHandle, &[f32])> = handles
        .iter()
        .zip(&inputs)
        .map(|(&h, x)| (h, x.as_slice()))
        .collect();
    let batched = metal_backend
        .matvec_multi(&calls)
        .expect("matvec_multi (multix group-bind path, real IQ3_XXS)");
    let icb_entries_after = metal_backend.expert_icb_cache_len();

    assert_eq!(batched.len(), separate.len());
    for (i, (b, s)) in batched.iter().zip(&separate).enumerate() {
        assert_eq!(
            b, s,
            "expert {}: matvec_multi diverges from separate matvec",
            expert_indices[i]
        );
    }
    assert_eq!(
        icb_entries_after, icb_entries_before,
        "IQ3_XXS must never touch ICB"
    );
    println!(
        "matvec_multi used multix group-bind for 9 real IQ3_XXS down-projection calls \
         (chunked 8+1), {icb_entries_after} unchanged ICB entries"
    );
}

/// `matvec_multi` over `IQ2_XXS` handles with DIFFERING input rows must
/// match separate `matvec` calls and route through
/// `matvec_grouped8_multix_iq2xxs` rather than falling back to per-call
/// `matvec`. Routing is checked indirectly via `expert_icb_cache_len()`
/// not growing, since `Iq2Xxs` has no ICB pipeline. Nine calls, one more
/// than the 8-slot chunk size, so chunking is exercised. Synthetic
/// blocks — no model download needed.
#[test]
#[ignore = "requires a Metal device"]
fn matvec_multi_uses_multix_group_bind_when_iq2xxs_inputs_differ() {
    const BLOCK_IQ2_XXS_SIZE: usize = 66;
    const QK_K: usize = 256;
    let nb = 1;
    let hidden_dim = nb * QK_K;

    let mut metal_backend = MetalBackend::new();
    let mut handles = Vec::new();
    let mut inputs = Vec::new();
    for i in 0..9usize {
        let mut raw = vec![0u8; nb * BLOCK_IQ2_XXS_SIZE];
        raw[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // fp16 1.0
        for (j, byte) in raw[2..66].iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let v = ((i * 17 + j) * 37 + 11) as u8;
            *byte = v;
        }
        let handle = metal_backend
            .upload_quantized(
                inkwell_gguf::GgmlType::Iq2Xxs,
                std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                (nb * QK_K) as u64,
            )
            .expect("fused iq2xxs upload");
        handles.push(handle);
        #[allow(clippy::cast_precision_loss)]
        let x: Vec<f32> = (0..hidden_dim)
            .map(|k| (((k + i * 3) % 13) as f32 - 6.0) * 0.1)
            .collect();
        inputs.push(x);
    }

    let separate: Vec<Vec<f32>> = handles
        .iter()
        .zip(&inputs)
        .map(|(&h, x)| metal_backend.matvec(h, x).expect("separate matvec"))
        .collect();

    let icb_entries_before = metal_backend.expert_icb_cache_len();
    let calls: Vec<(DeviceHandle, &[f32])> = handles
        .iter()
        .zip(&inputs)
        .map(|(&h, x)| (h, x.as_slice()))
        .collect();
    let batched = metal_backend
        .matvec_multi(&calls)
        .expect("matvec_multi (multix group-bind path)");
    let icb_entries_after = metal_backend.expert_icb_cache_len();

    assert_eq!(batched.len(), separate.len());
    for (i, (b, s)) in batched.iter().zip(&separate).enumerate() {
        assert_eq!(
            b, s,
            "handle {i}: matvec_multi diverges from separate matvec"
        );
    }
    assert_eq!(
        icb_entries_after, icb_entries_before,
        "multix group-bind must never touch ICB either"
    );
    println!(
        "matvec_multi used multix group-bind for 9 differing-input IQ2_XXS calls \
         (chunked 8+1), {icb_entries_after} unchanged ICB entries"
    );
}

/// The shared-input counterpart: when every call in a group uses the SAME
/// input row (one token's normed row against several routed experts'
/// gate/up), `matvec_multi` must take the group-bind path
/// (`matvec_grouped8_iq2xxs`). A per-call fallback would produce
/// identical numbers, so correctness alone cannot detect it; routing is
/// checked via `expert_icb_cache_len()` not growing, and the 9 calls (one
/// more than the 8-slot chunk size) exercise chunking by construction.
#[test]
#[ignore = "requires a Metal device"]
fn matvec_multi_uses_group_bind_when_iq2xxs_inputs_match() {
    const BLOCK_IQ2_XXS_SIZE: usize = 66;
    const QK_K: usize = 256;
    let nb = 1;
    let hidden_dim = nb * QK_K;

    let mut metal_backend = MetalBackend::new();
    let mut handles = Vec::new();
    // 9 handles, deliberately > the group-bind chunk size of 8, so the
    // chunking splits into a group of 8 plus a leftover of 1 (which
    // correctly falls back to per-call, being shorter than 2).
    for i in 0..9usize {
        let mut raw = vec![0u8; nb * BLOCK_IQ2_XXS_SIZE];
        raw[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // fp16 1.0
        for (j, byte) in raw[2..66].iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let v = ((i * 17 + j) * 37 + 11) as u8;
            *byte = v;
        }
        let handle = metal_backend
            .upload_quantized(
                inkwell_gguf::GgmlType::Iq2Xxs,
                std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                (nb * QK_K) as u64,
            )
            .expect("fused iq2xxs upload");
        handles.push(handle);
    }
    #[allow(clippy::cast_precision_loss)]
    let x: Vec<f32> = (0..hidden_dim)
        .map(|k| ((k % 13) as f32 - 6.0) * 0.1)
        .collect();

    let separate: Vec<Vec<f32>> = handles
        .iter()
        .map(|&h| metal_backend.matvec(h, &x).expect("separate matvec"))
        .collect();

    let icb_entries_before = metal_backend.expert_icb_cache_len();
    let calls: Vec<(DeviceHandle, &[f32])> = handles.iter().map(|&h| (h, x.as_slice())).collect();
    let batched = metal_backend
        .matvec_multi(&calls)
        .expect("matvec_multi (group-bind path)");
    let icb_entries_after = metal_backend.expert_icb_cache_len();

    assert_eq!(batched.len(), separate.len());
    for (i, (b, s)) in batched.iter().zip(&separate).enumerate() {
        assert_eq!(
            b, s,
            "handle {i}: matvec_multi diverges from separate matvec"
        );
    }
    assert_eq!(
        icb_entries_after, icb_entries_before,
        "group-bind must never touch ICB either"
    );
    println!(
        "matvec_multi used group-bind for 9 same-input IQ2_XXS calls \
         (chunked 8+1), {icb_entries_after} unchanged ICB entries"
    );
}

/// Quantizes `rows` (`[len, num_heads * head_dim]`) to int8 per
/// `head_dim`-sized group using `LayerKvCache`'s scheme: symmetric,
/// scale = max-abs / 127 per group. Test data must go through the same
/// quantization the kernels see in production, not a different one.
fn quantize_per_head(rows: &[f32], head_dim: usize) -> (Vec<i8>, Vec<f32>) {
    let mut q = Vec::with_capacity(rows.len());
    let mut scales = Vec::with_capacity(rows.len() / head_dim);
    for group in rows.chunks_exact(head_dim) {
        let max_abs = group.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
        scales.push(scale);
        for &v in group {
            #[allow(clippy::cast_possible_truncation)]
            let qv = (v / scale).round().clamp(-127.0, 127.0) as i8;
            q.push(qv);
        }
    }
    (q, scales)
}

/// Fused causal self-attention in the prefill shape (`q_len > 1`, GQA)
/// must match `inkwell_core::causal_self_attention_with_cache` on the
/// same data. Small `head_dim`/`seq_len` keeps the test fast while
/// preserving a GQA head ratio.
#[test]
#[ignore = "requires a Metal device"]
fn fused_causal_attention_matches_cpu_reference_prefill() {
    let num_heads = 8;
    let num_kv_heads = 2;
    let head_dim = 16;
    let seq_len = 5;

    #[allow(clippy::cast_precision_loss)]
    let q: Vec<f32> = (0..seq_len * num_heads * head_dim)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let k_f32: Vec<f32> = (0..seq_len * num_kv_heads * head_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.15)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let v_f32: Vec<f32> = (0..seq_len * num_kv_heads * head_dim)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.2)
        .collect();

    let (k_i8, k_scales) = quantize_per_head(&k_f32, head_dim);
    let (v_i8, v_scales) = quantize_per_head(&v_f32, head_dim);

    // Ground truth: the reference runs on the int8 data dequantized
    // back to f32, not on the original f32. Comparing against the
    // original would conflate quantization error with a kernel bug.
    let dequant = |raw: &[i8], scales: &[f32]| -> Vec<f32> {
        raw.chunks_exact(head_dim)
            .zip(scales)
            .flat_map(|(g, &s)| g.iter().map(move |&v| f32::from(v) * s))
            .collect()
    };
    let k_deq = dequant(&k_i8, &k_scales);
    let v_deq = dequant(&v_i8, &v_scales);
    let expected = inkwell_core::causal_self_attention_with_cache(
        &q,
        &k_deq,
        &v_deq,
        seq_len,
        seq_len,
        0,
        num_heads,
        num_kv_heads,
        head_dim,
        None,
    );

    let metal = MetalBackend::new();
    let actual = metal
        .causal_self_attention_int8kv(
            &q,
            &k_i8,
            &k_scales,
            &v_i8,
            &v_scales,
            seq_len,
            seq_len,
            0,
            num_heads,
            num_kv_heads,
            head_dim,
            None,
        )
        .expect("fused causal attention should succeed");

    assert_eq!(actual.len(), expected.len());
    let max_abs_diff = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("prefill: max |fused - cpu_reference| = {max_abs_diff}");
    assert!(
        max_abs_diff < 1e-4,
        "fused kernel diverges from CPU reference: {max_abs_diff}"
    );
}

/// The prefill check at production scale (32 heads, 4 KV heads,
/// `head_dim = 128`, longer `seq_len`). Small-scale shapes can pass while
/// the full model diverges, so both scales are covered. Tolerance is
/// looser than the small-scale test because the reductions are longer.
#[test]
#[ignore = "requires a Metal device"]
fn fused_causal_attention_matches_cpu_reference_real_scale() {
    let num_heads = 32;
    let num_kv_heads = 4;
    let head_dim = 128;
    let seq_len = 20;

    #[allow(clippy::cast_precision_loss)]
    let q: Vec<f32> = (0..seq_len * num_heads * head_dim)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let k_f32: Vec<f32> = (0..seq_len * num_kv_heads * head_dim)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.07)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let v_f32: Vec<f32> = (0..seq_len * num_kv_heads * head_dim)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.09)
        .collect();

    let (k_i8, k_scales) = quantize_per_head(&k_f32, head_dim);
    let (v_i8, v_scales) = quantize_per_head(&v_f32, head_dim);

    let dequant = |raw: &[i8], scales: &[f32]| -> Vec<f32> {
        raw.chunks_exact(head_dim)
            .zip(scales)
            .flat_map(|(g, &s)| g.iter().map(move |&v| f32::from(v) * s))
            .collect()
    };
    let k_deq = dequant(&k_i8, &k_scales);
    let v_deq = dequant(&v_i8, &v_scales);
    let expected = inkwell_core::causal_self_attention_with_cache(
        &q,
        &k_deq,
        &v_deq,
        seq_len,
        seq_len,
        0,
        num_heads,
        num_kv_heads,
        head_dim,
        None,
    );

    let metal = MetalBackend::new();
    let actual = metal
        .causal_self_attention_int8kv(
            &q,
            &k_i8,
            &k_scales,
            &v_i8,
            &v_scales,
            seq_len,
            seq_len,
            0,
            num_heads,
            num_kv_heads,
            head_dim,
            None,
        )
        .expect("fused causal attention should succeed");

    assert_eq!(actual.len(), expected.len());
    let max_abs_diff = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("real scale: max |fused - cpu_reference| = {max_abs_diff}");
    assert!(
        max_abs_diff < 1e-3,
        "fused kernel diverges from CPU reference: {max_abs_diff}"
    );
}

/// The same check in the decode shape: `q_len = 1` with `start_pos > 0`,
/// so one new query row attends over an already-populated cache.
#[test]
#[ignore = "requires a Metal device"]
fn fused_causal_attention_matches_cpu_reference_decode_step() {
    let num_heads = 8;
    let num_kv_heads = 2;
    let head_dim = 16;
    let start_pos = 4;
    let kv_len = start_pos + 1;

    #[allow(clippy::cast_precision_loss)]
    let q: Vec<f32> = (0..num_heads * head_dim)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let k_f32: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.15)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let v_f32: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.2)
        .collect();

    let (k_i8, k_scales) = quantize_per_head(&k_f32, head_dim);
    let (v_i8, v_scales) = quantize_per_head(&v_f32, head_dim);

    let dequant = |raw: &[i8], scales: &[f32]| -> Vec<f32> {
        raw.chunks_exact(head_dim)
            .zip(scales)
            .flat_map(|(g, &s)| g.iter().map(move |&v| f32::from(v) * s))
            .collect()
    };
    let k_deq = dequant(&k_i8, &k_scales);
    let v_deq = dequant(&v_i8, &v_scales);
    let expected = inkwell_core::causal_self_attention_with_cache(
        &q,
        &k_deq,
        &v_deq,
        1,
        kv_len,
        start_pos,
        num_heads,
        num_kv_heads,
        head_dim,
        None,
    );

    let metal = MetalBackend::new();
    let actual = metal
        .causal_self_attention_int8kv(
            &q,
            &k_i8,
            &k_scales,
            &v_i8,
            &v_scales,
            1,
            kv_len,
            start_pos,
            num_heads,
            num_kv_heads,
            head_dim,
            None,
        )
        .expect("fused causal attention should succeed");

    assert_eq!(actual.len(), expected.len());
    let max_abs_diff = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("decode step: max |fused - cpu_reference| = {max_abs_diff}");
    assert!(
        max_abs_diff < 1e-4,
        "fused kernel diverges from CPU reference: {max_abs_diff}"
    );
}

/// The decode shape with `start_pos` past `DECODE_SPLIT_K`, so each
/// split-K partition owns MULTIPLE columns. The short decode test above
/// only reaches the "at most one column per split" and "empty split"
/// edges, never the general multi-column accumulation path.
#[test]
#[ignore = "requires a Metal device"]
fn fused_causal_attention_matches_cpu_reference_decode_step_long_context() {
    let num_heads = 32;
    let num_kv_heads = 4;
    let head_dim = 128;
    let start_pos = 37; // > DECODE_SPLIT_K (8): multiple columns/split
    let kv_len = start_pos + 1;

    #[allow(clippy::cast_precision_loss)]
    let q: Vec<f32> = (0..num_heads * head_dim)
        .map(|i| ((i % 31) as f32 - 15.0) * 0.04)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let k_f32: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.06)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let v_f32: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.08)
        .collect();

    let (k_i8, k_scales) = quantize_per_head(&k_f32, head_dim);
    let (v_i8, v_scales) = quantize_per_head(&v_f32, head_dim);

    let dequant = |raw: &[i8], scales: &[f32]| -> Vec<f32> {
        raw.chunks_exact(head_dim)
            .zip(scales)
            .flat_map(|(g, &s)| g.iter().map(move |&v| f32::from(v) * s))
            .collect()
    };
    let k_deq = dequant(&k_i8, &k_scales);
    let v_deq = dequant(&v_i8, &v_scales);
    let expected = inkwell_core::causal_self_attention_with_cache(
        &q,
        &k_deq,
        &v_deq,
        1,
        kv_len,
        start_pos,
        num_heads,
        num_kv_heads,
        head_dim,
        None,
    );

    let metal = MetalBackend::new();
    let actual = metal
        .causal_self_attention_int8kv(
            &q,
            &k_i8,
            &k_scales,
            &v_i8,
            &v_scales,
            1,
            kv_len,
            start_pos,
            num_heads,
            num_kv_heads,
            head_dim,
            None,
        )
        .expect("fused causal attention should succeed");

    assert_eq!(actual.len(), expected.len());
    let max_abs_diff = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "decode step (long context, split-K multi-column): max |fused - cpu_reference| = {max_abs_diff}"
    );
    assert!(
        max_abs_diff < 1e-3,
        "fused kernel diverges from CPU reference: {max_abs_diff}"
    );
}

/// Sliding-window masking, prefill shape (`q_len > 1`): a window smaller
/// than `seq_len` must mask the same columns on the fused GPU kernel as
/// on `inkwell_core::causal_self_attention_with_cache`. Reuses the
/// prefill test's data but with `window = 3` on an 8-token sequence, so
/// several rows actually have columns masked out (the `col_lo > 0`
/// path), not just the `window >= seq_len` no-op case.
#[test]
#[ignore = "requires a Metal device"]
fn fused_causal_attention_matches_cpu_reference_prefill_windowed() {
    let num_heads = 8;
    let num_kv_heads = 2;
    let head_dim = 16;
    let seq_len = 8;
    let window = 3;

    #[allow(clippy::cast_precision_loss)]
    let q: Vec<f32> = (0..seq_len * num_heads * head_dim)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let k_f32: Vec<f32> = (0..seq_len * num_kv_heads * head_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.15)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let v_f32: Vec<f32> = (0..seq_len * num_kv_heads * head_dim)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.2)
        .collect();

    let (k_i8, k_scales) = quantize_per_head(&k_f32, head_dim);
    let (v_i8, v_scales) = quantize_per_head(&v_f32, head_dim);

    let dequant = |raw: &[i8], scales: &[f32]| -> Vec<f32> {
        raw.chunks_exact(head_dim)
            .zip(scales)
            .flat_map(|(g, &s)| g.iter().map(move |&v| f32::from(v) * s))
            .collect()
    };
    let k_deq = dequant(&k_i8, &k_scales);
    let v_deq = dequant(&v_i8, &v_scales);
    let expected = inkwell_core::causal_self_attention_with_cache(
        &q,
        &k_deq,
        &v_deq,
        seq_len,
        seq_len,
        0,
        num_heads,
        num_kv_heads,
        head_dim,
        Some(window),
    );

    let metal = MetalBackend::new();
    let actual = metal
        .causal_self_attention_int8kv(
            &q,
            &k_i8,
            &k_scales,
            &v_i8,
            &v_scales,
            seq_len,
            seq_len,
            0,
            num_heads,
            num_kv_heads,
            head_dim,
            Some(window),
        )
        .expect("fused causal attention should succeed");

    assert_eq!(actual.len(), expected.len());
    let max_abs_diff = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("prefill windowed: max |fused - cpu_reference| = {max_abs_diff}");
    assert!(
        max_abs_diff < 1e-4,
        "windowed fused kernel diverges from CPU reference: {max_abs_diff}"
    );
}

/// Sliding-window masking, decode shape (`q_len == 1`) with `start_pos`
/// past `DECODE_SPLIT_K`, exercising the split-K kernel's windowed
/// `col < col_lo` skip across multiple columns per split — not just the
/// "whole split below the window" empty-partial case.
#[test]
#[ignore = "requires a Metal device"]
fn fused_causal_attention_matches_cpu_reference_decode_step_windowed() {
    let num_heads = 32;
    let num_kv_heads = 4;
    let head_dim = 128;
    let start_pos = 37; // > DECODE_SPLIT_K (8): multiple columns/split
    let kv_len = start_pos + 1;
    let window = 12; // < kv_len, and not a multiple of DECODE_SPLIT_K

    #[allow(clippy::cast_precision_loss)]
    let q: Vec<f32> = (0..num_heads * head_dim)
        .map(|i| ((i % 31) as f32 - 15.0) * 0.04)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let k_f32: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.06)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let v_f32: Vec<f32> = (0..kv_len * num_kv_heads * head_dim)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.08)
        .collect();

    let (k_i8, k_scales) = quantize_per_head(&k_f32, head_dim);
    let (v_i8, v_scales) = quantize_per_head(&v_f32, head_dim);

    let dequant = |raw: &[i8], scales: &[f32]| -> Vec<f32> {
        raw.chunks_exact(head_dim)
            .zip(scales)
            .flat_map(|(g, &s)| g.iter().map(move |&v| f32::from(v) * s))
            .collect()
    };
    let k_deq = dequant(&k_i8, &k_scales);
    let v_deq = dequant(&v_i8, &v_scales);
    let expected = inkwell_core::causal_self_attention_with_cache(
        &q,
        &k_deq,
        &v_deq,
        1,
        kv_len,
        start_pos,
        num_heads,
        num_kv_heads,
        head_dim,
        Some(window),
    );

    let metal = MetalBackend::new();
    let actual = metal
        .causal_self_attention_int8kv(
            &q,
            &k_i8,
            &k_scales,
            &v_i8,
            &v_scales,
            1,
            kv_len,
            start_pos,
            num_heads,
            num_kv_heads,
            head_dim,
            Some(window),
        )
        .expect("fused causal attention should succeed");

    assert_eq!(actual.len(), expected.len());
    let max_abs_diff = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "decode step windowed (split-K multi-column): max |fused - cpu_reference| = {max_abs_diff}"
    );
    assert!(
        max_abs_diff < 1e-3,
        "windowed fused kernel diverges from CPU reference: {max_abs_diff}"
    );
}

/// `gpu::Gpu::submit` / `PendingCommandBuffer::wait` must (a) return
/// before the GPU work finishes, so CPU work in between actually
/// overlaps, and (b) once waited on, produce bit-identical results to the
/// same dispatch run synchronously through `gpu::Gpu::run`.
///
/// Overlap is asserted on wall time: total submit-to-wait must stay close
/// to the CPU work alone rather than the sum of both. A real computation
/// is used instead of a sleep, since a sleep would pass even if the API
/// serialized under the hood.
#[test]
#[ignore = "requires a Metal device"]
fn gpu_submit_wait_overlaps_real_cpu_work_and_matches_sync_run() {
    let backend = MetalBackend::new();
    let hidden_dim = 2048;
    #[allow(clippy::cast_precision_loss)]
    let x: Vec<f32> = (0..hidden_dim)
        .map(|k| ((k % 13) as f32 - 6.0) * 0.1)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let w: Vec<f32> = (0..hidden_dim * hidden_dim)
        .map(|k| ((k % 17) as f32 - 8.0) * 0.01)
        .collect();

    // --- reference: same dispatch via the synchronous `run` path ---
    let x_buf_sync = backend.gpu.buffer(&x);
    let w_buf_sync = backend.gpu.buffer(&w);
    let y_sync: gpu::Buffer<f32> = backend.gpu.alloc(hidden_dim);
    let k_dim_u32 = u32::try_from(hidden_dim).unwrap();
    let n_buf_sync = backend.gpu.buffer(&[k_dim_u32]);
    let n_total_buf_sync = backend.gpu.buffer(&[k_dim_u32]);
    let max_threads = backend.gemv_pipeline.maxTotalThreadsPerThreadgroup().max(1);
    let threads = max_threads.min(hidden_dim).max(1);
    let groups = hidden_dim.div_ceil(threads);
    backend.gpu.run(|enc| {
        gpu::dispatch(
            enc,
            &backend.gemv_pipeline,
            &[
                &x_buf_sync.raw,
                &w_buf_sync.raw,
                &y_sync.raw,
                &n_buf_sync.raw,
                &n_total_buf_sync.raw,
            ],
            gpu::size(groups, 1),
            gpu::size(threads, 1),
        );
    });
    let reference = y_sync.as_slice().to_vec();

    // --- async: submit, do real CPU work concurrently, then wait ---
    let x_buf = backend.gpu.buffer(&x);
    let w_buf = backend.gpu.buffer(&w);
    let y: gpu::Buffer<f32> = backend.gpu.alloc(hidden_dim);
    let n_buf = backend.gpu.buffer(&[k_dim_u32]);
    let n_total_buf = backend.gpu.buffer(&[k_dim_u32]);

    let start = std::time::Instant::now();
    let pending = backend.gpu.submit(|enc| {
        gpu::dispatch(
            enc,
            &backend.gemv_pipeline,
            &[&x_buf.raw, &w_buf.raw, &y.raw, &n_buf.raw, &n_total_buf.raw],
            gpu::size(groups, 1),
            gpu::size(threads, 1),
        );
    });
    let submit_returned = start.elapsed();

    // Deliberately slow CPU work, timed on its own.
    let cpu_start = std::time::Instant::now();
    let mut cpu_result = 0.0f64;
    #[allow(clippy::cast_precision_loss)] // i < 20_000_000, always exact in f64
    for i in 0..20_000_000u64 {
        cpu_result += (i as f64).sqrt();
    }
    let cpu_elapsed = cpu_start.elapsed();
    std::hint::black_box(cpu_result);

    pending.wait();
    let total_elapsed = start.elapsed();

    println!(
        "submit() returned after {submit_returned:?}, CPU work took {cpu_elapsed:?}, \
         total submit->wait was {total_elapsed:?}"
    );
    assert!(
        submit_returned < cpu_elapsed,
        "submit() should return well before a real {cpu_elapsed:?} CPU computation finishes \
         (it returned after {submit_returned:?}) — otherwise it isn't actually async"
    );
    assert!(
        total_elapsed < cpu_elapsed + cpu_elapsed / 2,
        "total submit->wait time ({total_elapsed:?}) should be close to the CPU work alone \
         ({cpu_elapsed:?}), not cpu_time + gpu_time serialized — real overlap, not just a \
         non-blocking-looking API that still waits under the hood"
    );

    let actual = y.as_slice().to_vec();
    assert_eq!(
        actual, reference,
        "async dispatch must match the synchronous reference exactly"
    );
}

/// `dispatch_with_cpu_overlap` over real `IQ2_XXS` expert weights must
/// (a) match the plain `matvec_multi` reference exactly and (b) genuinely
/// overlap the caller's CPU work — total time close to the CPU work
/// alone, same reasoning as
/// `gpu_submit_wait_overlaps_real_cpu_work_and_matches_sync_run`.
#[test]
#[ignore = "requires the ~9.78GB North-Mini GGUF file under models/"]
fn dispatch_with_cpu_overlap_matches_sync_reference_and_overlaps_real_cpu_work() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/North-Mini-Code-1.0-UD-IQ2_XXS.gguf");
    if !path.exists() {
        eprintln!("skipping: {path:?} not present");
        return;
    }
    let total_file_len = std::fs::metadata(&path).expect("stat file").len();

    let gguf = {
        let f = File::open(&path).expect("download the North-Mini GGUF file first");
        GgufFile::parse(BufReader::new(f)).expect("parse real gguf")
    };
    let gate_tensor = gguf
        .tensor("blk.1.ffn_gate_exps.weight")
        .expect("real gate tensor");
    let up_tensor = gguf
        .tensor("blk.1.ffn_up_exps.weight")
        .expect("real up tensor");
    assert_eq!(gate_tensor.ggml_type, inkwell_gguf::GgmlType::Iq2Xxs);
    assert_eq!(up_tensor.ggml_type, inkwell_gguf::GgmlType::Iq2Xxs);

    let hidden_dim = 2048;
    let expert_indices = [0usize, 5, 12, 24, 40, 63, 100, 127];
    #[allow(clippy::cast_precision_loss)]
    let input: Vec<f32> = (0..hidden_dim)
        .map(|k| ((k % 13) as f32 - 6.0) * 0.1)
        .collect();

    let mut backend = MetalBackend::new();
    let mut upload = |tensor: &inkwell_gguf::TensorInfo, expert_index: usize| {
        let mut reader = File::open(&path).expect("reopen for expert read");
        let (raw, elements) = inkwell_gguf::read_expert_slice_raw(
            &mut reader,
            &gguf,
            tensor,
            expert_index,
            total_file_len,
        )
        .expect("read raw real expert slice");
        backend
            .upload_quantized(
                inkwell_gguf::GgmlType::Iq2Xxs,
                std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                elements,
            )
            .expect("upload real expert slice")
    };
    // Interleaved gate+up for 8 experts is 16 calls, i.e. two 8-wide
    // chunks — the shape `moe_ffn_forward` produces when every routed
    // expert is a cache hit. A single chunk would hide chunking bugs
    // that only appear across a chunk boundary.
    let mut handles = Vec::with_capacity(16);
    for &expert_index in &expert_indices {
        handles.push(upload(gate_tensor, expert_index));
        handles.push(upload(up_tensor, expert_index));
    }
    let calls: Vec<(DeviceHandle, &[f32])> =
        handles.iter().map(|&h| (h, input.as_slice())).collect();

    let reference = backend
        .matvec_multi(&calls)
        .expect("reference matvec_multi");

    let start = std::time::Instant::now();
    let (overlapped, cpu_result) = backend
        .dispatch_with_cpu_overlap(&calls, |_backend| {
            let cpu_start = std::time::Instant::now();
            let mut acc = 0.0f64;
            #[allow(clippy::cast_precision_loss)] // i < 20_000_000, always exact in f64
            for i in 0..20_000_000u64 {
                acc += (i as f64).sqrt();
            }
            (acc, cpu_start.elapsed())
        })
        .expect("dispatch_with_cpu_overlap");
    let total_elapsed = start.elapsed();
    let (cpu_acc, cpu_elapsed) = cpu_result;
    std::hint::black_box(cpu_acc);

    println!(
        "dispatch_with_cpu_overlap: CPU work took {cpu_elapsed:?}, total was {total_elapsed:?}"
    );
    assert_eq!(
        overlapped, reference,
        "overlapped dispatch must match the synchronous reference"
    );
    assert!(
        total_elapsed < cpu_elapsed + cpu_elapsed / 2,
        "total dispatch_with_cpu_overlap time ({total_elapsed:?}) should be close to the CPU \
         work alone ({cpu_elapsed:?}), not serialized after the GPU dispatch too"
    );
}

/// GPU `rope_at` must match `inkwell_core::apply_rope_at`, to float
/// tolerance, for both pairing styles at both a small shape and a
/// production one (`num_heads = 32`, `head_dim = 128`).
#[test]
#[ignore = "requires a Metal device"]
fn rope_at_gpu_matches_cpu_reference() {
    let metal = MetalBackend::new();

    for style in [RopeStyle::Neox, RopeStyle::Norm] {
        for (num_heads, head_dim, seq_len, start_pos) in
            [(4usize, 8usize, 3usize, 0usize), (32, 128, 5, 17)]
        {
            #[allow(clippy::cast_precision_loss)]
            let mut x: Vec<f32> = (0..seq_len * num_heads * head_dim)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
                .collect();
            let mut x_gpu = x.clone();

            inkwell_core::apply_rope_at(
                &mut x, start_pos, seq_len, num_heads, head_dim, 10_000.0, style,
            );
            metal.rope_at_gpu(
                &mut x_gpu, start_pos, seq_len, num_heads, head_dim, 10_000.0, style,
            );

            for (i, (a, b)) in x.iter().zip(x_gpu.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-4,
                    "style={style:?} num_heads={num_heads} head_dim={head_dim} \
                     seq_len={seq_len} start_pos={start_pos}: mismatch at {i}: cpu={a} gpu={b}"
                );
            }
        }
    }
}

/// Deterministic synthetic `IQ2_XXS` rows for the throughput benchmark
/// only: a valid fp16 `d` in the block's first two bytes and varied
/// `qs`/sign bytes after it. Not a correctness fixture — the values are
/// arbitrary, only the byte count and the fp16 field have to be real so
/// the kernel neither faults nor stalls on denormals.
fn synthetic_iq2xxs_bench(rows: usize, k_dim: usize, seed: usize) -> Vec<u8> {
    let nb = k_dim / IQ2XXS_QK;
    let mut raw = vec![0u8; rows * nb * IQ2XXS_BLOCK_SIZE];
    for (b, block) in raw.chunks_exact_mut(IQ2XXS_BLOCK_SIZE).enumerate() {
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // fp16 1.0
        for (i, byte) in block[2..].iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let v = ((b * 64 + i) * 37 + seed * 101 + 11) as u8;
            *byte = v;
        }
    }
    raw
}

/// The experimental llama.cpp-derived `Q5_K` GEMV
/// (`gemv_q5k_llamacpp_r{1,2,4}`, see `gemv_q5k.metal`) must agree with
/// `inkwell_gguf::dequantize`, the CPU reference — otherwise its
/// throughput numbers mean nothing. `rows` is deliberately coprime with
/// every `simdgroups * nr0` tiling so the tail guard is exercised, and
/// `k_dim` spans three super-blocks so the `i += 4` block stride wraps
/// with an uneven remainder.
#[test]
#[ignore = "requires a Metal device"]
#[allow(clippy::cast_precision_loss)]
fn q5k_llamacpp_port_matches_cpu_dequant() {
    let rows = 37usize;
    let k_dim = 3 * Q5K_QK;
    let raw = synthetic_q5k(rows, k_dim, 3);
    let w_cpu = inkwell_gguf::dequantize(
        inkwell_gguf::GgmlType::Q5K,
        &raw,
        u64::try_from(rows * k_dim).expect("fits u64"),
    )
    .expect("cpu dequant synthetic q5_k rows");
    let x: Vec<f32> = (0..k_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let expected: Vec<f32> = (0..rows)
        .map(|r| {
            w_cpu[r * k_dim..(r + 1) * k_dim]
                .iter()
                .zip(&x)
                .map(|(a, b)| a * b)
                .sum::<f32>()
        })
        .collect();

    let metal = MetalBackend::new();
    let bytes = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw));
    // SAFETY: `bytes` outlives every use of the registered buffer.
    let w = unsafe { metal.gpu.register_no_copy_buffer(&bytes) };
    let x_buf = metal.gpu.buffer(&x);
    let k_buf = metal.gpu.buffer(&[u32::try_from(k_dim).unwrap()]);
    let n_buf = metal.gpu.buffer(&[u32::try_from(rows).unwrap()]);

    for (name, nr0) in [
        ("gemv_q5k_llamacpp_r1", 1usize),
        ("gemv_q5k_llamacpp_r2", 2),
        ("gemv_q5k_llamacpp_r4", 4),
    ] {
        let pipeline = metal.gpu.pipeline(name);
        let simdgroups = simdgroups_for(&pipeline);
        let groups = rows.div_ceil(simdgroups * nr0);
        let y: gpu::Buffer<f32> = metal.gpu.alloc(rows);
        metal.gpu.run_labeled("q5k_llamacpp_test", |enc| {
            gpu::dispatch(
                enc,
                &pipeline,
                &[&x_buf.raw, &w.raw, &y.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(groups, 1),
                gpu::size(simdgroups * 32, 1),
            );
        });
        for (i, (a, b)) in expected.iter().zip(y.as_slice()).enumerate() {
            assert!(
                (a - b).abs() <= a.abs() * 1e-4 + 1e-2,
                "{name} row {i}: llama.cpp-derived Q5_K GEMV {b} != CPU dequant {a}"
            );
        }
    }
}

/// Diagnostic: effective weight-read bandwidth of the decode GEMV
/// kernels at Inkling's real decode shapes, ours against the
/// llama.cpp-derived `Q5_K` port, on synthetic weights so it needs no
/// model file.
///
/// Timing is the command buffer's own `GPUEndTime - GPUStartTime`, and
/// `REPS` identical dispatches are encoded into ONE command buffer, so
/// what the per-dispatch figure excludes is commit/wait round trip and
/// what it includes is the ~4us marginal per-dispatch cost measured
/// earlier. The best of `ROUNDS` command buffers is reported, so a
/// scheduling hiccup cannot inflate a kernel's number.
///
/// Caveat on the absolute values: repeating the same dispatch over the
/// same weights is friendlier to any cache than decode is, where each
/// matrix is touched once per token. Both kernels get the same
/// treatment, so the RATIO is the number to read, not the GB/s.
///
/// Asserts nothing — run with `--nocapture`.
#[test]
#[ignore = "diagnostic only — needs a Metal device"]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn diagnostic_gemv_bandwidth_ours_vs_llamacpp() {
    const REPS: usize = 16;
    const ROUNDS: usize = 20;
    const WARMUP: usize = 3;

    let metal = MetalBackend::new();
    let gpu_us = std::cell::Cell::new(0u64);

    println!(
        "\n{:<28} {:>6} {:>5} {:>5} {:>8} {:>9} {:>9}",
        "kernel", "rows", "k", "nsg", "MB", "ms/disp", "GB/s"
    );

    // ---- Q5_K: attention o-proj (4096x4096) and merged QKV (6144x4096).
    // `big` is 92MB — far past anything this SoC can cache — so it says
    // whether the smaller shapes' numbers are cache-inflated.
    for (label, n, k_dim) in [
        ("oproj", 4096usize, 4096usize),
        ("qkv", 6144, 4096),
        ("big", 32768, 4096),
    ] {
        let raw = synthetic_q5k(n, k_dim, 1);
        let mb = raw.len() as f64 / 1e6;
        let bytes = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw));
        // SAFETY: `bytes` outlives every dispatch below.
        let w = unsafe { metal.gpu.register_no_copy_buffer(&bytes) };
        let x: Vec<f32> = (0..k_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let x_buf = metal.gpu.buffer(&x);
        let y: gpu::Buffer<f32> = metal.gpu.alloc(n);
        let k_buf = metal.gpu.buffer(&[u32::try_from(k_dim).unwrap()]);
        let n_buf = metal.gpu.buffer(&[u32::try_from(n).unwrap()]);

        let run = |name: &str, pipeline: &gpu::Pipeline, nsg: usize, nr0: usize, with_x: bool| {
            let groups = n.div_ceil(nsg * nr0);
            let body = |enc: &_| {
                for _ in 0..REPS {
                    let bufs = if with_x {
                        vec![&*x_buf.raw, &*w.raw, &*y.raw, &*k_buf.raw, &*n_buf.raw]
                    } else {
                        vec![&*w.raw, &*y.raw, &*k_buf.raw, &*n_buf.raw]
                    };
                    gpu::dispatch(
                        enc,
                        pipeline,
                        &bufs,
                        gpu::size(groups, 1),
                        gpu::size(nsg * 32, 1),
                    );
                }
            };
            for _ in 0..WARMUP {
                metal.gpu.run(body);
            }
            let mut best = u64::MAX;
            for _ in 0..ROUNDS {
                metal
                    .gpu
                    .run_profiled("bench", body, |_| {}, |_| {}, |us| gpu_us.set(us), |_| {});
                best = best.min(gpu_us.get());
            }
            let ms = best as f64 / 1000.0 / REPS as f64;
            println!(
                "{:<28} {n:>6} {k_dim:>5} {nsg:>5} {mb:>8.2} {ms:>9.4} {:>9.1}",
                format!("{label}/{name}"),
                mb / ms,
            );
        };

        let ours = &metal.gemm_batch_q5k_simd_pipeline;
        run("ours:gemm_batch_simd", ours, simdgroups_for(ours), 1, true);
        for (name, nr0) in [
            ("gemv_q5k_llamacpp_r1", 1usize),
            ("gemv_q5k_llamacpp_r2", 2),
            ("gemv_q5k_llamacpp_r4", 4),
        ] {
            let p = metal.gpu.pipeline(name);
            let max_sg = simdgroups_for(&p);
            // llama.cpp's own `N_SG_Q5_K` is 2; our dispatch sites use
            // whatever the pipeline allows. Both, so the comparison
            // cannot be lost to a threadgroup-size choice.
            for nsg in [2usize, max_sg] {
                run(
                    &format!("lcpp:{}/nsg{nsg}", &name[18..]),
                    &p,
                    nsg,
                    nr0,
                    true,
                );
            }
        }
        // Byte-touching floor under the SAME conditions: reads ours'
        // access pattern and does no dequant. Whatever the port reaches
        // has to be read against this, not against DRAM peak.
        let floor = &metal.bandwidth_floor_q5k_pipeline;
        run(
            "floor:no-arithmetic",
            floor,
            simdgroups_for(floor),
            1,
            false,
        );
    }

    // ---- Q6_K: shared-expert down projection and the Q6_K attention
    // weights. Same method, same two working-set sizes.
    for (label, n, k_dim) in [("q6k", 4096usize, 4096usize), ("q6k-big", 32768, 4096)] {
        let raw = synthetic_q6k(n, k_dim, 1);
        let mb = raw.len() as f64 / 1e6;
        let bytes = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw));
        // SAFETY: `bytes` outlives every dispatch below.
        let w = unsafe { metal.gpu.register_no_copy_buffer(&bytes) };
        let x: Vec<f32> = (0..k_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let x_buf = metal.gpu.buffer(&x);
        let y: gpu::Buffer<f32> = metal.gpu.alloc(n);
        let k_buf = metal.gpu.buffer(&[u32::try_from(k_dim).unwrap()]);
        let n_buf = metal.gpu.buffer(&[u32::try_from(n).unwrap()]);

        let run = |name: &str, pipeline: &gpu::Pipeline, nsg: usize, nr0: usize| {
            let groups = n.div_ceil(nsg * nr0);
            let body = |enc: &_| {
                for _ in 0..REPS {
                    gpu::dispatch(
                        enc,
                        pipeline,
                        &[&*x_buf.raw, &*w.raw, &*y.raw, &*k_buf.raw, &*n_buf.raw],
                        gpu::size(groups, 1),
                        gpu::size(nsg * 32, 1),
                    );
                }
            };
            for _ in 0..WARMUP {
                metal.gpu.run(body);
            }
            let mut best = u64::MAX;
            for _ in 0..ROUNDS {
                metal
                    .gpu
                    .run_profiled("bench", body, |_| {}, |_| {}, |us| gpu_us.set(us), |_| {});
                best = best.min(gpu_us.get());
            }
            let ms = best as f64 / 1000.0 / REPS as f64;
            println!(
                "{:<28} {n:>6} {k_dim:>5} {nsg:>5} {mb:>8.2} {ms:>9.4} {:>9.1}",
                format!("{label}/{name}"),
                mb / ms,
            );
        };

        let ours = &metal.gemm_batch_q6k_pipeline;
        let t = ours.maxTotalThreadsPerThreadgroup().max(1).min(n).max(1);
        run("ours:gemm_batch", ours, t / 32, 1);
        for (name, nr0) in [
            ("gemv_q6k_llamacpp_r1", 1usize),
            ("gemv_q6k_llamacpp_r2", 2),
            ("gemv_q6k_llamacpp_r4", 4),
        ] {
            let p = metal.gpu.pipeline(name);
            run(
                &format!("lcpp:{}", &name[18..]),
                &p,
                simdgroups_for(&p),
                nr0,
            );
        }
    }

    // ---- IQ1_S and IQ2_XXS routed gate/up: 6 experts x 2048 rows,
    // k=4096, one grouped dispatch. Baseline only — no port yet.
    let experts = 6usize;
    let rows = 2048usize;
    let k_dim = 4096usize;
    let x: Vec<f32> = (0..k_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let x_buf = metal.gpu.buffer(&x);
    let k_buf = metal.gpu.buffer(&[u32::try_from(k_dim).unwrap()]);
    let n_buf = metal.gpu.buffer(&[u32::try_from(rows).unwrap()]);
    let count_buf = metal.gpu.buffer(&[u32::try_from(experts).unwrap()]);
    let y: gpu::Buffer<f32> = metal.gpu.alloc(experts * rows);

    for (label, raws) in [
        (
            "iq1s",
            (0..experts)
                .map(|e| synthetic_iq1s_raw(rows, k_dim, e + 1))
                .collect::<Vec<_>>(),
        ),
        (
            "iq2xxs",
            (0..experts)
                .map(|e| synthetic_iq2xxs_bench(rows, k_dim, e + 1))
                .collect::<Vec<_>>(),
        ),
    ] {
        let mb = raws.iter().map(Vec::len).sum::<usize>() as f64 / 1e6;
        let bytes: Vec<_> = raws
            .iter()
            .map(|r| std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(r)))
            .collect();
        // SAFETY: `bytes` outlives every dispatch below.
        let ws: Vec<_> = bytes
            .iter()
            .map(|b| unsafe { metal.gpu.register_no_copy_buffer(b) })
            .collect();
        let is_iq1s = label.starts_with("iq1s");
        let run = |name: &str, pipeline: &gpu::Pipeline, nsg: usize, nr0: usize| {
            let groups = rows.div_ceil(nsg * nr0);
            let body = |enc: &_| {
                for _ in 0..REPS {
                    let mut bufs = vec![&*x_buf.raw];
                    for slot in 0..8 {
                        bufs.push(&*ws[slot.min(experts - 1)].raw);
                    }
                    bufs.push(&*y.raw);
                    bufs.push(&*k_buf.raw);
                    bufs.push(&*n_buf.raw);
                    bufs.push(&*count_buf.raw);
                    gpu::dispatch(
                        enc,
                        pipeline,
                        &bufs,
                        gpu::size(groups, experts),
                        gpu::size(nsg * 32, 1),
                    );
                }
            };
            for _ in 0..WARMUP {
                metal.gpu.run(body);
            }
            let mut best = u64::MAX;
            for _ in 0..ROUNDS {
                metal
                    .gpu
                    .run_profiled("bench", body, |_| {}, |_| {}, |us| gpu_us.set(us), |_| {});
                best = best.min(gpu_us.get());
            }
            let ms = best as f64 / 1000.0 / REPS as f64;
            println!(
                "{:<28} {:>6} {k_dim:>5} {nsg:>5} {mb:>8.2} {ms:>9.4} {:>9.1}",
                format!("{label}/{name}"),
                experts * rows,
                mb / ms,
            );
        };

        let ours = if is_iq1s {
            &metal.gemv_iq1s_grouped8_simd_pipeline
        } else {
            &metal.gemv_iq2xxs_grouped8_simd_pipeline
        };
        run(
            "ours:grouped8_simd",
            ours,
            simdgroups_for(ours),
            ROWS_PER_SIMDGROUP,
        );
        if is_iq1s {
            for (name, nr0) in [
                ("gemv_iq1s_llamacpp_r1", 1usize),
                ("gemv_iq1s_llamacpp_r2", 2),
                ("gemv_iq1s_llamacpp_r4", 4),
            ] {
                let p = metal.gpu.pipeline(name);
                let max_sg = simdgroups_for(&p);
                for nsg in [2usize, max_sg] {
                    run(&format!("lcpp:{}/nsg{nsg}", &name[19..]), &p, nsg, nr0);
                }
            }
            // The same `constant`-space `_r4` across the staged
            // kernel's whole threadgroup-size sweep, so a win there
            // cannot be a threadgroup-size effect wearing a staging
            // costume.
            let plain_r4 = metal.gpu.pipeline("gemv_iq1s_llamacpp_r4");
            let plain_max = plain_r4.maxTotalThreadsPerThreadgroup().max(32) / 32;
            for nsg in [16usize, 32].into_iter().filter(|&s| s <= plain_max) {
                run(
                    &format!("lcpp:r4/nsg{nsg}"),
                    &plain_r4,
                    nsg,
                    LCPP_ROWS_PER_SIMDGROUP,
                );
            }
            // The 16KB codebook staged into threadgroup memory. The
            // pre-port comment in `gemv_iq1s.metal` rejected this on
            // occupancy grounds, but that verdict was reached against the
            // OLD loop shape, which hit the table four times as often per
            // activation load; M5/M6 both showed such verdicts do not
            // transfer. Both the intended 2-simdgroup size and whatever
            // the 16KB allocation still allows, so the answer cannot be
            // lost to a threadgroup-size choice.
            let staged = metal.gpu.pipeline("gemv_iq1s_llamacpp_r4_staged");
            let staged_max = staged.maxTotalThreadsPerThreadgroup().max(32) / 32;
            for nsg in [2usize, 4, 8, 16, 32]
                .into_iter()
                .filter(|&s| s <= staged_max)
            {
                run(
                    &format!("lcpp:r4_staged/nsg{nsg}"),
                    &staged,
                    nsg,
                    LCPP_ROWS_PER_SIMDGROUP,
                );
            }
        } else {
            // Staged vs `constant`-space codebook: llama.cpp stages, and
            // so did the kernel this replaces, but the ported loop reads
            // the table 4x less often per activation load, so the answer
            // could have moved.
            for (label, name) in [
                ("lcpp:grouped8/staged-lut", "gemv_iq2xxs_llamacpp_grouped8"),
                (
                    "lcpp:grouped8/constant-lut",
                    "gemv_iq2xxs_llamacpp_grouped8_const",
                ),
                // Sign table removed entirely (`popcount` identity); the
                // codebook stays staged. One fewer dependent gather per
                // codebook entry, on a kernel that measures gather-bound.
                (
                    "lcpp:grouped8/popcnt-signs",
                    "gemv_iq2xxs_llamacpp_grouped8_popcnt",
                ),
            ] {
                let p = metal.gpu.pipeline(name);
                run(label, &p, simdgroups_for(&p), ROWS_PER_SIMDGROUP);
            }
        }
    }
}

/// The experimental llama.cpp-derived `IQ1_S` grouped GEMV
/// (`gemv_iq1s_llamacpp_r{1,2,4}`, see `gemv_iq1s.metal`) must agree with
/// `inkwell_gguf::dequantize` for every row of every bound expert, same
/// contract as `iq1s_grouped8_simd_matches_cpu_dequant_path`. `rows` is
/// coprime with every `simdgroups * nr0` tiling so the tail guard runs,
/// and three experts with different weights catch a mis-bound slot.
#[test]
#[ignore = "requires a Metal device"]
#[allow(clippy::cast_precision_loss)]
fn iq1s_llamacpp_port_matches_cpu_dequant() {
    let rows = 37usize;
    let k_dim = 2 * IQ1S_QK;
    let experts = 3usize;

    let expert_raws: Vec<Vec<u8>> = (0..experts)
        .map(|e| synthetic_iq1s_raw(rows, k_dim, e * 7 + 1))
        .collect();
    let x: Vec<f32> = (0..k_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let expected: Vec<f32> = expert_raws
        .iter()
        .flat_map(|raw| {
            let w = inkwell_gguf::dequantize(
                inkwell_gguf::GgmlType::Iq1S,
                raw,
                u64::try_from(rows * k_dim).expect("fits u64"),
            )
            .expect("cpu dequant synthetic iq1_s rows");
            (0..rows)
                .map(|r| {
                    w[r * k_dim..(r + 1) * k_dim]
                        .iter()
                        .zip(&x)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let metal = MetalBackend::new();
    let expert_bytes: Vec<std::sync::Arc<inkwell_core::GpuBytes>> = expert_raws
        .iter()
        .map(|raw| std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(raw)))
        .collect();
    // SAFETY: `expert_bytes` outlives every use of the registered buffers.
    let ws: Vec<_> = expert_bytes
        .iter()
        .map(|raw| unsafe { metal.gpu.register_no_copy_buffer(raw) })
        .collect();
    let x_buf = metal.gpu.buffer(&x);
    let k_buf = metal.gpu.buffer(&[u32::try_from(k_dim).unwrap()]);
    let n_buf = metal.gpu.buffer(&[u32::try_from(rows).unwrap()]);
    let count_buf = metal.gpu.buffer(&[u32::try_from(experts).unwrap()]);

    for (name, nr0) in [
        ("gemv_iq1s_llamacpp_r1", 1usize),
        ("gemv_iq1s_llamacpp_r2", 2),
        ("gemv_iq1s_llamacpp_r4", 4),
        // The staged-codebook twin, at the same `simdgroups_for` size the
        // routed dispatch site uses, so this test covers the geometry
        // production actually runs.
        ("gemv_iq1s_llamacpp_r4_staged", 4),
    ] {
        let pipeline = metal.gpu.pipeline(name);
        let simdgroups = simdgroups_for(&pipeline);
        let groups = rows.div_ceil(simdgroups * nr0);
        let y: gpu::Buffer<f32> = metal.gpu.alloc(experts * rows);
        metal.gpu.run_labeled("iq1s_llamacpp_test", |enc| {
            let mut bufs = vec![&*x_buf.raw];
            for slot in 0..8 {
                bufs.push(&*ws[slot.min(experts - 1)].raw);
            }
            bufs.push(&*y.raw);
            bufs.push(&*k_buf.raw);
            bufs.push(&*n_buf.raw);
            bufs.push(&*count_buf.raw);
            gpu::dispatch(
                enc,
                &pipeline,
                &bufs,
                gpu::size(groups, experts),
                gpu::size(simdgroups * 32, 1),
            );
        });
        for (i, (a, b)) in expected.iter().zip(y.as_slice()).enumerate() {
            assert!(
                (a - b).abs() <= a.abs() * 1e-4 + 1e-2,
                "{name} expert {} row {}: {b} != CPU dequant {a}",
                i / rows,
                i % rows
            );
        }
    }
}

/// `gemv_qkv_q5k_llamacpp_r4` must agree with `inkwell_gguf::dequantize`
/// on all three of its concatenated row ranges. `n_q` and `n_kv` are
/// chosen so that a simdgroup's four rows straddle BOTH the Q/K and the
/// K/V boundary and so the last simdgroup runs short — the three ways a
/// concatenated row space can go wrong that a single-matrix test cannot
/// reach.
#[test]
#[ignore = "requires a Metal device"]
#[allow(clippy::cast_precision_loss)]
fn qkv_q5k_llamacpp_port_matches_cpu_dequant() {
    let n_q = 37usize;
    let n_kv = 13usize;
    let k_dim = 3 * Q5K_QK;
    // 37 + 13 + 13 = 63: rows 36-39 straddle Q/K, rows 48-51 straddle
    // K/V, and the final simdgroup covers rows 60-63 with 63 out of range.
    let raws = [
        synthetic_q5k(n_q, k_dim, 1),
        synthetic_q5k(n_kv, k_dim, 2),
        synthetic_q5k(n_kv, k_dim, 3),
    ];
    let x: Vec<f32> = (0..k_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let expected: Vec<Vec<f32>> = raws
        .iter()
        .zip([n_q, n_kv, n_kv])
        .map(|(raw, rows)| {
            let w = inkwell_gguf::dequantize(
                inkwell_gguf::GgmlType::Q5K,
                raw,
                u64::try_from(rows * k_dim).expect("fits u64"),
            )
            .expect("cpu dequant synthetic q5_k rows");
            (0..rows)
                .map(|r| {
                    w[r * k_dim..(r + 1) * k_dim]
                        .iter()
                        .zip(&x)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                })
                .collect()
        })
        .collect();

    let metal = MetalBackend::new();
    let bytes: Vec<_> = raws
        .iter()
        .map(|r| std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(r)))
        .collect();
    // SAFETY: `bytes` outlives every use of the registered buffers.
    let ws: Vec<_> = bytes
        .iter()
        .map(|b| unsafe { metal.gpu.register_no_copy_buffer(b) })
        .collect();
    let x_buf = metal.gpu.buffer(&x);
    let ys: Vec<gpu::Buffer<f32>> = [n_q, n_kv, n_kv]
        .iter()
        .map(|&n| metal.gpu.alloc(n))
        .collect();
    let k_buf = metal.gpu.buffer(&[u32::try_from(k_dim).unwrap()]);
    let n_q_buf = metal.gpu.buffer(&[u32::try_from(n_q).unwrap()]);
    let n_kv_buf = metal.gpu.buffer(&[u32::try_from(n_kv).unwrap()]);

    let pipeline = metal.gpu.pipeline("gemv_qkv_q5k_llamacpp_r4");
    let simdgroups = simdgroups_for(&pipeline);
    let groups = (n_q + 2 * n_kv).div_ceil(simdgroups * LCPP_ROWS_PER_SIMDGROUP);
    metal.gpu.run_labeled("qkv_q5k_llamacpp_test", |enc| {
        gpu::dispatch(
            enc,
            &pipeline,
            &[
                &x_buf.raw,
                &ws[0].raw,
                &ws[1].raw,
                &ws[2].raw,
                &ys[0].raw,
                &ys[1].raw,
                &ys[2].raw,
                &k_buf.raw,
                &n_q_buf.raw,
                &n_kv_buf.raw,
            ],
            gpu::size(groups, 1),
            gpu::size(simdgroups * 32, 1),
        );
    });

    for (which, (want, got)) in expected.iter().zip(&ys).enumerate() {
        for (i, (a, b)) in want.iter().zip(got.as_slice()).enumerate() {
            assert!(
                (a - b).abs() <= a.abs() * 1e-4 + 1e-2,
                "merged QKV Q5_K, matrix {which} row {i}: {b} != CPU dequant {a}"
            );
        }
    }
}

/// Diagnostic: the three ways to compute a decode step's Q/K/V
/// projections, at Inkling's real shape, on synthetic weights.
///
/// The question this settles is item 2 of the wiring plan: now that the
/// per-weight GEMV is ~3.8x faster, is the merged kernel still worth
/// having, or do three back-to-back `_r4` dispatches in one command
/// buffer (marginal dispatch cost ~4us, measured earlier) cover it?
///
/// Same timing method as `diagnostic_gemv_bandwidth_ours_vs_llamacpp`:
/// `REPS` repetitions in one command buffer, GPU-reported execution time,
/// best of `ROUNDS`. Asserts nothing — run with `--nocapture`.
#[test]
#[ignore = "diagnostic only — needs a Metal device"]
#[allow(clippy::cast_precision_loss)]
fn diagnostic_qkv_merged_vs_split() {
    const REPS: usize = 16;
    const ROUNDS: usize = 20;
    const WARMUP: usize = 3;

    // Inkling decode: hidden 4096, Q 4096 rows, GQA K/V 1024 rows each.
    let k_dim = 4096usize;
    let n_q = 4096usize;
    let n_kv = 1024usize;
    let metal = MetalBackend::new();
    let gpu_us = std::cell::Cell::new(0u64);

    let raws = [
        synthetic_q5k(n_q, k_dim, 1),
        synthetic_q5k(n_kv, k_dim, 2),
        synthetic_q5k(n_kv, k_dim, 3),
    ];
    let mb = raws.iter().map(Vec::len).sum::<usize>() as f64 / 1e6;
    let bytes: Vec<_> = raws
        .iter()
        .map(|r| std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(r)))
        .collect();
    // SAFETY: `bytes` outlives every dispatch below.
    let ws: Vec<_> = bytes
        .iter()
        .map(|b| unsafe { metal.gpu.register_no_copy_buffer(b) })
        .collect();
    let x: Vec<f32> = (0..k_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let x_buf = metal.gpu.buffer(&x);
    let ys: Vec<gpu::Buffer<f32>> = [n_q, n_kv, n_kv]
        .iter()
        .map(|&n| metal.gpu.alloc(n))
        .collect();
    let k_buf = metal.gpu.buffer(&[u32::try_from(k_dim).unwrap()]);
    let n_q_buf = metal.gpu.buffer(&[u32::try_from(n_q).unwrap()]);
    let n_kv_buf = metal.gpu.buffer(&[u32::try_from(n_kv).unwrap()]);
    let n_bufs: Vec<gpu::Buffer<u32>> = [n_q, n_kv, n_kv]
        .iter()
        .map(|&n| metal.gpu.buffer(&[u32::try_from(n).unwrap()]))
        .collect();

    let time = |body: &dyn Fn(
        &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>,
    )| {
        for _ in 0..WARMUP {
            metal.gpu.run(body);
        }
        let mut best = u64::MAX;
        for _ in 0..ROUNDS {
            metal
                .gpu
                .run_profiled("bench", body, |_| {}, |_| {}, |us| gpu_us.set(us), |_| {});
            best = best.min(gpu_us.get());
        }
        best as f64 / 1000.0 / REPS as f64
    };

    println!("\nQ/K/V at k={k_dim}, n_q={n_q}, n_kv={n_kv} ({mb:.2}MB of weights)");
    println!("{:<34} {:>9} {:>9}", "variant", "ms/token", "GB/s");

    let merged_bufs = || -> Vec<&objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>> {
        vec![
            &x_buf.raw,
            &ws[0].raw,
            &ws[1].raw,
            &ws[2].raw,
            &ys[0].raw,
            &ys[1].raw,
            &ys[2].raw,
            &k_buf.raw,
            &n_q_buf.raw,
            &n_kv_buf.raw,
        ]
    };

    let report = |name: &str, ms: f64| {
        println!("{name:<34} {ms:>9.4} {:>9.1}", mb / ms);
    };

    // (a) The kernel production used before this change.
    let ours = &metal.gemm_qkv_q5k_simd_pipeline;
    let sg_ours = simdgroups_for(ours);
    let groups_ours = (n_q + 2 * n_kv).div_ceil(sg_ours);
    let ms = time(&|enc| {
        for _ in 0..REPS {
            gpu::dispatch(
                enc,
                ours,
                &merged_bufs(),
                gpu::size(groups_ours, 1),
                gpu::size(sg_ours * 32, 1),
            );
        }
    });
    report("ours:gemm_qkv_q5k_fused_simd", ms);

    // (b) The ported merged kernel: one staging pass serves rows drawn
    // from all three weights.
    let merged = metal.gpu.pipeline("gemv_qkv_q5k_llamacpp_r4");
    let sg_m = simdgroups_for(&merged);
    let groups_m = (n_q + 2 * n_kv).div_ceil(sg_m * LCPP_ROWS_PER_SIMDGROUP);
    let ms = time(&|enc| {
        for _ in 0..REPS {
            gpu::dispatch(
                enc,
                &merged,
                &merged_bufs(),
                gpu::size(groups_m, 1),
                gpu::size(sg_m * 32, 1),
            );
        }
    });
    report("lcpp:merged_r4", ms);

    // (c) Three separate `_r4` dispatches in the same command buffer —
    // the smaller diff, since item 1 already routes the per-weight path.
    let split = &metal.gemv_q5k_llamacpp_pipeline;
    let grids: Vec<(usize, usize)> = [n_q, n_kv, n_kv]
        .iter()
        .map(|&n| {
            LcppGemv {
                pipeline: split,
                rows_per_simdgroup: LCPP_ROWS_PER_SIMDGROUP,
            }
            .grid(n)
        })
        .collect();
    let ms = time(&|enc| {
        for _ in 0..REPS {
            for i in 0..3 {
                gpu::dispatch(
                    enc,
                    split,
                    &[
                        &x_buf.raw,
                        &ws[i].raw,
                        &ys[i].raw,
                        &k_buf.raw,
                        &n_bufs[i].raw,
                    ],
                    gpu::size(grids[i].1, 1),
                    gpu::size(grids[i].0, 1),
                );
            }
        }
    });
    report("lcpp:3x separate _r4", ms);
}

/// Diagnostic: every kernel `attn_projections` encodes into Inkling's
/// `attn_qkv` command buffer, at the real decode shapes, one line each.
///
/// M7 attribution left ~54 ms/token of GPU execution on the `attn_qkv`
/// stage against 4.6 ms/token of merged Q/K/V GEMV — i.e. ~50 ms
/// unexplained. The stage's command buffer holds exactly two things per
/// layer: the merged Q/K/V dispatch and the *fifth* projection, `attn_r`
/// (`[4096, 512]` `Q8_0`), which `resolve_projection_group` routes to
/// `gemm_batch_q8_0_fused` — one thread per output row, so 512 threads,
/// which is a **single threadgroup** on one GPU core, each thread walking
/// 4096 weights a byte at a time. This prints that kernel next to the
/// alternatives at the same shape.
///
/// Same timing method as `diagnostic_qkv_merged_vs_split`: `REPS`
/// repetitions in one command buffer, GPU-reported execution time, best
/// of `ROUNDS`. `ms/token` is `ms/dispatch * 42` layers. Asserts nothing
/// — run with `--nocapture`.
#[test]
#[ignore = "diagnostic only — needs a Metal device"]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn diagnostic_attn_qkv_stage_kernels() {
    const REPS: usize = 16;
    const ROUNDS: usize = 20;
    const WARMUP: usize = 3;
    const LAYERS: f64 = 42.0;

    // Inkling decode: hidden 4096, Q 4096 rows, GQA K/V 1024 rows each,
    // and R `H * d_rel` = 32 * 16 = 512 rows.
    let k_dim = 4096usize;
    let n_q = 4096usize;
    let n_kv = 1024usize;
    let n_r = 512usize;
    let metal = MetalBackend::new();
    let gpu_us = std::cell::Cell::new(0u64);

    let qkv_raws = [
        synthetic_q5k(n_q, k_dim, 1),
        synthetic_q5k(n_kv, k_dim, 2),
        synthetic_q5k(n_kv, k_dim, 3),
    ];
    let r_raw = synthetic_q8_0_seeded(n_r, k_dim, 4);
    let qkv_mb = qkv_raws.iter().map(Vec::len).sum::<usize>() as f64 / 1e6;
    let r_mb = r_raw.len() as f64 / 1e6;
    let qkv_bytes: Vec<_> = qkv_raws
        .iter()
        .map(|r| std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(r)))
        .collect();
    let r_bytes = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&r_raw));
    // SAFETY: `qkv_bytes`/`r_bytes` outlive every dispatch below.
    let ws: Vec<_> = qkv_bytes
        .iter()
        .map(|b| unsafe { metal.gpu.register_no_copy_buffer(b) })
        .collect();
    // SAFETY: as above.
    let wr = unsafe { metal.gpu.register_no_copy_buffer(&r_bytes) };

    let x: Vec<f32> = (0..k_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let x_buf = metal.gpu.buffer(&x);
    let ys: Vec<gpu::Buffer<f32>> = [n_q, n_kv, n_kv]
        .iter()
        .map(|&n| metal.gpu.alloc(n))
        .collect();
    let y_r: gpu::Buffer<f32> = metal.gpu.alloc(n_r);
    let k_buf = metal.gpu.buffer(&[u32::try_from(k_dim).unwrap()]);
    let n_q_buf = metal.gpu.buffer(&[u32::try_from(n_q).unwrap()]);
    let n_kv_buf = metal.gpu.buffer(&[u32::try_from(n_kv).unwrap()]);
    let rows_r_buf = metal.gpu.buffer(&[u32::try_from(n_r).unwrap()]);

    let time = |body: &dyn Fn(
        &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>,
    )| {
        for _ in 0..WARMUP {
            metal.gpu.run(body);
        }
        let mut best = u64::MAX;
        for _ in 0..ROUNDS {
            metal
                .gpu
                .run_profiled("bench", body, |_| {}, |_| {}, |us| gpu_us.set(us), |_| {});
            best = best.min(gpu_us.get());
        }
        best as f64 / 1000.0 / REPS as f64
    };
    let report = |name: &str, ms: f64, mb: f64| {
        println!(
            "{name:<38} {ms:>10.4} {:>10.2} {:>9.1}",
            ms * LAYERS,
            mb / ms
        );
    };

    println!("\nattn_qkv stage, Inkling decode shapes (k={k_dim}, rows=1)");
    println!(
        "{:<38} {:>10} {:>10} {:>9}",
        "kernel", "ms/layer", "ms/token", "GB/s"
    );

    let r_bufs = || -> Vec<&objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>> {
        vec![&x_buf.raw, &wr.raw, &y_r.raw, &k_buf.raw, &rows_r_buf.raw]
    };

    // (a) attn_r exactly as production encodes it today: the batched
    // scalar kernel, `threads_per_group = min(maxTotalThreads, n)` and
    // `n.div_ceil(that)` groups — which at n=512 is ONE threadgroup.
    let prod = &metal.gemm_batch_q8zero_pipeline;
    let tpg = prod.maxTotalThreadsPerThreadgroup().max(1).min(n_r).max(1);
    let groups = n_r.div_ceil(tpg);
    println!("  (production attn_r grid: {groups} threadgroups x {tpg} threads)");
    let ms = time(&|enc| {
        for _ in 0..REPS {
            gpu::dispatch(
                enc,
                prod,
                &r_bufs(),
                gpu::size(groups, 1),
                gpu::size(tpg, 1),
            );
        }
    });
    report("attn_r ours:gemm_batch_q8_0_fused", ms, r_mb);

    // (b) The same scalar body, but one thread per row spread over the
    // whole grid instead of one threadgroup: separates "scalar kernel"
    // from "one core".
    let plain = &metal.gemv_q8zero_pipeline;
    let ms = time(&|enc| {
        for _ in 0..REPS {
            gpu::dispatch(
                enc,
                plain,
                &r_bufs(),
                gpu::size(n_r / 32, 1),
                gpu::size(32, 1),
            );
        }
    });
    report("attn_r ours:gemv_q8_0_fused (32/tg)", ms, r_mb);

    // (c)/(d) The llama.cpp-derived port already in the tree, unused by
    // any production path: simdgroup per row group, staged activations.
    for (name, nr0) in [
        ("gemv_q8_0_llamacpp_r2", 2usize),
        ("gemv_q8_0_llamacpp_r4", 4),
    ] {
        let pipeline = metal.gpu.pipeline(name);
        let sg = simdgroups_for(&pipeline);
        let g = n_r.div_ceil(sg * nr0);
        let ms = time(&|enc| {
            for _ in 0..REPS {
                gpu::dispatch(
                    enc,
                    &pipeline,
                    &r_bufs(),
                    gpu::size(g, 1),
                    gpu::size(sg * 32, 1),
                );
            }
        });
        report(&format!("attn_r lcpp:{name}"), ms, r_mb);
    }

    // (e) The merged Q/K/V dispatch that shares the command buffer, for
    // scale: this is the 0.11 ms/layer M6 measured.
    let merged = metal.gpu.pipeline("gemv_qkv_q5k_llamacpp_r4");
    let sg_m = simdgroups_for(&merged);
    let groups_m = (n_q + 2 * n_kv).div_ceil(sg_m * LCPP_ROWS_PER_SIMDGROUP);
    let merged_bufs = || -> Vec<&objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>> {
        vec![
            &x_buf.raw,
            &ws[0].raw,
            &ws[1].raw,
            &ws[2].raw,
            &ys[0].raw,
            &ys[1].raw,
            &ys[2].raw,
            &k_buf.raw,
            &n_q_buf.raw,
            &n_kv_buf.raw,
        ]
    };
    let ms = time(&|enc| {
        for _ in 0..REPS {
            gpu::dispatch(
                enc,
                &merged,
                &merged_bufs(),
                gpu::size(groups_m, 1),
                gpu::size(sg_m * 32, 1),
            );
        }
    });
    report("qkv lcpp:merged_r4", ms, qkv_mb);

    // (f)/(g) The whole command buffer, before and after: merged Q/K/V
    // plus attn_r on the production kernel, then on the port.
    let ms = time(&|enc| {
        for _ in 0..REPS {
            gpu::dispatch(
                enc,
                &merged,
                &merged_bufs(),
                gpu::size(groups_m, 1),
                gpu::size(sg_m * 32, 1),
            );
            gpu::dispatch(
                enc,
                prod,
                &r_bufs(),
                gpu::size(groups, 1),
                gpu::size(tpg, 1),
            );
        }
    });
    report("STAGE today (merged + gemm_batch)", ms, qkv_mb + r_mb);

    let lcpp_r = metal.gpu.pipeline("gemv_q8_0_llamacpp_r2");
    let sg_r = simdgroups_for(&lcpp_r);
    let g_r = n_r.div_ceil(sg_r * LCPP_Q8_0_ROWS_PER_SIMDGROUP);
    let ms = time(&|enc| {
        for _ in 0..REPS {
            gpu::dispatch(
                enc,
                &merged,
                &merged_bufs(),
                gpu::size(groups_m, 1),
                gpu::size(sg_m * 32, 1),
            );
            gpu::dispatch(
                enc,
                &lcpp_r,
                &r_bufs(),
                gpu::size(g_r, 1),
                gpu::size(sg_r * 32, 1),
            );
        }
    });
    report("STAGE ported (merged + lcpp_r2)", ms, qkv_mb + r_mb);

    // The measurement above amortises one command buffer over `REPS`
    // layers. Production commits one command buffer PER LAYER, so
    // whatever `GPUEndTime - GPUStartTime` charges a command buffer for
    // existing is paid 42 times a token, not once. Same dispatches, one
    // commit each.
    let one_per_cb = |body: &dyn Fn(
        &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>,
    )| {
        for _ in 0..WARMUP {
            metal.gpu.run(body);
        }
        let mut best = f64::MAX;
        for _ in 0..ROUNDS {
            let mut total = 0u64;
            for _ in 0..REPS {
                metal
                    .gpu
                    .run_profiled("bench", body, |_| {}, |_| {}, |us| gpu_us.set(us), |_| {});
                total += gpu_us.get();
            }
            best = best.min(total as f64 / 1000.0 / REPS as f64);
        }
        best
    };
    let ms = one_per_cb(&|enc| {
        gpu::dispatch(
            enc,
            &merged,
            &merged_bufs(),
            gpu::size(groups_m, 1),
            gpu::size(sg_m * 32, 1),
        );
        gpu::dispatch(
            enc,
            prod,
            &r_bufs(),
            gpu::size(groups, 1),
            gpu::size(tpg, 1),
        );
    });
    report("STAGE today, 1 CB per layer", ms, qkv_mb + r_mb);

    let ms = one_per_cb(&|enc| {
        gpu::dispatch(
            enc,
            &merged,
            &merged_bufs(),
            gpu::size(groups_m, 1),
            gpu::size(sg_m * 32, 1),
        );
        gpu::dispatch(
            enc,
            &lcpp_r,
            &r_bufs(),
            gpu::size(g_r, 1),
            gpu::size(sg_r * 32, 1),
        );
    });
    report("STAGE ported, 1 CB per layer", ms, qkv_mb + r_mb);

    let ms = one_per_cb(&|enc| {
        gpu::dispatch(
            enc,
            &merged,
            &merged_bufs(),
            gpu::size(groups_m, 1),
            gpu::size(sg_m * 32, 1),
        );
    });
    report("merged alone, 1 CB per layer", ms, qkv_mb);

    let ms = one_per_cb(&|_enc| {});
    report("EMPTY CB (fixed GPU cost)", ms, 0.0);
}

/// Diagnostic: the same `attn_qkv` stage as
/// `diagnostic_attn_qkv_stage_kernels`, but **cold** — every repetition
/// reads a *different* weight set, as the real layer loop does.
///
/// The warm variant repeats one 19.5 MB weight set 16 times inside one
/// command buffer. That set fits the M1 Pro's 24 MB system level cache
/// whole, so 15 of the 16 repetitions never touch DRAM and the reported
/// GB/s is a cache figure, not a memory figure. Production walks 42
/// *distinct* weight sets (820 MB/token), none of which can be resident
/// when the next one is read. `SETS` distinct sets, one per repetition,
/// reproduces that.
///
/// Read the two together: the warm run ranks kernel *structure*, this
/// one says what the structure is worth once the bytes have to come from
/// memory. Asserts nothing — run with `--nocapture`.
#[test]
#[ignore = "diagnostic only — needs a Metal device and ~320 MB"]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn diagnostic_attn_qkv_stage_cold() {
    const SETS: usize = 16;
    const ROUNDS: usize = 10;
    const WARMUP: usize = 2;
    const LAYERS: f64 = 42.0;

    let k_dim = 4096usize;
    let n_q = 4096usize;
    let n_kv = 1024usize;
    let n_r = 512usize;
    let metal = MetalBackend::new();
    let gpu_us = std::cell::Cell::new(0u64);

    // One `(q, k, v, r)` set per repetition, each with its own bytes, so
    // no repetition can be served out of the last one's cache lines.
    let mut set_bytes = Vec::with_capacity(SETS);
    for s in 0..SETS {
        set_bytes.push([
            std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&synthetic_q5k(
                n_q,
                k_dim,
                4 * s + 1,
            ))),
            std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&synthetic_q5k(
                n_kv,
                k_dim,
                4 * s + 2,
            ))),
            std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&synthetic_q5k(
                n_kv,
                k_dim,
                4 * s + 3,
            ))),
            std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&synthetic_q8_0_seeded(
                n_r,
                k_dim,
                4 * s + 4,
            ))),
        ]);
    }
    let qkv_mb = set_bytes[0][..3]
        .iter()
        .map(|b| b.as_slice().len())
        .sum::<usize>() as f64
        / 1e6;
    let r_mb = set_bytes[0][3].as_slice().len() as f64 / 1e6;
    // SAFETY: `set_bytes` outlives every dispatch below.
    let sets: Vec<[gpu::Buffer<u8>; 4]> = set_bytes
        .iter()
        .map(|s| {
            s.each_ref()
                .map(|b| unsafe { metal.gpu.register_no_copy_buffer(b) })
        })
        .collect();

    let x: Vec<f32> = (0..k_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let x_buf = metal.gpu.buffer(&x);
    let ys: Vec<gpu::Buffer<f32>> = [n_q, n_kv, n_kv]
        .iter()
        .map(|&n| metal.gpu.alloc(n))
        .collect();
    let y_r: gpu::Buffer<f32> = metal.gpu.alloc(n_r);
    let k_buf = metal.gpu.buffer(&[u32::try_from(k_dim).unwrap()]);
    let n_q_buf = metal.gpu.buffer(&[u32::try_from(n_q).unwrap()]);
    let n_kv_buf = metal.gpu.buffer(&[u32::try_from(n_kv).unwrap()]);
    let rows_r_buf = metal.gpu.buffer(&[u32::try_from(n_r).unwrap()]);

    let time = |body: &dyn Fn(
        &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>,
    )| {
        for _ in 0..WARMUP {
            metal.gpu.run(body);
        }
        let mut best = u64::MAX;
        for _ in 0..ROUNDS {
            metal
                .gpu
                .run_profiled("bench", body, |_| {}, |_| {}, |us| gpu_us.set(us), |_| {});
            best = best.min(gpu_us.get());
        }
        best as f64 / 1000.0 / SETS as f64
    };
    let report = |name: &str, ms: f64, mb: f64| {
        println!(
            "{name:<38} {ms:>10.4} {:>10.2} {:>9.1}",
            ms * LAYERS,
            mb / ms
        );
    };

    println!("\nattn_qkv stage COLD ({SETS} distinct weight sets, k={k_dim}, rows=1)");
    println!(
        "{:<38} {:>10} {:>10} {:>9}",
        "kernel", "ms/layer", "ms/token", "GB/s"
    );

    let merged = metal.gpu.pipeline("gemv_qkv_q5k_llamacpp_r4");
    let sg_m = simdgroups_for(&merged);
    let groups_m = (n_q + 2 * n_kv).div_ceil(sg_m * LCPP_ROWS_PER_SIMDGROUP);
    let encode_merged =
        |enc: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>,
         s: &[gpu::Buffer<u8>; 4]| {
            gpu::dispatch(
                enc,
                &merged,
                &[
                    &x_buf.raw,
                    &s[0].raw,
                    &s[1].raw,
                    &s[2].raw,
                    &ys[0].raw,
                    &ys[1].raw,
                    &ys[2].raw,
                    &k_buf.raw,
                    &n_q_buf.raw,
                    &n_kv_buf.raw,
                ],
                gpu::size(groups_m, 1),
                gpu::size(sg_m * 32, 1),
            );
        };

    let prod = &metal.gemm_batch_q8zero_pipeline;
    let tpg = prod.maxTotalThreadsPerThreadgroup().max(1).min(n_r).max(1);
    let groups = n_r.div_ceil(tpg);
    let lcpp_r = metal.gpu.pipeline("gemv_q8_0_llamacpp_r2");
    let sg_r = simdgroups_for(&lcpp_r);
    let g_r = n_r.div_ceil(sg_r * LCPP_Q8_0_ROWS_PER_SIMDGROUP);

    let ms = time(&|enc| {
        for s in &sets {
            encode_merged(enc, s);
        }
    });
    report("qkv lcpp:merged_r4", ms, qkv_mb);

    let ms = time(&|enc| {
        for s in &sets {
            gpu::dispatch(
                enc,
                prod,
                &[&x_buf.raw, &s[3].raw, &y_r.raw, &k_buf.raw, &rows_r_buf.raw],
                gpu::size(groups, 1),
                gpu::size(tpg, 1),
            );
        }
    });
    report("attn_r ours:gemm_batch_q8_0_fused", ms, r_mb);

    let ms = time(&|enc| {
        for s in &sets {
            gpu::dispatch(
                enc,
                &lcpp_r,
                &[&x_buf.raw, &s[3].raw, &y_r.raw, &k_buf.raw, &rows_r_buf.raw],
                gpu::size(g_r, 1),
                gpu::size(sg_r * 32, 1),
            );
        }
    });
    report("attn_r lcpp:gemv_q8_0_llamacpp_r2", ms, r_mb);

    let ms = time(&|enc| {
        for s in &sets {
            encode_merged(enc, s);
            gpu::dispatch(
                enc,
                prod,
                &[&x_buf.raw, &s[3].raw, &y_r.raw, &k_buf.raw, &rows_r_buf.raw],
                gpu::size(groups, 1),
                gpu::size(tpg, 1),
            );
        }
    });
    report("STAGE today (merged + gemm_batch)", ms, qkv_mb + r_mb);

    let ms = time(&|enc| {
        for s in &sets {
            encode_merged(enc, s);
            gpu::dispatch(
                enc,
                &lcpp_r,
                &[&x_buf.raw, &s[3].raw, &y_r.raw, &k_buf.raw, &rows_r_buf.raw],
                gpu::size(g_r, 1),
                gpu::size(sg_r * 32, 1),
            );
        }
    });
    report("STAGE ported (merged + lcpp_r2)", ms, qkv_mb + r_mb);
}

/// The llama.cpp-derived `Q6_K` GEMV (`gemv_q6k_llamacpp_r{1,2,4}`, see
/// `gemv_q6k.metal`) must agree with `inkwell_gguf::dequantize`, same
/// contract and same shape choice as
/// `q5k_llamacpp_port_matches_cpu_dequant`: `rows` coprime with every
/// `simdgroups * nr0` tiling so the tail guard runs, and `k_dim` spanning
/// three super-blocks so the `i += 2` block stride wraps unevenly.
#[test]
#[ignore = "requires a Metal device"]
#[allow(clippy::cast_precision_loss)]
fn q6k_llamacpp_port_matches_cpu_dequant() {
    let rows = 37usize;
    let k_dim = 3 * Q6K_QK;
    let raw = synthetic_q6k(rows, k_dim, 5);
    let w_cpu = inkwell_gguf::dequantize(
        inkwell_gguf::GgmlType::Q6K,
        &raw,
        u64::try_from(rows * k_dim).expect("fits u64"),
    )
    .expect("cpu dequant synthetic q6_k rows");
    let x: Vec<f32> = (0..k_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let expected: Vec<f32> = (0..rows)
        .map(|r| {
            w_cpu[r * k_dim..(r + 1) * k_dim]
                .iter()
                .zip(&x)
                .map(|(a, b)| a * b)
                .sum::<f32>()
        })
        .collect();

    let metal = MetalBackend::new();
    let bytes = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw));
    // SAFETY: `bytes` outlives every use of the registered buffer.
    let w = unsafe { metal.gpu.register_no_copy_buffer(&bytes) };
    let x_buf = metal.gpu.buffer(&x);
    let k_buf = metal.gpu.buffer(&[u32::try_from(k_dim).unwrap()]);
    let n_buf = metal.gpu.buffer(&[u32::try_from(rows).unwrap()]);

    for (name, nr0) in [
        ("gemv_q6k_llamacpp_r1", 1usize),
        ("gemv_q6k_llamacpp_r2", 2),
        ("gemv_q6k_llamacpp_r4", 4),
    ] {
        let pipeline = metal.gpu.pipeline(name);
        let simdgroups = simdgroups_for(&pipeline);
        let groups = rows.div_ceil(simdgroups * nr0);
        let y: gpu::Buffer<f32> = metal.gpu.alloc(rows);
        metal.gpu.run_labeled("q6k_llamacpp_test", |enc| {
            gpu::dispatch(
                enc,
                &pipeline,
                &[&x_buf.raw, &w.raw, &y.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(groups, 1),
                gpu::size(simdgroups * 32, 1),
            );
        });
        for (i, (a, b)) in expected.iter().zip(y.as_slice()).enumerate() {
            assert!(
                (a - b).abs() <= a.abs() * 1e-4 + 1e-2,
                "{name} row {i}: llama.cpp-derived Q6_K GEMV {b} != CPU dequant {a}"
            );
        }
    }
}

/// The routing contract for the llama.cpp-derived GEMVs, which no
/// numerical test can catch: they are `rows == 1` only, because each
/// spends the grid's row axis on its OUTPUT row range and has no batch
/// dimension left. A `rows > 1` caller handed one would silently compute
/// the first input row for every position — right shape, wrong numbers,
/// no error.
///
/// Also pins which formats have a port at all, against a backend that has
/// opted in explicitly — the opt-in is per instance, so this test sets it
/// rather than inheriting a process-wide default. The complementary
/// guarantee, that a DEFAULT backend routes nothing to the ports, is
/// `default_backend_routes_every_format_to_the_stable_kernels`.
#[test]
#[ignore = "requires a Metal device"]
fn lcpp_gemv_routing_is_rows_one_only() {
    let mut metal = MetalBackend::new();
    metal.set_llamacpp_kernels(true);
    let ported = [
        inkwell_gguf::GgmlType::Q5K,
        inkwell_gguf::GgmlType::Q6K,
        inkwell_gguf::GgmlType::Q8_0,
    ];
    for ty in ported {
        assert!(
            metal.lcpp_gemv_for(ty, 1).is_some(),
            "{ty:?} at rows == 1 must route to the port once opted in"
        );
        for rows in [0usize, 2, 3, 8] {
            assert!(
                metal.lcpp_gemv_for(ty, rows).is_none(),
                "{ty:?} must never route to a rows == 1 kernel at rows {rows}"
            );
        }
    }
    // Formats with no port keep their own kernels at every row count.
    for ty in [
        inkwell_gguf::GgmlType::Q2K,
        inkwell_gguf::GgmlType::Q3K,
        inkwell_gguf::GgmlType::Q4K,
        inkwell_gguf::GgmlType::Iq2Xxs,
    ] {
        for rows in [1usize, 2] {
            assert!(
                metal.lcpp_gemv_for(ty, rows).is_none(),
                "{ty:?} has no ported GEMV but routed to one at rows {rows}"
            );
        }
    }
    // The grid must cover every output row, tails included.
    if let Some(lc) = metal.lcpp_gemv_for(inkwell_gguf::GgmlType::Q5K, 1) {
        for n in [1usize, 7, 4096, 6144, 12289] {
            let (threads, groups) = lc.grid(n);
            assert!(
                groups * (threads / 32) * lc.rows_per_simdgroup >= n,
                "grid for n={n} covers only {} rows",
                groups * (threads / 32) * lc.rows_per_simdgroup
            );
        }
    }
}

/// A DEFAULT `MetalBackend` must route every format, every shape and
/// every grouped path to the kernels this crate grew — the bit-stable
/// ones.
///
/// This is the guarantee North-Mini depends on. The ported kernels
/// reassociate the dot product, which flipped a near-tied argmax on one
/// of its four benchmark prompts, so the opt-in has to be something a
/// caller performs deliberately and never something it inherits from a
/// process-wide default or a stray environment variable. A regression
/// that made the ports the default would be invisible to every numerical
/// test in this file — they all pass under both settings — and would
/// surface only as changed generated text.
#[test]
#[ignore = "requires a Metal device"]
fn default_backend_routes_every_format_to_the_stable_kernels() {
    let metal = MetalBackend::new();
    assert!(
        !metal.llamacpp_kernels(),
        "a default MetalBackend must not have the llama.cpp kernels on"
    );
    for ty in [
        inkwell_gguf::GgmlType::Q2K,
        inkwell_gguf::GgmlType::Q3K,
        inkwell_gguf::GgmlType::Q4K,
        inkwell_gguf::GgmlType::Q5K,
        inkwell_gguf::GgmlType::Q6K,
        inkwell_gguf::GgmlType::Q8_0,
        inkwell_gguf::GgmlType::Iq1S,
        inkwell_gguf::GgmlType::Iq2Xxs,
        inkwell_gguf::GgmlType::Iq3Xxs,
        inkwell_gguf::GgmlType::Iq4Xs,
    ] {
        for rows in [1usize, 2, 8] {
            assert!(
                metal.lcpp_gemv_for(ty, rows).is_none(),
                "default backend routed {ty:?} at rows {rows} to a ported GEMV"
            );
        }
        assert!(
            metal.lcpp_grouped4_for(ty).is_none(),
            "default backend routed {ty:?} to a ported grouped-4 GEMV"
        );
    }
    // The merged Q/K/V choice is not an `Option`, so it is checked by
    // identity against the kernel it must still pick.
    let (pipeline, ..) = metal.qkv_q5k_merged(4096, 1024);
    assert!(
        std::ptr::eq(
            std::ptr::from_ref(&**pipeline),
            std::ptr::from_ref(&*metal.gemm_qkv_q5k_simd_pipeline)
        ),
        "default backend picked the ported merged QKV kernel"
    );

    // And the opt-in genuinely changes all three, so the assertions above
    // are pinning a real switch rather than a dead field.
    let mut opted_in = MetalBackend::new();
    opted_in.set_llamacpp_kernels(true);
    assert!(
        opted_in
            .lcpp_gemv_for(inkwell_gguf::GgmlType::Q5K, 1)
            .is_some()
    );
    assert!(
        opted_in
            .lcpp_grouped4_for(inkwell_gguf::GgmlType::Q5K)
            .is_some()
    );
    let (opted_pipeline, ..) = opted_in.qkv_q5k_merged(4096, 1024);
    assert!(std::ptr::eq(
        std::ptr::from_ref(&**opted_pipeline),
        std::ptr::from_ref(&*opted_in.gemv_qkv_q5k_llamacpp_pipeline)
    ));
}

/// The llama.cpp-derived grouped shared-expert GEMVs
/// (`gemv_{q5k,q6k,q8_0}_llamacpp_grouped4`) must agree with
/// `inkwell_gguf::dequantize` for every row of every bound slot, in BOTH
/// `x_stride` roles: 0, where all four slots read the same hidden state
/// (gate/up), and `k_dim`, where each reads its own row (down).
///
/// Four distinct seeds, because a kernel that bound the wrong slot would
/// pass with identical weights. `rows = 5` against a 4-rows-per-simdgroup
/// tiling puts row 4 alone in the second simdgroup and rows 5-7 past the
/// end, which is the tail guard these ports add on top of llama.cpp's.
#[test]
#[ignore = "requires a Metal device"]
#[allow(clippy::cast_precision_loss)]
fn llamacpp_grouped4_ports_match_cpu_dequant_in_both_roles() {
    let (rows, k_dim) = (5usize, 256usize);
    let metal = MetalBackend::new();

    for x_stride in [0usize, k_dim] {
        // `x` holds four independent rows when `x_stride == k_dim`, and
        // one shared row otherwise; sized for the larger case either way.
        let x: Vec<f32> = (0..4 * k_dim)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.07)
            .collect();

        let q5k: Vec<Vec<u8>> = (0..4).map(|s| synthetic_q5k(rows, k_dim, s)).collect();
        check_grouped4(
            &metal,
            &metal.gemv_q5k_llamacpp_grouped4_pipeline,
            inkwell_gguf::GgmlType::Q5K,
            [&q5k[0], &q5k[1], &q5k[2], &q5k[3]],
            &x,
            rows,
            k_dim,
            x_stride,
            LCPP_ROWS_PER_SIMDGROUP,
        );

        let q6k: Vec<Vec<u8>> = (0..4).map(|s| synthetic_q6k(rows, k_dim, s)).collect();
        check_grouped4(
            &metal,
            &metal.gemv_q6k_llamacpp_grouped4_pipeline,
            inkwell_gguf::GgmlType::Q6K,
            [&q6k[0], &q6k[1], &q6k[2], &q6k[3]],
            &x,
            rows,
            k_dim,
            x_stride,
            LCPP_Q6K_ROWS_PER_SIMDGROUP,
        );

        let q80: Vec<Vec<u8>> = (0..4)
            .map(|s| synthetic_q8_0_seeded(rows, k_dim, s))
            .collect();
        check_grouped4(
            &metal,
            &metal.gemv_q8zero_llamacpp_grouped4_pipeline,
            inkwell_gguf::GgmlType::Q8_0,
            [&q80[0], &q80[1], &q80[2], &q80[3]],
            &x,
            rows,
            k_dim,
            x_stride,
            LCPP_Q8_0_ROWS_PER_SIMDGROUP,
        );
    }
}

/// Deterministic synthetic `Q8_0` rows with a per-slot seed, so four
/// bound slots hold genuinely different weights. `synthetic_q8_0` above
/// takes no seed and would let a wrong-slot bug pass.
fn synthetic_q8_0_seeded(rows: usize, k_dim: usize, seed: usize) -> Vec<u8> {
    let nb = k_dim / Q80_QK;
    let mut raw = vec![0u8; rows * nb * Q80_BLOCK_SIZE];
    for (b, block) in raw.chunks_exact_mut(Q80_BLOCK_SIZE).enumerate() {
        block[..2].copy_from_slice(&0x3400u16.to_le_bytes()); // fp16 0.25
        for (i, byte) in block[2..].iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let v = ((b * Q80_BLOCK_SIZE + i) * 37 + seed * 101 + 11) as u8;
            *byte = v;
        }
    }
    raw
}

/// The single-matrix `Q8_0` port (`gemv_q8_0_llamacpp_r{2,4}`) against the
/// CPU reference, same contract as the `Q5_K`/`Q6_K` equivalents. `k_dim`
/// is deliberately NOT a multiple of the 8-blocks-per-iteration lane
/// stride (`10 * QK8_0` = 10 blocks), so lanes finish at different
/// iteration counts and the `simd_sum` has to reduce a ragged set.
#[test]
#[ignore = "requires a Metal device"]
#[allow(clippy::cast_precision_loss)]
fn q8_0_llamacpp_port_matches_cpu_dequant() {
    let rows = 37usize;
    let k_dim = 10 * Q80_QK;
    let raw = synthetic_q8_0_seeded(rows, k_dim, 4);
    let w_cpu = inkwell_gguf::dequantize(
        inkwell_gguf::GgmlType::Q8_0,
        &raw,
        u64::try_from(rows * k_dim).expect("fits u64"),
    )
    .expect("cpu dequant synthetic q8_0 rows");
    let x: Vec<f32> = (0..k_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let expected: Vec<f32> = (0..rows)
        .map(|r| {
            w_cpu[r * k_dim..(r + 1) * k_dim]
                .iter()
                .zip(&x)
                .map(|(a, b)| a * b)
                .sum::<f32>()
        })
        .collect();

    let metal = MetalBackend::new();
    let bytes = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw));
    // SAFETY: `bytes` outlives every use of the registered buffer.
    let w = unsafe { metal.gpu.register_no_copy_buffer(&bytes) };
    let x_buf = metal.gpu.buffer(&x);
    let k_buf = metal.gpu.buffer(&[u32::try_from(k_dim).unwrap()]);
    let n_buf = metal.gpu.buffer(&[u32::try_from(rows).unwrap()]);

    for (name, nr0) in [
        ("gemv_q8_0_llamacpp_r2", 2usize),
        ("gemv_q8_0_llamacpp_r4", 4),
    ] {
        let pipeline = metal.gpu.pipeline(name);
        let simdgroups = simdgroups_for(&pipeline);
        let groups = rows.div_ceil(simdgroups * nr0);
        let y: gpu::Buffer<f32> = metal.gpu.alloc(rows);
        metal.gpu.run_labeled("q8_0_llamacpp_test", |enc| {
            gpu::dispatch(
                enc,
                &pipeline,
                &[&x_buf.raw, &w.raw, &y.raw, &k_buf.raw, &n_buf.raw],
                gpu::size(groups, 1),
                gpu::size(simdgroups * 32, 1),
            );
        });
        for (i, (a, b)) in expected.iter().zip(y.as_slice()).enumerate() {
            assert!(
                (a - b).abs() <= a.abs() * 1e-4 + 1e-2,
                "{name} row {i}: llama.cpp-derived Q8_0 GEMV {b} != CPU dequant {a}"
            );
        }
    }
}

/// Diagnostic: the shared-expert grouped path at Inkling's real shapes,
/// old kernel structure against the llama.cpp-derived ports, and — the
/// question round 2 was asked to re-open — 4-slot packing against two
/// 2-slot dispatches.
///
/// An earlier A/B found the 4-slot packing slightly WORSE with the old
/// kernels (112.6 vs 102.8 ms/token). The ports change what a simdgroup
/// does with its activations, so the verdict had to be re-taken rather
/// than inherited.
///
/// Gate/up is 4 slots `[gate_0, gate_1, up_0, up_1]` at `x_stride == 0`
/// (every slot multiplies the same hidden state); down is 2 slots at
/// `x_stride == k_dim` (each reads its own `SwiGLU` row), so the packing
/// question only arises for gate/up.
///
/// Same timing method as the other diagnostics: `REPS` repetitions in one
/// command buffer, GPU-reported execution time, best of `ROUNDS`.
/// Asserts nothing — run with `--nocapture`.
#[test]
#[ignore = "diagnostic only — needs a Metal device"]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn diagnostic_shared_expert_grouped_packing() {
    const REPS: usize = 16;
    const ROUNDS: usize = 20;
    const WARMUP: usize = 3;

    let metal = MetalBackend::new();
    let gpu_us = std::cell::Cell::new(0u64);

    // Inkling shared experts: 2 of them, intermediate 2048, hidden 4096.
    let inter = 2048usize;
    let hidden = 4096usize;

    println!(
        "\n{:<40} {:>6} {:>6} {:>8} {:>9} {:>9}",
        "variant", "rows", "k", "MB", "ms/disp", "GB/s"
    );

    // ---- gate/up: 4 matrices of [inter, hidden], x_stride 0.
    {
        let raws: Vec<Vec<u8>> = (0..4)
            .map(|s| synthetic_q5k(inter, hidden, s + 1))
            .collect();
        let mb = raws.iter().map(Vec::len).sum::<usize>() as f64 / 1e6;
        let bytes: Vec<_> = raws
            .iter()
            .map(|r| std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(r)))
            .collect();
        // SAFETY: `bytes` outlives every dispatch below.
        let ws: Vec<_> = bytes
            .iter()
            .map(|b| unsafe { metal.gpu.register_no_copy_buffer(b) })
            .collect();
        let x: Vec<f32> = (0..hidden).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let x_buf = metal.gpu.buffer(&x);
        // Two output buffers so the split variant's two dispatches do not
        // write the same slots.
        let ys: Vec<gpu::Buffer<f32>> = (0..2).map(|_| metal.gpu.alloc(4 * inter)).collect();
        let k_buf = metal.gpu.buffer(&[u32::try_from(hidden).unwrap()]);
        let n_buf = metal.gpu.buffer(&[u32::try_from(inter).unwrap()]);
        let stride_buf = metal.gpu.buffer(&[0u32]);
        let count4 = metal.gpu.buffer(&[4u32]);
        let count2 = metal.gpu.buffer(&[2u32]);

        let time = |pipeline: &gpu::Pipeline, nr0: usize, split: bool| -> f64 {
            let groups = inter.div_ceil(simdgroups_for(pipeline) * nr0);
            let threads = simdgroups_for(pipeline) * 32;
            let body = |enc: &_| {
                for _ in 0..REPS {
                    if split {
                        // Two dispatches of 2 slots: gate then up.
                        for half in 0..2usize {
                            gpu::dispatch(
                                enc,
                                pipeline,
                                &[
                                    &*x_buf.raw,
                                    &*ws[2 * half].raw,
                                    &*ws[2 * half + 1].raw,
                                    &*ws[2 * half].raw,
                                    &*ws[2 * half + 1].raw,
                                    &*ys[half].raw,
                                    &*k_buf.raw,
                                    &*n_buf.raw,
                                    &*count2.raw,
                                    &*stride_buf.raw,
                                ],
                                gpu::size(groups, 2),
                                gpu::size(threads, 1),
                            );
                        }
                    } else {
                        gpu::dispatch(
                            enc,
                            pipeline,
                            &[
                                &*x_buf.raw,
                                &*ws[0].raw,
                                &*ws[1].raw,
                                &*ws[2].raw,
                                &*ws[3].raw,
                                &*ys[0].raw,
                                &*k_buf.raw,
                                &*n_buf.raw,
                                &*count4.raw,
                                &*stride_buf.raw,
                            ],
                            gpu::size(groups, 4),
                            gpu::size(threads, 1),
                        );
                    }
                }
            };
            for _ in 0..WARMUP {
                metal.gpu.run(body);
            }
            let mut best = u64::MAX;
            for _ in 0..ROUNDS {
                metal
                    .gpu
                    .run_profiled("bench", body, |_| {}, |_| {}, |us| gpu_us.set(us), |_| {});
                best = best.min(gpu_us.get());
            }
            best as f64 / 1000.0 / REPS as f64
        };

        for (name, pipeline, nr0) in [
            (
                "q5k gate/up ours:grouped4_simd",
                &metal.gemv_q5k_grouped4_simd_pipeline,
                1usize,
            ),
            (
                "q5k gate/up lcpp:grouped4",
                &metal.gemv_q5k_llamacpp_grouped4_pipeline,
                LCPP_ROWS_PER_SIMDGROUP,
            ),
        ] {
            for split in [false, true] {
                let ms = time(pipeline, nr0, split);
                let label = format!("{name} {}", if split { "[2+2 slots]" } else { "[4 slots]" });
                println!(
                    "{label:<40} {inter:>6} {hidden:>6} {mb:>8.2} {ms:>9.4} {:>9.1}",
                    mb / ms
                );
            }
        }
    }

    // ---- down: 2 matrices of [hidden, inter], x_stride == k_dim. Q6_K
    // and Q8_0 both appear in this role across Inkling's layers.
    for (label, ty) in [
        ("q6k down", inkwell_gguf::GgmlType::Q6K),
        ("q8_0 down", inkwell_gguf::GgmlType::Q8_0),
    ] {
        let raws: Vec<Vec<u8>> = (0..4)
            .map(|s| match ty {
                inkwell_gguf::GgmlType::Q6K => synthetic_q6k(hidden, inter, s + 1),
                _ => synthetic_q8_0_seeded(hidden, inter, s + 1),
            })
            .collect();
        // Only 2 slots are live, so only their bytes count as traffic.
        let mb = raws[..2].iter().map(Vec::len).sum::<usize>() as f64 / 1e6;
        let bytes: Vec<_> = raws
            .iter()
            .map(|r| std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(r)))
            .collect();
        // SAFETY: `bytes` outlives every dispatch below.
        let ws: Vec<_> = bytes
            .iter()
            .map(|b| unsafe { metal.gpu.register_no_copy_buffer(b) })
            .collect();
        let x: Vec<f32> = (0..2 * inter)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
            .collect();
        let x_buf = metal.gpu.buffer(&x);
        let y: gpu::Buffer<f32> = metal.gpu.alloc(4 * hidden);
        let k_buf = metal.gpu.buffer(&[u32::try_from(inter).unwrap()]);
        let n_buf = metal.gpu.buffer(&[u32::try_from(hidden).unwrap()]);
        let stride_buf = metal.gpu.buffer(&[u32::try_from(inter).unwrap()]);
        let count2 = metal.gpu.buffer(&[2u32]);

        let time = |pipeline: &gpu::Pipeline, nr0: usize| -> f64 {
            let groups = hidden.div_ceil(simdgroups_for(pipeline) * nr0);
            let threads = simdgroups_for(pipeline) * 32;
            let body = |enc: &_| {
                for _ in 0..REPS {
                    gpu::dispatch(
                        enc,
                        pipeline,
                        &[
                            &*x_buf.raw,
                            &*ws[0].raw,
                            &*ws[1].raw,
                            &*ws[2].raw,
                            &*ws[3].raw,
                            &*y.raw,
                            &*k_buf.raw,
                            &*n_buf.raw,
                            &*count2.raw,
                            &*stride_buf.raw,
                        ],
                        gpu::size(groups, 2),
                        gpu::size(threads, 1),
                    );
                }
            };
            for _ in 0..WARMUP {
                metal.gpu.run(body);
            }
            let mut best = u64::MAX;
            for _ in 0..ROUNDS {
                metal
                    .gpu
                    .run_profiled("bench", body, |_| {}, |_| {}, |us| gpu_us.set(us), |_| {});
                best = best.min(gpu_us.get());
            }
            best as f64 / 1000.0 / REPS as f64
        };

        let (ours, port, nr0) = match ty {
            inkwell_gguf::GgmlType::Q6K => (
                &metal.gemv_q6k_grouped4_simd_pipeline,
                &metal.gemv_q6k_llamacpp_grouped4_pipeline,
                LCPP_Q6K_ROWS_PER_SIMDGROUP,
            ),
            _ => (
                &metal.gemv_q8zero_grouped4_simd_pipeline,
                &metal.gemv_q8zero_llamacpp_grouped4_pipeline,
                LCPP_Q8_0_ROWS_PER_SIMDGROUP,
            ),
        };
        for (suffix, pipeline, nr0) in [
            ("ours:grouped4_simd", ours, 1usize),
            ("lcpp:grouped4", port, nr0),
        ] {
            let ms = time(pipeline, nr0);
            println!(
                "{:<40} {hidden:>6} {inter:>6} {mb:>8.2} {ms:>9.4} {:>9.1}",
                format!("{label} {suffix}"),
                mb / ms
            );
        }
    }
}

/// Both llama.cpp-derived `IQ2_XXS` grouped entry points
/// (`gemv_iq2xxs_llamacpp_grouped8` and its `_const` twin, which differ
/// only in where the codebook is read from) must agree with
/// `inkwell_gguf::dequantize` for every row of every bound expert.
///
/// Three experts with distinct seeds so a mis-bound slot cannot pass, and
/// `rows = 10` against the 4-rows-per-simdgroup tiling so the last
/// simdgroup runs two rows short.
#[test]
#[ignore = "requires a Metal device"]
#[allow(clippy::cast_precision_loss)]
fn iq2xxs_llamacpp_grouped8_matches_cpu_dequant() {
    let rows = 10usize;
    let k_dim = 2 * IQ2XXS_QK;
    let experts = 3usize;

    let expert_raws: Vec<Vec<u8>> = (0..experts)
        .map(|e| synthetic_iq2xxs_bench(rows, k_dim, e * 7 + 1))
        .collect();
    let x: Vec<f32> = (0..k_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let expected: Vec<f32> = expert_raws
        .iter()
        .flat_map(|raw| {
            let w = inkwell_gguf::dequantize(
                inkwell_gguf::GgmlType::Iq2Xxs,
                raw,
                u64::try_from(rows * k_dim).expect("fits u64"),
            )
            .expect("cpu dequant synthetic iq2_xxs rows");
            (0..rows)
                .map(|r| {
                    w[r * k_dim..(r + 1) * k_dim]
                        .iter()
                        .zip(&x)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let metal = MetalBackend::new();
    let expert_bytes: Vec<std::sync::Arc<inkwell_core::GpuBytes>> = expert_raws
        .iter()
        .map(|raw| std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(raw)))
        .collect();
    // SAFETY: `expert_bytes` outlives every use of the registered buffers.
    let ws: Vec<_> = expert_bytes
        .iter()
        .map(|raw| unsafe { metal.gpu.register_no_copy_buffer(raw) })
        .collect();
    let x_buf = metal.gpu.buffer(&x);
    let k_buf = metal.gpu.buffer(&[u32::try_from(k_dim).unwrap()]);
    let n_buf = metal.gpu.buffer(&[u32::try_from(rows).unwrap()]);
    let count_buf = metal.gpu.buffer(&[u32::try_from(experts).unwrap()]);

    for name in [
        "gemv_iq2xxs_llamacpp_grouped8",
        "gemv_iq2xxs_llamacpp_grouped8_const",
        // Same arithmetic with the sign table replaced by
        // `si | (popcount(si) & 1) << 7`; if that identity were wrong
        // this is where it would show, on every element of every row.
        "gemv_iq2xxs_llamacpp_grouped8_popcnt",
    ] {
        let pipeline = metal.gpu.pipeline(name);
        let simdgroups = simdgroups_for(&pipeline);
        let groups = rows.div_ceil(simdgroups * ROWS_PER_SIMDGROUP);
        let y: gpu::Buffer<f32> = metal.gpu.alloc(experts * rows);
        metal.gpu.run_labeled("iq2xxs_llamacpp_test", |enc| {
            let mut bufs = vec![&*x_buf.raw];
            for slot in 0..8 {
                bufs.push(&*ws[slot.min(experts - 1)].raw);
            }
            bufs.push(&*y.raw);
            bufs.push(&*k_buf.raw);
            bufs.push(&*n_buf.raw);
            bufs.push(&*count_buf.raw);
            gpu::dispatch(
                enc,
                &pipeline,
                &bufs,
                gpu::size(groups, experts),
                gpu::size(simdgroups * 32, 1),
            );
        });
        for (i, (a, b)) in expected.iter().zip(y.as_slice()).enumerate() {
            assert!(
                (a - b).abs() <= a.abs() * 1e-4 + 1e-2,
                "{name} expert {} row {}: {b} != CPU dequant {a}",
                i / rows,
                i % rows
            );
        }
    }
}

/// Diagnostic: current throughput of the routed-expert DOWN projections
/// (`IQ3_XXS` and `IQ4_XS`, `multix` ABI — eight x buffers and eight
/// weight buffers, one per expert), to decide whether they are worth
/// porting at all.
///
/// Read against the byte-touching floor `diagnostic_gemv_bandwidth_ours_vs_llamacpp`
/// measures at ~184 GB/s on an uncacheable working set: a kernel already
/// near it has nothing structural left to win, one far below it either
/// has headroom or is bound by something other than weight bandwidth
/// (which is where both codebook formats have landed so far).
///
/// Asserts nothing — run with `--nocapture`.
#[test]
#[ignore = "diagnostic only — needs a Metal device"]
#[allow(clippy::cast_precision_loss)]
fn diagnostic_routed_down_projection_baseline() {
    const REPS: usize = 16;
    const ROUNDS: usize = 20;
    const WARMUP: usize = 3;

    let metal = MetalBackend::new();
    let gpu_us = std::cell::Cell::new(0u64);

    // Routed down: k = intermediate 2048, n = hidden 4096, 6 experts,
    // each reading its own SwiGLU row.
    let experts = 6usize;
    let k_dim = 2048usize;
    let n = 4096usize;

    println!(
        "\n{:<34} {:>6} {:>6} {:>8} {:>9} {:>9}",
        "routed down projection", "rows", "k", "MB", "ms/disp", "GB/s"
    );

    for (label, block, simd) in [
        ("iq3xxs/ours:grouped8_multix_simd", IQ3XXS_BLOCK_SIZE, true),
        ("iq4xs/ours:grouped8_multix", IQ4XS_BLOCK_SIZE, false),
    ] {
        let raws: Vec<Vec<u8>> = (0..experts)
            .map(|e| synthetic_blocked_raw(n, k_dim, block, e + 1))
            .collect();
        let mb = raws.iter().map(Vec::len).sum::<usize>() as f64 / 1e6;
        let bytes: Vec<_> = raws
            .iter()
            .map(|r| std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(r)))
            .collect();
        // SAFETY: `bytes` outlives every dispatch below.
        let ws: Vec<_> = bytes
            .iter()
            .map(|b| unsafe { metal.gpu.register_no_copy_buffer(b) })
            .collect();
        let x: Vec<f32> = (0..experts * k_dim)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
            .collect();
        let x_bufs: Vec<gpu::Buffer<f32>> = (0..experts)
            .map(|e| metal.gpu.buffer(&x[e * k_dim..(e + 1) * k_dim]))
            .collect();
        let y: gpu::Buffer<f32> = metal.gpu.alloc(experts * n);
        let k_buf = metal.gpu.buffer(&[u32::try_from(k_dim).unwrap()]);
        let n_buf = metal.gpu.buffer(&[u32::try_from(n).unwrap()]);
        let count_buf = metal.gpu.buffer(&[u32::try_from(experts).unwrap()]);

        let run = |label: &str, pipeline: &gpu::Pipeline, threads: usize, groups: usize| {
            let body = |enc: &_| {
                for _ in 0..REPS {
                    let mut bufs = Vec::with_capacity(20);
                    for slot in 0..8 {
                        bufs.push(&*x_bufs[slot.min(experts - 1)].raw);
                    }
                    for slot in 0..8 {
                        bufs.push(&*ws[slot.min(experts - 1)].raw);
                    }
                    bufs.push(&*y.raw);
                    bufs.push(&*k_buf.raw);
                    bufs.push(&*n_buf.raw);
                    bufs.push(&*count_buf.raw);
                    gpu::dispatch(
                        enc,
                        pipeline,
                        &bufs,
                        gpu::size(groups, experts),
                        gpu::size(threads, 1),
                    );
                }
            };
            for _ in 0..WARMUP {
                metal.gpu.run(body);
            }
            let mut best = u64::MAX;
            for _ in 0..ROUNDS {
                metal
                    .gpu
                    .run_profiled("bench", body, |_| {}, |_| {}, |us| gpu_us.set(us), |_| {});
                best = best.min(gpu_us.get());
            }
            let ms = best as f64 / 1000.0 / REPS as f64;
            println!(
                "{label:<34} {:>6} {k_dim:>6} {mb:>8.2} {ms:>9.4} {:>9.1}",
                experts * n,
                mb / ms,
            );
        };

        if simd {
            // ONE row per simdgroup, matching the kernel and the
            // production dispatch — this kernel has no `nr0` tiling.
            // Dividing the grid by `ROWS_PER_SIMDGROUP` here would launch
            // a quarter of the threadgroups, compute a quarter of the
            // rows, and report ~4x the real throughput.
            let p = &metal.gemv_iq3xxs_grouped8_multix_simd_pipeline;
            let sg = simdgroups_for(p);
            run(label, p, sg * 32, n.div_ceil(sg));
            // The port DOES tile 4 rows per simdgroup, hence a different
            // divisor from the line above.
            let p = metal.gpu.pipeline("gemv_iq3xxs_llamacpp_grouped8_multix");
            let sg = simdgroups_for(&p);
            run(
                "iq3xxs/lcpp:multix",
                &p,
                sg * 32,
                n.div_ceil(sg * ROWS_PER_SIMDGROUP),
            );
        } else {
            let p = &metal.gemv_iq4xs_grouped8_multix_pipeline;
            let t = p.maxTotalThreadsPerThreadgroup().max(1).min(n).max(1);
            run(label, p, t, n.div_ceil(t));
            for (name, nr0) in [
                ("gemv_iq4xs_llamacpp_grouped8_multix_r2", 2usize),
                ("gemv_iq4xs_llamacpp_grouped8_multix_r4", 4),
            ] {
                let p = metal.gpu.pipeline(name);
                let sg = simdgroups_for(&p);
                run(
                    &format!("iq4xs/lcpp:multix_r{nr0}"),
                    &p,
                    sg * 32,
                    n.div_ceil(sg * nr0),
                );
            }
        }
    }
}

/// Deterministic bytes for a `[rows, k_dim]` weight in any 256-element
/// block format, for THROUGHPUT measurement only: a valid fp16 in the
/// block's first two bytes so no lane stalls on a denormal, arbitrary
/// bytes after it. Not a correctness fixture — those use the
/// format-specific `synthetic_*` helpers with a CPU-dequant reference.
fn synthetic_blocked_raw(rows: usize, k_dim: usize, block: usize, seed: usize) -> Vec<u8> {
    let nb = k_dim / 256;
    let mut raw = vec![0u8; rows * nb * block];
    for (b, blk) in raw.chunks_exact_mut(block).enumerate() {
        blk[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // fp16 1.0
        for (i, byte) in blk[2..].iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let v = ((b * 64 + i) * 37 + seed * 101 + 11) as u8;
            *byte = v;
        }
    }
    raw
}

/// Deterministic synthetic `IQ4_XS` rows: a valid fp16 `d` plus arbitrary
/// scale/quant bytes. Every byte pattern decodes (nibbles index a
/// 16-entry table, scales are 6 bits split across two fields), so only
/// `d` has to be real.
fn synthetic_iq4xs_raw(rows: usize, k_dim: usize, seed: usize) -> Vec<u8> {
    let nb = k_dim / IQ4XS_QK;
    let mut raw = vec![0u8; rows * nb * IQ4XS_BLOCK_SIZE];
    for (b, block) in raw.chunks_exact_mut(IQ4XS_BLOCK_SIZE).enumerate() {
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // fp16 1.0
        for (i, byte) in block[2..].iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let v = ((b * IQ4XS_BLOCK_SIZE + i) * 37 + seed * 101 + 11) as u8;
            *byte = v;
        }
    }
    raw
}

/// Both llama.cpp-derived `IQ4_XS` routed down-projection entry points
/// must agree with `inkwell_gguf::dequantize` for every row of every
/// bound expert, each expert against its OWN `x` (the `multix` ABI's
/// whole point — a kernel that read expert 0's activations for every slot
/// would pass a single-expert test).
///
/// `nb = 3` is odd on purpose: lanes stride super-blocks by 2, so half of
/// them run one iteration fewer and `simd_sum` reduces a ragged set.
/// `rows = 10` leaves the last simdgroup short of both tilings.
#[test]
#[ignore = "requires a Metal device"]
#[allow(clippy::cast_precision_loss)]
fn iq4xs_llamacpp_multix_matches_cpu_dequant() {
    let rows = 10usize;
    let k_dim = 3 * IQ4XS_QK;
    let experts = 3usize;

    let weights: Vec<Vec<u8>> = (0..experts)
        .map(|e| synthetic_iq4xs_raw(rows, k_dim, e * 7 + 1))
        .collect();
    let xs: Vec<Vec<f32>> = (0..experts)
        .map(|e| {
            (0..k_dim)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.1 + e as f32 * 0.31)
                .collect()
        })
        .collect();
    let expected: Vec<f32> = weights
        .iter()
        .zip(&xs)
        .flat_map(|(raw, x)| {
            let w = inkwell_gguf::dequantize(
                inkwell_gguf::GgmlType::Iq4Xs,
                raw,
                u64::try_from(rows * k_dim).expect("fits u64"),
            )
            .expect("cpu dequant synthetic iq4_xs rows");
            (0..rows)
                .map(|r| {
                    w[r * k_dim..(r + 1) * k_dim]
                        .iter()
                        .zip(x)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let metal = MetalBackend::new();
    let bytes: Vec<_> = weights
        .iter()
        .map(|r| std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(r)))
        .collect();
    // SAFETY: `bytes` outlives every use of the registered buffers.
    let ws: Vec<_> = bytes
        .iter()
        .map(|b| unsafe { metal.gpu.register_no_copy_buffer(b) })
        .collect();
    let x_bufs: Vec<gpu::Buffer<f32>> = xs.iter().map(|x| metal.gpu.buffer(x)).collect();
    let k_buf = metal.gpu.buffer(&[u32::try_from(k_dim).unwrap()]);
    let n_buf = metal.gpu.buffer(&[u32::try_from(rows).unwrap()]);
    let count_buf = metal.gpu.buffer(&[u32::try_from(experts).unwrap()]);

    for (name, nr0) in [
        ("gemv_iq4xs_llamacpp_grouped8_multix_r2", 2usize),
        ("gemv_iq4xs_llamacpp_grouped8_multix_r4", 4),
    ] {
        let pipeline = metal.gpu.pipeline(name);
        let simdgroups = simdgroups_for(&pipeline);
        let groups = rows.div_ceil(simdgroups * nr0);
        let y: gpu::Buffer<f32> = metal.gpu.alloc(experts * rows);
        metal.gpu.run_labeled("iq4xs_llamacpp_test", |enc| {
            let mut bufs = Vec::with_capacity(20);
            for slot in 0..8 {
                bufs.push(&*x_bufs[slot.min(experts - 1)].raw);
            }
            for slot in 0..8 {
                bufs.push(&*ws[slot.min(experts - 1)].raw);
            }
            bufs.push(&*y.raw);
            bufs.push(&*k_buf.raw);
            bufs.push(&*n_buf.raw);
            bufs.push(&*count_buf.raw);
            gpu::dispatch(
                enc,
                &pipeline,
                &bufs,
                gpu::size(groups, experts),
                gpu::size(simdgroups * 32, 1),
            );
        });
        for (i, (a, b)) in expected.iter().zip(y.as_slice()).enumerate() {
            assert!(
                (a - b).abs() <= a.abs() * 1e-4 + 1e-2,
                "{name} expert {} row {}: {b} != CPU dequant {a}",
                i / rows,
                i % rows
            );
        }
    }
}

/// The llama.cpp-derived `IQ3_XXS` routed down-projection port against
/// `inkwell_gguf::dequantize`, same contract and same shape choice as
/// `iq4xs_llamacpp_multix_matches_cpu_dequant`: three experts with
/// distinct weights AND distinct `x` buffers, so a kernel that read
/// expert 0's activations for every slot would fail, and `rows = 10`
/// against the 4-rows-per-simdgroup tiling so the last simdgroup runs
/// short.
#[test]
#[ignore = "requires a Metal device"]
#[allow(clippy::cast_precision_loss)]
fn iq3xxs_llamacpp_multix_matches_cpu_dequant() {
    let rows = 10usize;
    let k_dim = 2 * IQ3XXS_QK;
    let experts = 3usize;

    let weights: Vec<Vec<u8>> = (0..experts)
        .map(|e| synthetic_iq3xxs_raw(rows, k_dim, e * 7 + 1))
        .collect();
    let xs: Vec<Vec<f32>> = (0..experts)
        .map(|e| {
            (0..k_dim)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.1 + e as f32 * 0.31)
                .collect()
        })
        .collect();
    let expected: Vec<f32> = weights
        .iter()
        .zip(&xs)
        .flat_map(|(raw, x)| {
            let w = inkwell_gguf::dequantize(
                inkwell_gguf::GgmlType::Iq3Xxs,
                raw,
                u64::try_from(rows * k_dim).expect("fits u64"),
            )
            .expect("cpu dequant synthetic iq3_xxs rows");
            (0..rows)
                .map(|r| {
                    w[r * k_dim..(r + 1) * k_dim]
                        .iter()
                        .zip(x)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let metal = MetalBackend::new();
    let bytes: Vec<_> = weights
        .iter()
        .map(|r| std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(r)))
        .collect();
    // SAFETY: `bytes` outlives every use of the registered buffers.
    let ws: Vec<_> = bytes
        .iter()
        .map(|b| unsafe { metal.gpu.register_no_copy_buffer(b) })
        .collect();
    let x_bufs: Vec<gpu::Buffer<f32>> = xs.iter().map(|x| metal.gpu.buffer(x)).collect();
    let k_buf = metal.gpu.buffer(&[u32::try_from(k_dim).unwrap()]);
    let n_buf = metal.gpu.buffer(&[u32::try_from(rows).unwrap()]);
    let count_buf = metal.gpu.buffer(&[u32::try_from(experts).unwrap()]);

    let pipeline = metal.gpu.pipeline("gemv_iq3xxs_llamacpp_grouped8_multix");
    let simdgroups = simdgroups_for(&pipeline);
    let groups = rows.div_ceil(simdgroups * ROWS_PER_SIMDGROUP);
    let y: gpu::Buffer<f32> = metal.gpu.alloc(experts * rows);
    metal.gpu.run_labeled("iq3xxs_llamacpp_test", |enc| {
        let mut bufs = Vec::with_capacity(20);
        for slot in 0..8 {
            bufs.push(&*x_bufs[slot.min(experts - 1)].raw);
        }
        for slot in 0..8 {
            bufs.push(&*ws[slot.min(experts - 1)].raw);
        }
        bufs.push(&*y.raw);
        bufs.push(&*k_buf.raw);
        bufs.push(&*n_buf.raw);
        bufs.push(&*count_buf.raw);
        gpu::dispatch(
            enc,
            &pipeline,
            &bufs,
            gpu::size(groups, experts),
            gpu::size(simdgroups * 32, 1),
        );
    });
    for (i, (a, b)) in expected.iter().zip(y.as_slice()).enumerate() {
        assert!(
            (a - b).abs() <= a.abs() * 1e-4 + 1e-2,
            "IQ3_XXS multix port, expert {} row {}: {b} != CPU dequant {a}",
            i / rows,
            i % rows
        );
    }
}

/// The production entry point — `ComputeBackend::matvec` on a quantized
/// handle — must produce the same answer whether or not the backend has
/// opted into the llama.cpp-derived kernels.
///
/// This is the coverage that moving the switch from a process-global to a
/// per-instance flag would otherwise lose. Every other test in this file
/// either dispatches a ported pipeline by name (proving the kernel, not
/// the routing) or runs on a default backend (proving the old path). Only
/// this one drives the real `lcpp_gemv_for` routing with the flag on.
///
/// The tolerance is deliberately looser than a bit-comparison: the ports
/// reassociate the summation order, which is exactly why they are opt-in.
/// What this asserts is that the routing picks a kernel computing the
/// same dot product, not that it computes it in the same order.
#[test]
#[ignore = "requires a Metal device"]
#[allow(clippy::cast_precision_loss)]
fn opting_in_agrees_with_the_stable_kernels_through_matvec() {
    let k_dim = 512usize;
    let rows = 37usize;
    let x: Vec<f32> = (0..k_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.07).collect();

    for (ty, raw) in [
        (inkwell_gguf::GgmlType::Q5K, synthetic_q5k(rows, k_dim, 3)),
        (inkwell_gguf::GgmlType::Q6K, synthetic_q6k(rows, k_dim, 5)),
    ] {
        let n_elems = u64::try_from(rows * k_dim).expect("fits u64");

        let run = |opted_in: bool| -> Vec<f32> {
            let mut metal = MetalBackend::new();
            metal.set_llamacpp_kernels(opted_in);
            assert_eq!(metal.llamacpp_kernels(), opted_in);
            let bytes = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw));
            let handle = metal
                .upload_quantized(ty, bytes, n_elems)
                .expect("upload_quantized accepts the format");
            metal.matvec(handle, &x).expect("quantized matvec")
        };

        let stable = run(false);
        let ported = run(true);
        assert_eq!(stable.len(), rows);
        assert_eq!(ported.len(), rows);
        for (n, (&a, &b)) in stable.iter().zip(&ported).enumerate() {
            assert!(
                (a - b).abs() <= a.abs() * 1e-4 + 1e-2,
                "{ty:?} row {n}: opted-in matvec {b} disagrees with stable {a}"
            );
        }
    }
}
/// The llama.cpp-derived small-batch ports
/// (`gemv_{q5k,q6k,q8_0}_llamacpp_mr{1,2,3,4,5}`) against the CPU
/// reference, for every `rows` [`MetalBackend::lcpp_multirow_tile`]
/// routes and all three formats.
///
/// Every input row carries a *different* `x`, and the expected value is
/// computed per `(input row, output row)` pair — a kernel that read row
/// 0's activations for all rows, the exact failure `gemm_batch_*`'s ABI
/// makes easy, cannot pass this. `rows = 7` is in the list because its
/// tile (`mr = 4`) does not divide it: the second threadgroup gets three
/// live rows and one past the end, exercising the input-tail guard, while
/// `n = 37` is coprime with every `nsg * nr0` tiling and exercises the
/// output-tail guard at the same time.
#[test]
#[ignore = "requires a Metal device"]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn llamacpp_multirow_ports_match_cpu_dequant() {
    let n = 37usize;
    let mut metal = MetalBackend::new();
    metal.set_llamacpp_kernels(true);

    for (ty, k_dim, raw) in [
        (
            inkwell_gguf::GgmlType::Q5K,
            3 * Q5K_QK,
            synthetic_q5k(n, 3 * Q5K_QK, 3),
        ),
        (
            inkwell_gguf::GgmlType::Q6K,
            3 * Q6K_QK,
            synthetic_q6k(n, 3 * Q6K_QK, 5),
        ),
        (
            inkwell_gguf::GgmlType::Q8_0,
            10 * Q80_QK,
            synthetic_q8_0_seeded(n, 10 * Q80_QK, 4),
        ),
    ] {
        let w_cpu = inkwell_gguf::dequantize(ty, &raw, u64::try_from(n * k_dim).expect("fits u64"))
            .expect("cpu dequant synthetic rows");
        let bytes = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw));
        // SAFETY: `bytes` outlives every use of the registered buffer.
        let w = unsafe { metal.gpu.register_no_copy_buffer(&bytes) };
        let k_buf = metal.gpu.buffer(&[u32::try_from(k_dim).unwrap()]);
        let n_buf = metal.gpu.buffer(&[u32::try_from(n).unwrap()]);

        for rows in [2usize, 3, 5, 7, 8] {
            // Distinct per row: row `r` shifts the pattern and scales it,
            // so no two rows share a dot product with any weight row.
            let x: Vec<f32> = (0..rows * k_dim)
                .map(|i| {
                    let r = i / k_dim;
                    let c = i % k_dim;
                    (((c + 3 * r) % 13) as f32 - 6.0) * 0.1 * (1.0 + r as f32)
                })
                .collect();
            let mut expected: Vec<f32> = Vec::with_capacity(rows * n);
            for r in 0..rows {
                let xr = &x[r * k_dim..(r + 1) * k_dim];
                for c in 0..n {
                    expected.push(
                        w_cpu[c * k_dim..(c + 1) * k_dim]
                            .iter()
                            .zip(xr)
                            .map(|(a, b)| a * b)
                            .sum::<f32>(),
                    );
                }
            }

            // Through `lcpp_plan`, the same entry point production uses,
            // so this exercises the routing and not just the kernel.
            let lc = metal
                .lcpp_plan(ty, rows)
                .expect("small-batch port for a routed format and row count");
            assert!(
                lc.binds_rows,
                "{ty:?} rows {rows}: routing picked a kernel without the \
                 small-batch `rows` binding"
            );
            let (threads, groups_n) = lc.grid(n);
            let groups_rows = lc.grid_rows;
            let x_buf = metal.gpu.buffer(&x);
            let rows_buf = metal.gpu.buffer(&[u32::try_from(rows).unwrap()]);
            let y: gpu::Buffer<f32> = metal.gpu.alloc(rows * n);
            metal.gpu.run_labeled("llamacpp_multirow_test", |enc| {
                gpu::dispatch(
                    enc,
                    lc.pipeline,
                    &[
                        &x_buf.raw,
                        &w.raw,
                        &y.raw,
                        &k_buf.raw,
                        &n_buf.raw,
                        &rows_buf.raw,
                    ],
                    gpu::size(groups_n, groups_rows),
                    gpu::size(threads, 1),
                );
            });
            for (i, (a, b)) in expected.iter().zip(y.as_slice()).enumerate() {
                assert!(
                    (a - b).abs() <= a.abs() * 1e-4 + 1e-2,
                    "{ty:?} rows {rows} in {} tiles, element {i} (input row {}, \
                     output row {}): small-batch port {b} != CPU dequant {a}",
                    lc.grid_rows,
                    i / n,
                    i % n
                );
            }
        }
    }
}
/// The routing, not the kernel: `matmul_q5k` / `matmul_q6k` /
/// `matmul_q80` must produce the same answer with the small-batch ports
/// on as with `gemm_batch_*`, for every `rows` the tile table covers.
///
/// This is what the correctness fixture above cannot see. That one
/// dispatches the pipeline by hand; this one goes through the production
/// call sites, so it catches a wrong grid extent, a missing `rows`
/// binding, or a plan applied to the wrong weight — the failure modes the
/// extra buffer at buffer(5) introduces.
#[test]
#[ignore = "requires a Metal device"]
#[allow(clippy::cast_precision_loss)]
fn llamacpp_multirow_routing_matches_gemm_batch() {
    let n = 37usize;
    let mut metal = MetalBackend::new();

    for (ty, k_dim, raw) in [
        (
            inkwell_gguf::GgmlType::Q5K,
            3 * Q5K_QK,
            synthetic_q5k(n, 3 * Q5K_QK, 7),
        ),
        (
            inkwell_gguf::GgmlType::Q6K,
            3 * Q6K_QK,
            synthetic_q6k(n, 3 * Q6K_QK, 9),
        ),
        (
            inkwell_gguf::GgmlType::Q8_0,
            10 * Q80_QK,
            synthetic_q8_0_seeded(n, 10 * Q80_QK, 11),
        ),
    ] {
        let bytes = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw));
        // SAFETY: `bytes` outlives every use of the registered buffer.
        let w = unsafe { metal.gpu.register_no_copy_buffer(&bytes) };

        for rows in [2usize, 3, 5, 7, 8] {
            let x: Vec<f32> = (0..rows * k_dim)
                .map(|i| {
                    let r = i / k_dim;
                    let c = i % k_dim;
                    (((c + 5 * r) % 13) as f32 - 6.0) * 0.1 * (1.0 + r as f32)
                })
                .collect();
            let run = |m: &MetalBackend| match ty {
                inkwell_gguf::GgmlType::Q5K => m.matmul_q5k(&w, &x, rows, k_dim),
                inkwell_gguf::GgmlType::Q6K => m.matmul_q6k(&w, &x, rows, k_dim),
                _ => m.matmul_q80(&w, &x, rows, k_dim),
            };

            metal.set_llamacpp_kernels(false);
            let baseline = run(&metal).expect("gemm_batch multi-row matmul");
            metal.set_llamacpp_kernels(true);
            let ported = run(&metal).expect("small-batch ported multi-row matmul");

            assert_eq!(
                baseline.len(),
                rows * n,
                "{ty:?} rows {rows}: output length"
            );
            assert_eq!(
                ported.len(),
                baseline.len(),
                "{ty:?} rows {rows}: output length"
            );
            for (i, (a, b)) in baseline.iter().zip(&ported).enumerate() {
                assert!(
                    (a - b).abs() <= a.abs() * 1e-4 + 1e-2,
                    "{ty:?} rows {rows} element {i} (input row {}, output row {}): \
                     routed small-batch port {b} != gemm_batch {a}",
                    i / n,
                    i % n
                );
            }
        }
    }
    metal.set_llamacpp_kernels(false);
}
/// Diagnostic: effective weight-read bandwidth of the *small-batch* path
/// at Inkling's attention shapes — `gemm_batch_*` with M12's
/// [`MetalBackend::batch_grid`] against the ported
/// `gemv_*_llamacpp_mr{1..5}` — every tile at every `rows` in the sweep,
/// which is what tunes `MetalBackend::lcpp_multirow_tile`.
///
/// Same method as `diagnostic_gemv_bandwidth_ours_vs_llamacpp`: `REPS`
/// identical dispatches in ONE command buffer, timed by that buffer's own
/// `GPUEndTime - GPUStartTime`, best of `ROUNDS`, so the figure excludes
/// the commit/wait round trip. `rows = 1` is in the sweep as a control:
/// there the "port" column is the single-row GEMV that already ships, so
/// its number should match the older diagnostic's.
///
/// GB/s counts the WEIGHT bytes only, and those do not grow with `rows`
/// — the point of a small-batch kernel is to read them once for the whole
/// batch, so a flat GB/s column across `rows` is the win and a column
/// that falls off is the failure.
///
/// Asserts nothing — run with `--nocapture`.
#[test]
#[ignore = "diagnostic only — needs a Metal device"]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn diagnostic_gemv_multirow_bandwidth() {
    const REPS: usize = 16;
    const ROUNDS: usize = 20;
    const WARMUP: usize = 3;

    let mut metal = MetalBackend::new();
    // On for the whole run: this diagnostic names both pipelines
    // explicitly, so the flag is only here to make `lcpp_plan` answer.
    metal.set_llamacpp_kernels(true);
    let metal = &metal;
    let gpu_us = std::cell::Cell::new(0u64);

    println!(
        "\n{:<34} {:>5} {:>6} {:>5} {:>8} {:>9} {:>9}",
        "shape/kernel", "rows", "n", "k", "MB", "ms/disp", "GB/s"
    );

    for (label, ty, n, k_dim) in [
        ("q5k/qkv", inkwell_gguf::GgmlType::Q5K, 6144usize, 4096usize),
        ("q5k/oproj", inkwell_gguf::GgmlType::Q5K, 4096, 4096),
        ("q6k/4096", inkwell_gguf::GgmlType::Q6K, 4096, 4096),
        ("q8_0/attn_r", inkwell_gguf::GgmlType::Q8_0, 512, 4096),
    ] {
        let raw = match ty {
            inkwell_gguf::GgmlType::Q5K => synthetic_q5k(n, k_dim, 1),
            inkwell_gguf::GgmlType::Q6K => synthetic_q6k(n, k_dim, 1),
            _ => synthetic_q8_0_seeded(n, k_dim, 1),
        };
        let mb = raw.len() as f64 / 1e6;
        let bytes = std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw));
        // SAFETY: `bytes` outlives every dispatch below.
        let w = unsafe { metal.gpu.register_no_copy_buffer(&bytes) };
        let k_buf = metal.gpu.buffer(&[u32::try_from(k_dim).unwrap()]);
        let n_buf = metal.gpu.buffer(&[u32::try_from(n).unwrap()]);
        let fallback = match ty {
            inkwell_gguf::GgmlType::Q5K => &metal.gemm_batch_q5k_pipeline,
            inkwell_gguf::GgmlType::Q6K => &metal.gemm_batch_q6k_pipeline,
            _ => &metal.gemm_batch_q8zero_pipeline,
        };

        for rows in [1usize, 2, 3, 4, 6, 8] {
            let x: Vec<f32> = (0..rows * k_dim)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
                .collect();
            let x_buf = metal.gpu.buffer(&x);
            let y: gpu::Buffer<f32> = metal.gpu.alloc(rows * n);
            let rows_buf = metal.gpu.buffer(&[u32::try_from(rows).unwrap()]);

            let run = |name: &str,
                       pipeline: &gpu::Pipeline,
                       threads: usize,
                       groups_n: usize,
                       grid_rows: usize,
                       binds_rows: bool| {
                let mut bufs = vec![&*x_buf.raw, &*w.raw, &*y.raw, &*k_buf.raw, &*n_buf.raw];
                if binds_rows {
                    bufs.push(&rows_buf.raw);
                }
                let body = |enc: &_| {
                    for _ in 0..REPS {
                        gpu::dispatch(
                            enc,
                            pipeline,
                            &bufs,
                            gpu::size(groups_n, grid_rows),
                            gpu::size(threads, 1),
                        );
                    }
                };
                for _ in 0..WARMUP {
                    metal.gpu.run(body);
                }
                let mut best = u64::MAX;
                for _ in 0..ROUNDS {
                    metal.gpu.run_profiled(
                        "bench",
                        body,
                        |_| {},
                        |_| {},
                        |us| gpu_us.set(us),
                        |_| {},
                    );
                    best = best.min(gpu_us.get());
                }
                let ms = best as f64 / 1000.0 / REPS as f64;
                println!(
                    "{:<34} {rows:>5} {n:>6} {k_dim:>5} {mb:>8.2} {ms:>9.4} {:>9.1}",
                    format!("{label}/{name}"),
                    mb / ms,
                );
            };

            let (t, g) = MetalBackend::batch_grid(fallback, n);
            run("ours:gemm_batch", fallback, t, g, rows, false);

            // Every tile, not just the one the table picks: the tile
            // table is a tuning choice and this is what tunes it. `mr1`
            // is the honest floor — it carries the batch on the grid's
            // row axis and reads the weights once per input row, exactly
            // what `rows` separate single-row dispatches would do, in one
            // dispatch. A wider tile has to beat that to earn its place.
            let plans = metal.lcpp_multirow_pipelines(ty).expect("ported format");
            for (mr, pipeline) in (1usize..=5).zip(plans) {
                let plan = QuantGemmPlan {
                    pipeline,
                    rows_per_simdgroup: metal
                        .lcpp_plan(ty, 1)
                        .expect("single-row port")
                        .rows_per_simdgroup,
                    grid_rows: rows.div_ceil(mr),
                    binds_rows: true,
                };
                let (pt, pg) = plan.grid(n);
                run(
                    &format!("lcpp:mr{mr}"),
                    plan.pipeline,
                    pt,
                    pg,
                    plan.grid_rows,
                    true,
                );
            }
        }
    }
}

/// Isolates the proposed expert-major schedule on synthetic, resident weights.
/// Every token chooses the same eight experts: maximum reuse, no SSD or router.
/// Run release + --ignored --nocapture --test-threads=1; no model download needed.
#[test]
#[ignore = "Metal performance experiment, synthetic resident weights"]
fn benchmark_grouped_prefill_iq1s() {
    use std::time::Instant;
    let mut metal = MetalBackend::new();
    metal.set_llamacpp_kernels(true);
    for (dim, intermediate, experts) in [(2048, 512, 8), (4096, 2048, 6)] {
        let mut handles = Vec::new();
        for expert in 0..experts {
            let mut upload = |ty, raw: Vec<u8>| {
                metal
                    .upload_quantized(
                        ty,
                        std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                        (dim * intermediate) as u64,
                    )
                    .unwrap()
            };
            handles.push((
                upload(
                    inkwell_gguf::GgmlType::Iq1S,
                    synthetic_iq1s_raw(intermediate, dim, expert * 3),
                ),
                upload(
                    inkwell_gguf::GgmlType::Iq1S,
                    synthetic_iq1s_raw(intermediate, dim, expert * 3 + 1),
                ),
                upload(
                    inkwell_gguf::GgmlType::Iq3Xxs,
                    synthetic_iq3xxs_raw(dim, intermediate, expert * 3 + 2),
                ),
            ));
        }
        let weights = vec![1.0 / experts as f32; experts];
        for rows in [2, 8, 16] {
            let input: Vec<f32> = (0..rows * dim)
                .map(|i| ((i % 17) as f32 - 8.0) * 0.01)
                .collect();
            let fused = |metal: &mut MetalBackend| {
                let mut output = Vec::new();
                for row in input.chunks_exact(dim) {
                    output.extend(
                        metal
                            .moe_experts_fused_weighted(
                                &handles,
                                &weights,
                                row,
                                dim,
                                intermediate,
                                dim,
                            )
                            .unwrap()
                            .unwrap(),
                    );
                }
                output
            };
            let grouped = |metal: &mut MetalBackend| {
                let mut output = vec![0.0; rows * dim];
                for (&(gate, up, down), &weight) in handles.iter().zip(&weights) {
                    let gate = metal.matmul(gate, &input, rows, dim).unwrap();
                    let up = metal.matmul(up, &input, rows, dim).unwrap();
                    let activated = inkwell_core::swiglu(&gate, &up);
                    let values = metal.matmul(down, &activated, rows, intermediate).unwrap();
                    for (dst, value) in output.iter_mut().zip(values) {
                        *dst += weight * value;
                    }
                }
                output
            };
            let grouped_fused = |metal: &mut MetalBackend| {
                let mut parts = vec![0.0; rows * experts * dim];
                for (expert_index, &expert) in handles.iter().enumerate() {
                    let values = metal
                        .moe_expert_batch(expert, &input, rows, dim, intermediate, dim)
                        .unwrap()
                        .unwrap();
                    for row in 0..rows {
                        let offset = (row * experts + expert_index) * dim;
                        parts[offset..offset + dim]
                            .copy_from_slice(&values[row * dim..(row + 1) * dim]);
                    }
                }
                metal
                    .moe_weighted_sum(&parts, &weights.repeat(rows), rows, experts, dim)
                    .unwrap()
                    .expect("GPU reduction")
            };
            let reference = fused(&mut metal);
            let candidate = grouped_fused(&mut metal);
            assert!(
                reference
                    .iter()
                    .zip(&candidate)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "fused batch keeps the original arithmetic at {dim}x{intermediate}, rows={rows}"
            );
            let actual = grouped(&mut metal);
            let max_error = reference
                .iter()
                .zip(&actual)
                .map(|(&a, &b)| {
                    assert!(a.is_finite() && b.is_finite());
                    (a - b).abs()
                })
                .fold(0.0f32, f32::max);
            let scale = reference.iter().map(|x| x.abs()).fold(1.0f32, f32::max);
            assert!(
                max_error <= 1e-4 * scale,
                "rows={rows}: max_error={max_error}, scale={scale}"
            );
            let mut times = [Vec::new(), Vec::new(), Vec::new()];
            let mut commits = [0; 3];
            // Alternate the order to reduce warm-up and clock bias; compare medians.
            for iteration in 0..8 {
                for variant in [iteration % 3, (iteration + 1) % 3, (iteration + 2) % 3] {
                    let before = metal.gpu.commits();
                    let start = Instant::now();
                    std::hint::black_box(if variant == 0 {
                        fused(&mut metal)
                    } else if variant == 1 {
                        grouped(&mut metal)
                    } else {
                        grouped_fused(&mut metal)
                    });
                    times[variant].push(start.elapsed().as_secs_f64() * 1000.0);
                    commits[variant] = metal.gpu.commits() - before;
                }
            }
            for samples in &mut times {
                samples.sort_by(f64::total_cmp);
            }
            println!(
                "shape={dim}x{intermediate} experts={experts} rows={rows} fused_ms={:.3} grouped_ms={:.3} fused_commits={} grouped_commits={} grouped_fused_ms={:.3} grouped_fused_commits={} max_abs_error={max_error}",
                times[0][4], times[1][4], commits[0], commits[1], times[2][4], commits[2]
            );
        }
        for (gate, up, down) in handles {
            for handle in [gate, up, down] {
                metal.free(handle).unwrap();
            }
        }
    }
}

#[test]
#[ignore = "requires Metal device"]
fn quantized_matmul_batches_iq_rows_in_one_commit() {
    let mut metal = MetalBackend::new();
    for (ty, raw) in [
        (
            inkwell_gguf::GgmlType::Iq1S,
            synthetic_iq1s_raw(257, 256, 1),
        ),
        (
            inkwell_gguf::GgmlType::Iq3Xxs,
            synthetic_iq3xxs_raw(257, 256, 2),
        ),
        (
            inkwell_gguf::GgmlType::Iq4Xs,
            synthetic_iq4xs_raw(257, 256, 3),
        ),
    ] {
        let handle = metal
            .upload_quantized(
                ty,
                std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                257 * 256,
            )
            .unwrap();
        for rows in [1, 2, 7, 16] {
            let input: Vec<f32> = (0..rows * 256)
                .map(|i| ((i % 17) as f32 - 8.0) * 0.01)
                .collect();
            let expected: Vec<_> = input
                .chunks_exact(256)
                .flat_map(|row| metal.matvec(handle, row).unwrap())
                .collect();
            let before = metal.gpu.commits();
            let actual = metal.matmul(handle, &input, rows, 256).unwrap();
            assert_eq!(actual, expected, "format={ty:?}, rows={rows}");
            assert_eq!(
                metal.gpu.commits() - before,
                1,
                "format={ty:?}, rows={rows}"
            );
        }
        let before = metal.gpu.commits();
        assert!(metal.matmul(handle, &[], 0, 256).unwrap().is_empty());
        assert_eq!(metal.gpu.commits(), before);
        assert!(metal.matmul(handle, &[0.0; 255], 1, 256).is_err());
        assert!(metal.matmul(handle, &[0.0; 255], 1, 255).is_err());
        assert!(metal.matmul(handle, &[0.0; 510], 2, 255).is_err());
        assert!(metal.matmul(handle, &[0.0; 511], 2, 256).is_err());
        assert_eq!(
            metal.gpu.commits(),
            before,
            "invalid shapes must not dispatch"
        );
        metal.free(handle).unwrap();
    }
}

/// Compare the old per-row submission with the same kernels encoded together.
#[test]
#[ignore = "Metal timing experiment with synthetic resident matrices"]
fn benchmark_iq_matmul_submission_batching() {
    use std::time::Instant;
    let mut metal = MetalBackend::new();
    for (ty, n, k, raw) in [
        (
            inkwell_gguf::GgmlType::Iq1S,
            512,
            2048,
            synthetic_iq1s_raw(512, 2048, 5),
        ),
        (
            inkwell_gguf::GgmlType::Iq3Xxs,
            2048,
            512,
            synthetic_iq3xxs_raw(2048, 512, 6),
        ),
        (
            inkwell_gguf::GgmlType::Iq4Xs,
            2048,
            512,
            synthetic_iq4xs_raw(2048, 512, 7),
        ),
    ] {
        let handle = metal
            .upload_quantized(
                ty,
                std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                (n * k) as u64,
            )
            .unwrap();
        for rows in [2, 8, 16] {
            let input: Vec<_> = (0..rows * k)
                .map(|i| ((i % 17) as f32 - 8.0) * 0.01)
                .collect();
            let old = || {
                input
                    .chunks_exact(k)
                    .flat_map(|row| metal.matvec(handle, row).unwrap())
                    .collect::<Vec<_>>()
            };
            let new = || metal.matmul(handle, &input, rows, k).unwrap();
            assert_eq!(old(), new());
            let mut samples = [Vec::new(), Vec::new()];
            for iteration in 0..12 {
                for mode in [iteration % 2, 1 - iteration % 2] {
                    let start = Instant::now();
                    std::hint::black_box(if mode == 0 { old() } else { new() });
                    samples[mode].push(start.elapsed().as_secs_f64() * 1000.0);
                }
            }
            for timings in &mut samples {
                timings.sort_by(f64::total_cmp);
            }
            println!(
                "format={ty:?} shape={n}x{k} rows={rows} old_ms={:.3} new_ms={:.3} speedup={:.2}x",
                samples[0][6],
                samples[1][6],
                samples[0][6] / samples[1][6]
            );
        }
        metal.free(handle).unwrap();
    }
}

#[test]
#[ignore = "requires Metal device"]
fn fused_expert_batch_matches_single_token_and_commits_once() {
    let mut metal = MetalBackend::new();
    let (dim, intermediate) = (256, 256);
    for down_type in [
        inkwell_gguf::GgmlType::Iq3Xxs,
        inkwell_gguf::GgmlType::Iq4Xs,
    ] {
        let mut upload = |ty, raw: Vec<u8>| {
            metal
                .upload_quantized(
                    ty,
                    std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                    (dim * intermediate) as u64,
                )
                .unwrap()
        };
        let gate = upload(
            inkwell_gguf::GgmlType::Iq1S,
            synthetic_iq1s_raw(intermediate, dim, 3),
        );
        let up = upload(
            inkwell_gguf::GgmlType::Iq1S,
            synthetic_iq1s_raw(intermediate, dim, 4),
        );
        let down = upload(
            down_type,
            if down_type == inkwell_gguf::GgmlType::Iq3Xxs {
                synthetic_iq3xxs_raw(dim, intermediate, 5)
            } else {
                synthetic_iq4xs_raw(dim, intermediate, 5)
            },
        );
        let expert = (gate, up, down);
        for optimized in [false, true] {
            metal.set_llamacpp_kernels(optimized);
            for rows in [1, 2, 7, 9, 15, 16] {
                let input: Vec<_> = (0..rows * dim)
                    .map(|i| ((i % 17) as f32 - 8.0) * 0.01)
                    .collect();
                let expected: Vec<_> = input
                    .chunks_exact(dim)
                    .flat_map(|row| {
                        metal
                            .moe_experts_fused(&[expert], row, dim, intermediate, dim)
                            .unwrap()
                            .unwrap()
                            .remove(0)
                    })
                    .collect();
                let before = metal.gpu.commits();
                let actual = metal
                    .moe_expert_batch(expert, &input, rows, dim, intermediate, dim)
                    .unwrap()
                    .expect("eligible expert batch");
                assert_eq!(actual, expected, "rows={rows}, down={down_type:?}");
                assert_eq!(metal.gpu.commits() - before, 1);
            }
        }
        let one_input = vec![0.125; dim];
        let expected = metal
            .moe_experts_fused_weighted(&[expert], &[0.7], &one_input, dim, intermediate, dim)
            .unwrap()
            .unwrap();
        let pending = metal
            .moe_experts_fused_weighted_begin(&[expert], &[0.7], &one_input, dim, intermediate, dim)
            .unwrap()
            .unwrap();
        assert_eq!(
            metal.moe_experts_fused_weighted_finish(pending).unwrap(),
            expected
        );
        let before = metal.gpu.commits();
        for rows in [0, 17] {
            assert!(
                metal
                    .moe_expert_batch(expert, &vec![0.0; rows * dim], rows, dim, intermediate, dim)
                    .unwrap()
                    .is_none()
            );
        }
        assert!(
            metal
                .moe_expert_batch(expert, &[0.0; 3], 2, dim, intermediate, dim)
                .unwrap()
                .is_none()
        );
        assert!(
            metal
                .moe_expert_batch(
                    (DeviceHandle(u64::MAX), up, down),
                    &vec![0.0; 2 * dim],
                    2,
                    dim,
                    intermediate,
                    dim
                )
                .unwrap()
                .is_none()
        );
        assert_eq!(metal.gpu.commits(), before);
        for handle in [gate, up, down] {
            metal.free(handle).unwrap();
        }
    }
}

#[test]
#[ignore = "requires Metal device"]
fn moe_weighted_sum_preserves_row_weights_and_rejects_bad_shapes() {
    let metal = MetalBackend::new();
    let inputs: Vec<f32> = (0..30).map(|i| i as f32).collect();
    let weights = [0.5, 0.25, -0.125, 0.125, -0.25, 0.5];
    let mut expected = vec![0.0; 10];
    for row in 0..2 {
        for expert in 0..3 {
            for column in 0..5 {
                expected[row * 5 + column] +=
                    weights[row * 3 + expert] * inputs[(row * 3 + expert) * 5 + column];
            }
        }
    }
    let before = metal.gpu.commits();
    assert_eq!(
        metal
            .moe_weighted_sum(&inputs, &weights, 2, 3, 5)
            .unwrap()
            .unwrap(),
        expected
    );
    assert_eq!(metal.gpu.commits() - before, 1);
    let before = metal.gpu.commits();
    assert!(
        metal
            .moe_weighted_sum(&inputs[..29], &weights, 2, 3, 5)
            .is_err()
    );
    assert!(
        metal
            .moe_weighted_sum(&inputs, &weights[..5], 2, 3, 5)
            .is_err()
    );
    assert!(metal.moe_weighted_sum(&[], &[], 2, 0, 5).is_err());
    assert!(
        metal
            .moe_weighted_sum(&[], &[], 0, 3, 5)
            .unwrap()
            .unwrap()
            .is_empty()
    );
    assert_eq!(metal.gpu.commits(), before);
}

fn graph_experts(
    metal: &mut MetalBackend,
    dim: usize,
    intermediate: usize,
    count: usize,
    rows: usize,
    slots: usize,
    iq4: bool,
) -> Vec<inkwell_core::RoutedExpert> {
    (0..count)
        .map(|expert| {
            let mut upload = |ty, raw: Vec<u8>| {
                metal
                    .upload_quantized(
                        ty,
                        std::sync::Arc::new(inkwell_core::GpuBytes::from_slice(&raw)),
                        (dim * intermediate) as u64,
                    )
                    .unwrap()
            };
            let gate = upload(
                inkwell_gguf::GgmlType::Iq1S,
                synthetic_iq1s_raw(intermediate, dim, expert * 3),
            );
            let up = upload(
                inkwell_gguf::GgmlType::Iq1S,
                synthetic_iq1s_raw(intermediate, dim, expert * 3 + 1),
            );
            let down = if iq4 {
                upload(
                    inkwell_gguf::GgmlType::Iq4Xs,
                    synthetic_iq4xs_raw(dim, intermediate, expert * 3 + 2),
                )
            } else {
                upload(
                    inkwell_gguf::GgmlType::Iq3Xxs,
                    synthetic_iq3xxs_raw(dim, intermediate, expert * 3 + 2),
                )
            };
            let destinations = (0..rows * slots)
                .filter(|&dst| {
                    // Rotates expert order per token and makes nonuniform group sizes.
                    (dst / slots + dst % slots) % count == expert
                })
                .collect();
            inkwell_core::RoutedExpert {
                weights: (gate, up, down),
                destinations,
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn graph_reference(
    metal: &mut MetalBackend,
    experts: &[inkwell_core::RoutedExpert],
    input: &[f32],
    weights: &[f32],
    rows: usize,
    slots: usize,
    dim: usize,
    intermediate: usize,
) -> Vec<f32> {
    let mut output = Vec::new();
    for row in 0..rows {
        let selected: Vec<_> = (0..slots)
            .map(|rank| {
                experts
                    .iter()
                    .find(|e| e.destinations.contains(&(row * slots + rank)))
                    .unwrap()
                    .weights
            })
            .collect();
        output.extend(
            metal
                .moe_experts_fused_weighted(
                    &selected,
                    &weights[row * slots..(row + 1) * slots],
                    &input[row * dim..(row + 1) * dim],
                    dim,
                    intermediate,
                    dim,
                )
                .unwrap()
                .unwrap(),
        );
    }
    output
}

#[test]
#[ignore = "Metal device; command graph parity and routing validation"]
fn moe_graph_matches_rank_order_and_rejects_invalid_routes() {
    let mut metal = MetalBackend::new();
    metal.set_moe_command_graph(true);
    for lcpp in [false, true] {
        metal.set_llamacpp_kernels(lcpp);
        for iq4 in [false, true] {
            for (rows, count, slots) in [(3, 3, 2), (9, 1, 1), (9, 5, 3), (16, 6, 6), (16, 8, 8)] {
                let (dim, intermediate) = (512, 256);
                let experts = graph_experts(&mut metal, dim, intermediate, count, rows, slots, iq4);
                let input: Vec<f32> = (0..rows * dim)
                    .map(|i| ((i * 17 % 73) as f32 - 36.0) * 0.01)
                    .collect();
                let weights: Vec<f32> = (0..rows * slots)
                    .map(|i| (i % 7 + 1) as f32 / 19.0)
                    .collect();
                let expected = graph_reference(
                    &mut metal,
                    &experts,
                    &input,
                    &weights,
                    rows,
                    slots,
                    dim,
                    intermediate,
                );
                let before = metal.gpu.commits();
                let actual = metal
                    .moe_routed_batch(
                        &experts,
                        &input,
                        &weights,
                        rows,
                        slots,
                        dim,
                        intermediate,
                        dim,
                    )
                    .unwrap()
                    .unwrap();
                assert_eq!(metal.gpu.commits() - before, 1);
                assert_eq!(actual.len(), expected.len());
                for (index, (a, b)) in actual.iter().zip(&expected).enumerate() {
                    assert!(a.is_finite() && b.is_finite());
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "row/rank mapping {index}, lcpp={lcpp}, iq4={iq4}, rows={rows}"
                    );
                }
                let mut invalid = experts.clone();
                invalid[0].destinations[0] = rows * slots;
                let before = metal.gpu.commits();
                assert!(
                    metal
                        .moe_routed_batch(
                            &invalid,
                            &input,
                            &weights,
                            rows,
                            slots,
                            dim,
                            intermediate,
                            dim
                        )
                        .is_err()
                );
                invalid = experts.clone();
                invalid[0].destinations[0] = experts[0].destinations[1];
                assert!(
                    metal
                        .moe_routed_batch(
                            &invalid,
                            &input,
                            &weights,
                            rows,
                            slots,
                            dim,
                            intermediate,
                            dim
                        )
                        .is_err()
                );
                invalid = experts.clone();
                invalid[0].destinations.pop();
                assert!(
                    metal
                        .moe_routed_batch(
                            &invalid,
                            &input,
                            &weights,
                            rows,
                            slots,
                            dim,
                            intermediate,
                            dim
                        )
                        .is_err()
                );
                assert!(
                    metal
                        .moe_routed_batch(
                            &experts,
                            &input[..input.len() - 1],
                            &weights,
                            rows,
                            slots,
                            dim,
                            intermediate,
                            dim
                        )
                        .is_err()
                );
                invalid = experts.clone();
                invalid[0].weights.0 = DeviceHandle(u64::MAX);
                assert!(
                    metal
                        .moe_routed_batch(
                            &invalid,
                            &input,
                            &weights,
                            rows,
                            slots,
                            dim,
                            intermediate,
                            dim
                        )
                        .unwrap()
                        .is_none()
                );
                invalid[0].weights.0 = experts[0].weights.2;
                assert!(
                    metal
                        .moe_routed_batch(
                            &invalid,
                            &input,
                            &weights,
                            rows,
                            slots,
                            dim,
                            intermediate,
                            dim
                        )
                        .unwrap()
                        .is_none()
                );
                assert_eq!(metal.gpu.commits(), before);
                for expert in experts {
                    for handle in [expert.weights.0, expert.weights.1, expert.weights.2] {
                        metal.free(handle).unwrap();
                    }
                }
            }
        }
    }
    metal.set_moe_command_graph(false);
    assert!(!metal.moe_routed_batch_enabled());
    assert!(
        metal
            .moe_routed_batch(&[], &[], &[], 0, 0, 0, 0, 0)
            .unwrap()
            .is_none()
    );
}

#[test]
#[ignore = "Metal performance experiment; synthetic resident Inkling experts"]
fn benchmark_moe_command_graph() {
    use std::time::Instant;
    let mut metal = MetalBackend::new();
    metal.set_llamacpp_kernels(true);
    metal.set_moe_command_graph(true);
    let (dim, intermediate) = (4096, 2048);
    for (count, slots) in [(6, 6), (8, 6)] {
        for rows in [2, 8, 16] {
            if count == 8 && rows == 2 {
                continue;
            }
            let experts = graph_experts(&mut metal, dim, intermediate, count, rows, slots, false);
            let input: Vec<f32> = (0..rows * dim)
                .map(|i| ((i * 7 % 59) as f32 - 29.0) * 0.01)
                .collect();
            let weights: Vec<f32> = (0..rows * slots)
                .map(|i| (i % 5 + 1) as f32 / 17.0)
                .collect();
            let expected = graph_reference(
                &mut metal,
                &experts,
                &input,
                &weights,
                rows,
                slots,
                dim,
                intermediate,
            );
            let mut times = [Vec::new(), Vec::new(), Vec::new()];
            let mut commits = [0; 3];
            for iteration in 0..12 {
                for variant in [iteration % 3, (iteration + 1) % 3, (iteration + 2) % 3] {
                    let before = metal.gpu.commits();
                    let started = Instant::now();
                    let actual = match variant {
                        0 => graph_reference(
                            &mut metal,
                            &experts,
                            &input,
                            &weights,
                            rows,
                            slots,
                            dim,
                            intermediate,
                        ),
                        1 => {
                            let mut parts = vec![0.0; rows * slots * dim];
                            for expert in &experts {
                                let gathered: Vec<f32> = expert
                                    .destinations
                                    .iter()
                                    .flat_map(|dst| {
                                        let row = dst / slots;
                                        input[row * dim..(row + 1) * dim].iter().copied()
                                    })
                                    .collect();
                                let values = metal
                                    .moe_expert_batch(
                                        expert.weights,
                                        &gathered,
                                        expert.destinations.len(),
                                        dim,
                                        intermediate,
                                        dim,
                                    )
                                    .unwrap()
                                    .unwrap();
                                for (src, &dst) in expert.destinations.iter().enumerate() {
                                    parts[dst * dim..(dst + 1) * dim]
                                        .copy_from_slice(&values[src * dim..(src + 1) * dim]);
                                }
                            }
                            metal
                                .moe_weighted_sum(&parts, &weights, rows, slots, dim)
                                .unwrap()
                                .unwrap()
                        }
                        _ => metal
                            .moe_routed_batch(
                                &experts,
                                &input,
                                &weights,
                                rows,
                                slots,
                                dim,
                                intermediate,
                                dim,
                            )
                            .unwrap()
                            .unwrap(),
                    };
                    let ms = started.elapsed().as_secs_f64() * 1000.0;
                    commits[variant] = metal.gpu.commits() - before;
                    if iteration >= 3 {
                        times[variant].push(ms);
                    }
                    assert_eq!(actual.len(), expected.len());
                    for (a, b) in actual.iter().zip(&expected) {
                        assert_eq!(a.to_bits(), b.to_bits());
                    }
                    std::hint::black_box(actual);
                }
            }
            for samples in &mut times {
                samples.sort_by(f64::total_cmp);
            }
            println!(
                "experts={count} slots={slots} rows={rows} token_ms={:.3} grouped_ms={:.3} graph_ms={:.3} commits={commits:?}",
                times[0][4], times[1][4], times[2][4]
            );
            assert_eq!(commits[2], 1);
            for expert in experts {
                for handle in [expert.weights.0, expert.weights.1, expert.weights.2] {
                    metal.free(handle).unwrap();
                }
            }
        }
    }
}

/// Same binary, alternating complete graph calls, exact same routes and buffers.
/// Five warm-ups and 21 measured samples per variant; three independent rounds.
#[test]
#[ignore = "Metal campaign benchmark: complete resident routed block"]
fn benchmark_splash_campaign() {
    run_splash_campaign(false);
}

#[test]
#[ignore = "Metal campaign benchmark: IQ4_XS down projection"]
fn benchmark_splash_campaign_iq4() {
    run_splash_campaign(true);
}

fn run_splash_campaign(iq4: bool) {
    use std::time::Instant;
    let down_format = if iq4 { "IQ4_XS" } else { "IQ3_XXS" };
    let mut metal = MetalBackend::new();
    metal.set_llamacpp_kernels(true);
    metal.set_moe_command_graph(true);
    let (dim, intermediate) = (4096, 2048);
    for (count, slots, rows) in [(6, 6, 8), (6, 6, 16), (8, 6, 8), (8, 6, 16)] {
        let experts = graph_experts(&mut metal, dim, intermediate, count, rows, slots, iq4);
        let input: Vec<f32> = (0..rows * dim)
            .map(|i| ((i * 7 % 59) as f32 - 29.0) * 0.01)
            .collect();
        let weights: Vec<f32> = (0..rows * slots)
            .map(|i| (i % 5 + 1) as f32 / 17.0)
            .collect();
        let expected = graph_reference(
            &mut metal,
            &experts,
            &input,
            &weights,
            rows,
            slots,
            dim,
            intermediate,
        );
        for round in 0..3 {
            let mut samples = [Vec::new(), Vec::new()];
            for iteration in 0..26 {
                for variant in [(iteration + round) % 2, 1 - (iteration + round) % 2] {
                    metal.moe_graph.as_mut().unwrap().optimized = variant == 1;
                    let before = metal.gpu.commits();
                    let start = Instant::now();
                    let actual = metal
                        .moe_routed_batch(
                            &experts,
                            &input,
                            &weights,
                            rows,
                            slots,
                            dim,
                            intermediate,
                            dim,
                        )
                        .unwrap()
                        .unwrap();
                    let ms = start.elapsed().as_secs_f64() * 1000.0;
                    assert_eq!(metal.gpu.commits() - before, 1);
                    assert_eq!(actual.len(), expected.len());
                    for (a, b) in actual.iter().zip(&expected) {
                        assert!(a.is_finite() && b.is_finite());
                        assert_eq!(a.to_bits(), b.to_bits());
                    }
                    if iteration >= 5 {
                        samples[variant].push(ms);
                    }
                    std::hint::black_box(actual);
                }
            }
            for times in &mut samples {
                times.sort_by(f64::total_cmp);
            }
            println!(
                "CAMPAIGN down={down_format} experts={count} slots={slots} rows={rows} round={round} baseline_ms={:.6} candidate_ms={:.6} speedup={:.4}",
                samples[0][10],
                samples[1][10],
                samples[0][10] / samples[1][10]
            );
        }
        for expert in experts {
            for handle in [expert.weights.0, expert.weights.1, expert.weights.2] {
                metal.free(handle).unwrap();
            }
        }
    }
}
