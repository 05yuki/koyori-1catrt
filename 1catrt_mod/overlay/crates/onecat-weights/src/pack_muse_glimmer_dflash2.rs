// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — DFlash-2 sidecar packer for Muse-Glimmer (W4A16_NVFP4 QAT & BF16/FP16)
// with 256-aligned zero-padding for `candidate_selector.{predecessor,successor}_codebook`.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::hf_linear::{
    RankCtx, ShardMode, emit_fp16_tensor, emit_fused_gate_up, emit_sharded_linear, has_linear, slice_2d_for_rank,
};
use crate::p12_pack::{emit_p12_bf16_tensor, pack_bf16_to_p12};
use crate::pack_ops::concat_rows;
use crate::source::SourceDtype;
use crate::onecw_writer::OnecwWriter;
use crate::pack_dflash2::{
    DFlash2SourceKind, DFlash2Spec, detect_dflash2_source, pack_dflash2_replicated_phase,
    pack_dflash2_sharded_phase,
};
use crate::pack_ops::bytes_to_fp16;
use crate::safetensors::SafetensorsSource;
use crate::source::WeightSource;

use super::{emit_rep_fp16_all, emit_rep_linear_all, emit_rep_raw_all};

const LAYER_REP_KEYS: [&str; 8] = [
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "attention_conv.base_kernel",
    "attention_conv.kernel_projection.weight",
    "mlp_conv.base_kernel",
    "mlp_conv.kernel_projection.weight",
];

fn open_st_dflash2(path: &Path) -> Result<(SafetensorsSource, DFlash2Spec, &'static str)> {
    let cfg_path = path.join("config.json");
    let root: Value = serde_json::from_slice(
        &fs::read(&cfg_path).with_context(|| format!("failed reading '{}'", cfg_path.display()))?,
    )
    .with_context(|| format!("failed parsing '{}'", cfg_path.display()))?;
    let spec = DFlash2Spec::from_safetensors_config(&root)?;
    let src = SafetensorsSource::open(path)?;
    let prefix = if has_linear(&src, "fc") {
        ""
    } else if has_linear(&src, "model.fc") {
        "model"
    } else {
        bail!("DFlash-2 checkpoint missing 'fc' / 'model.fc'");
    };
    Ok((src, spec, prefix))
}

fn join_pfx(prefix: &str, rel: &str) -> String {
    if prefix.is_empty() {
        rel.to_string()
    } else {
        format!("{prefix}.{rel}")
    }
}

pub(super) fn emit_replicated(
    df_dir: &Path,
    writers: &mut [OnecwWriter],
    tp: usize,
    prepack_qpn2: bool,
    use_p12: bool,
) -> Result<()> {
    match detect_dflash2_source(df_dir)? {
        Some(DFlash2SourceKind::Gguf) => {
            let _ = pack_dflash2_replicated_phase(df_dir, writers, tp)?;
            return Ok(());
        }
        Some(DFlash2SourceKind::Safetensors) => {}
        None => bail!("'{}' is not a recognized DFlash-2 source", df_dir.display()),
    }
    let (src, spec, pfx) = open_st_dflash2(df_dir)?;
    let meta = spec.encode_meta_i32();
    let mb: Vec<u8> = meta.iter().flat_map(|v| v.to_le_bytes()).collect();
    let sh = vec![meta.len() as i64];
    emit_rep_raw_all(
        writers,
        "dflash2.meta",
        &mb,
        "int32",
        "row_major",
        sh.clone(),
        1.0,
    )?;
    emit_rep_raw_all(
        writers,
        "dflash2.config_meta",
        &mb,
        "int32",
        "row_major",
        sh,
        1.0,
    )?;

    let fc_key = format!("{}.weight", join_pfx(pfx, "fc"));
    if use_p12 && src.meta(&fc_key).is_some_and(|m| m.dtype == SourceDtype::Bf16 && m.shape.len() == 2 && m.shape[1] % 16 == 0) {
        let sh = src.meta(&fc_key).context("missing fc meta")?.shape.clone();
        let raw = src.read_tensor_vec(&fc_key)?;
        let p = pack_bf16_to_p12(&raw, sh[0], sh[1])?;
        for b in p.into_blobs("dflash2.fc", sh[0], sh[1]) {
            emit_rep_raw_all(writers, &b.name, &b.bytes, b.dtype, "row_major", b.shape, 1.0)?;
        }
    } else {
        emit_rep_linear_all(
            writers,
            &src,
            &join_pfx(pfx, "fc"),
            "dflash2.fc",
            prepack_qpn2,
        )?;
    }
    emit_rep_fp16_all(
        writers,
        &src,
        &join_pfx(pfx, "hidden_norm.weight"),
        "dflash2.hidden_norm.weight",
    )?;
    emit_rep_fp16_all(
        writers,
        &src,
        &join_pfx(pfx, "norm.weight"),
        "dflash2.norm.weight",
    )?;

    for d in 0..spec.num_layers {
        for rel_s in LAYER_REP_KEYS {
            let rel = format!("layers.{d}.{rel_s}");
            let src_k = join_pfx(pfx, &rel);
            if use_p12
                && rel_s.ends_with(".kernel_projection.weight")
                && src.meta(&src_k).is_some_and(|m| {
                    m.dtype == SourceDtype::Bf16
                        && m.shape.len() == 2
                        && m.shape[0] >= 64
                        && m.shape[1] >= 64
                        && m.shape[0] % 16 == 0
                        && m.shape[1] % 16 == 0
                })
            {
                let sh = src.meta(&src_k).context("missing kernel_projection meta")?.shape.clone();
                let raw = src.read_tensor_vec(&src_k)?;
                let p = pack_bf16_to_p12(&raw, sh[0], sh[1])?;
                let dst_pfx = format!("dflash2.layers.{d}.{}", rel_s.trim_end_matches(".weight"));
                for b in p.into_blobs(&dst_pfx, sh[0], sh[1]) {
                    emit_rep_raw_all(writers, &b.name, &b.bytes, b.dtype, "row_major", b.shape, 1.0)?;
                }
            } else {
                emit_rep_fp16_all(writers, &src, &src_k, &format!("dflash2.{rel}"))?;
            }
        }
    }
    let sel_hp = "candidate_selector.hidden_projection.weight";
    let sel_src = join_pfx(pfx, sel_hp);
    if src.meta(&sel_src).is_some() {
        emit_rep_fp16_all(writers, &src, &sel_src, &format!("dflash2.{sel_hp}"))?;
    }
    Ok(())
}

pub(super) fn emit_sharded(
    df_dir: &Path,
    writers: &mut [OnecwWriter],
    tp: usize,
    padded_vocab: usize,
    prepack_qpn2: bool,
    use_p12: bool,
) -> Result<()> {
    match detect_dflash2_source(df_dir)? {
        Some(DFlash2SourceKind::Gguf) => {
            let _ = pack_dflash2_sharded_phase(df_dir, writers, tp)?;
            return Ok(());
        }
        Some(DFlash2SourceKind::Safetensors) => {}
        None => bail!("'{}' is not a recognized DFlash-2 source", df_dir.display()),
    }
    let (src, spec, pfx) = open_st_dflash2(df_dir)?;
    let kvh = Some(spec.num_key_value_heads);

    for (rank, writer) in writers.iter_mut().enumerate() {
        let ctx = RankCtx {
            rank,
            tp_size: tp,
            prepack_qpn2,
        };
        for d in 0..spec.num_layers {
            for (rel_s, mode, kv_arg) in [
                ("self_attn.q_proj", ShardMode::Col, None),
                ("self_attn.k_proj", ShardMode::KvCol, kvh),
                ("self_attn.v_proj", ShardMode::KvCol, kvh),
                ("self_attn.o_proj", ShardMode::Row, None),
                ("mlp.down_proj", ShardMode::Row, None),
            ] {
                let rel = format!("layers.{d}.{rel_s}");
                let src_rel = join_pfx(pfx, &rel);
                let dst_rel = format!("dflash2.{rel}");
                let w_key = format!("{src_rel}.weight");
                if use_p12 && src.meta(&w_key).is_some_and(|m| m.dtype == SourceDtype::Bf16) {
                    let (raw, sh, _) = slice_2d_for_rank(&src, &w_key, mode, ctx, kv_arg)?;
                    if sh[1] % 16 == 0 {
                        emit_p12_bf16_tensor(writer, &dst_rel, &raw, sh[0], sh[1])?;
                    } else {
                        emit_sharded_linear(writer, &src, &src_rel, &dst_rel, mode, ctx, kv_arg)?;
                    }
                } else {
                    emit_sharded_linear(writer, &src, &src_rel, &dst_rel, mode, ctx, kv_arg)?;
                }
            }
            let g_pfx = join_pfx(pfx, &format!("layers.{d}.mlp.gate_proj"));
            let u_pfx = join_pfx(pfx, &format!("layers.{d}.mlp.up_proj"));
            let gu_dst = format!("dflash2.layers.{d}.mlp.gate_up_proj");
            if use_p12
                && src.meta(&format!("{g_pfx}.weight")).is_some_and(|m| m.dtype == SourceDtype::Bf16)
                && src.meta(&format!("{u_pfx}.weight")).is_some_and(|m| m.dtype == SourceDtype::Bf16)
            {
                let (g_raw, g_sh, _) = slice_2d_for_rank(&src, &format!("{g_pfx}.weight"), ShardMode::Col, ctx, None)?;
                let (u_raw, u_sh, _) = slice_2d_for_rank(&src, &format!("{u_pfx}.weight"), ShardMode::Col, ctx, None)?;
                if g_sh[1] == u_sh[1] && g_sh[1] % 16 == 0 {
                    let merged = concat_rows(&[g_raw.as_slice(), u_raw.as_slice()]);
                    emit_p12_bf16_tensor(writer, &gu_dst, &merged, g_sh[0] + u_sh[0], g_sh[1])?;
                } else {
                    emit_fused_gate_up(writer, &src, &g_pfx, &u_pfx, &gu_dst, ctx)?;
                }
            } else {
                emit_fused_gate_up(writer, &src, &g_pfx, &u_pfx, &gu_dst, ctx)?;
            }
        }
        for cb in [
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        ] {
            let src_key = join_pfx(pfx, cb);
            if src.meta(&src_key).is_some() {
                emit_padded_codebook_shard(
                    writer,
                    &src,
                    &src_key,
                    &format!("dflash2.{cb}"),
                    padded_vocab,
                    rank,
                    tp,
                )?;
            }
        }
    }
    Ok(())
}

fn emit_padded_codebook_shard(
    writer: &mut OnecwWriter,
    src: &SafetensorsSource,
    src_key: &str,
    dst_key: &str,
    padded_vocab: usize,
    rank: usize,
    tp: usize,
) -> Result<()> {
    let meta = src
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing codebook '{src_key}'"))?;
    if meta.shape.len() != 2 {
        bail!("expected 2D codebook '{src_key}', got {:?}", meta.shape);
    }
    let (raw_rows, rank_dim) = (meta.shape[0], meta.shape[1]);
    let target_rows = padded_vocab.max(raw_rows);
    if !target_rows.is_multiple_of(tp) {
        bail!("codebook '{src_key}' target_rows={target_rows} not divisible by tp={tp}");
    }
    let vl = target_rows / tp;
    let r_start = rank * vl;
    let valid_end = (r_start + vl).min(raw_rows);
    let valid_cnt = valid_end.saturating_sub(r_start);
    let mut fp16 = vec![0u8; vl * rank_dim * 2];
    if valid_cnt > 0 {
        let raw = src.read_row_slice(src_key, r_start, valid_cnt)?;
        let conv = bytes_to_fp16(meta.dtype, &raw)?;
        fp16[..conv.len()].copy_from_slice(&conv);
    }
    emit_fp16_tensor(
        writer,
        dst_key.to_string(),
        &fp16,
        vec![vl as i64, rank_dim as i64],
    )
}
