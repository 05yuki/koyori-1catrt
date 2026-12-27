// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! How many paged KV blocks Muse-Glimmer gets once weights, drafter scratch and the ring are reserved.

use anyhow::Result;
use onecat_ops::{Session, device_query};
use onecat_plan::{SM70ExecutionPlan, VramBudget};
use onecat_weights::WeightArena;

use crate::blocks::dflash2::DFlash2Meta;

#[allow(clippy::too_many_arguments)]
pub(super) fn budget_shared_kv_blocks(
    sess: &Session,
    arena: &WeightArena,
    plan: &SM70ExecutionPlan,
    tp: usize,
    num_layers: usize,
    block_size: usize,
    local_kv_heads: usize,
    head_dim: usize,
    df_meta: Option<&DFlash2Meta>,
    df_in_ring: bool,
    df_max_batch: usize,
    max_step_tokens: usize,
    model_max_pos: usize,
    swa_fixed_bytes: usize,
    extra_weight_bytes: usize,
) -> Result<usize> {
    let main_data =
        (block_size * local_kv_heads * head_dim * plan.kv_codec.bytes_per_elem_x2()) / 2;
    let main_scale = if plan.kv_codec.has_scales() {
        block_size * local_kv_heads * std::mem::size_of::<f32>()
    } else {
        0
    };
    let main_per_blk = (num_layers * 2 * (main_data + main_scale)).max(1);
    let df_kv_codec = std::env::var("ONECAT_DFLASH_KV_CODEC")
        .ok()
        .and_then(|v| onecat_plan::KvCodecKind::parse_str(&v).ok())
        .unwrap_or(onecat_plan::KvCodecKind::P12);
    let (df_per_blk, df_scratch_no_rope, df_rope_per_blk) = match df_meta {
        Some(dm) => (
            dm.kv_bytes_per_block(tp, block_size, df_kv_codec),
            if arena.has("dflash2.fc.p12_sm") {
                dm.estimate_p12_scratch_vram_bytes(tp, df_max_batch, max_step_tokens)
            } else {
                dm.estimate_scratch_vram_bytes(tp, df_max_batch, max_step_tokens)
            },
            block_size * ((dm.rope_table_bytes(8192).saturating_sub(dm.rope_table_bytes(4096))) / 4096),
        ),
        None => (0, 0, 0),
    };
    let _ = extra_weight_bytes;
    let per_blk = main_per_blk + if df_in_ring { 0 } else { df_per_blk };
    let main_rope_per_tok = head_dim * 4;
    let rope_per_blk = block_size * main_rope_per_tok + df_rope_per_blk;
    let step_io_per_blk = 16usize;
    let free_now = device_query(sess.device_id())
        .map_or(plan.vram.kv_cache_bytes, |q| q.free_vram_bytes) as usize;
    let graph_headroom = if df_meta.is_some() && plan.enable_cudagraph {
        464 * 1024 * 1024
    } else {
        256 * 1024 * 1024
    };
    let cpu_kv_tokens = crate::blocks::cpu_kv_fold12::cpu_kv_tokens_from_env();
    let min_rope_pos = plan.max_context.max(cpu_kv_tokens).max(4096).min(model_max_pos);
    let min_rope_bytes = min_rope_pos * main_rope_per_tok
        + df_meta.map_or(0, |dm| dm.rope_table_bytes(min_rope_pos));

    let usable_pre_rope = free_now
        .saturating_sub(df_scratch_no_rope)
        .saturating_sub(graph_headroom)
        .saturating_sub(swa_fixed_bytes);

    let blocks = if cpu_kv_tokens > 0 {
        usable_pre_rope.saturating_sub(min_rope_bytes) / per_blk
    } else if swa_fixed_bytes > 0 {
        let cand = (usable_pre_rope / (per_blk + rope_per_blk + step_io_per_blk))
            .min(model_max_pos / block_size.max(1));
        if cand * block_size < min_rope_pos {
            usable_pre_rope.saturating_sub(min_rope_bytes) / (per_blk + step_io_per_blk)
        } else {
            cand
        }
    } else {
        (usable_pre_rope.saturating_sub(min_rope_bytes) / (per_blk + step_io_per_blk))
            .min(plan.vram.num_kv_blocks.max(1))
    };

    tracing::info!(
        free_now_mib = free_now / (1024 * 1024),
        df_scratch_no_rope_mib = df_scratch_no_rope / (1024 * 1024),
        min_rope_mib = min_rope_bytes / (1024 * 1024),
        graph_headroom_mib = graph_headroom / (1024 * 1024),
        swa_fixed_mib = swa_fixed_bytes / (1024 * 1024),
        usable_pre_rope_mib = usable_pre_rope / (1024 * 1024),
        blocks,
        per_blk,
        rope_per_blk,
        "muse_glimmer live KV budget"
    );

    if cpu_kv_tokens == 0 {
        VramBudget::require_blocks(blocks, 2)?;
    }
    Ok(blocks)
}
