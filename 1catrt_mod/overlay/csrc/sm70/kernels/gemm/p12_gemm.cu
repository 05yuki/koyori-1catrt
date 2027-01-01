#include <type_traits>
// SPDX-License-Identifier: Apache-2.0
// LLM-Fold12 (P12) Lossless 12-bit BF16 Linear for SM70 (Tesla V100).
// - Decode (M <= 12): warp-per-row 128-bit coalesced GEMV, 4-wide __byte_perm PRMT LUT decode,
//   exact FP32 FMA accumulation, CSR escape addition, zero local memory spill.
// - Prefill (M > 12): tiled 128-bit unpack to FP16 workspace + cuBLASLt FP16 GEMM (FP32 acc).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include "../common/sm70_common.cuh"
#include "dense_tiled_hmma.cuh"
#include "fp16_gemm_common.cuh"
#include "p11b_gemv.cuh"
#include "onecat/ops_gemm.h"
#include <cuda_fp16.h>
#include <stdint.h>
#include <cstdio>
#include <map>
#include <tuple>
#include <unordered_map>

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::warp_reduce_sum;

__global__ void __launch_bounds__(256, 4)
k_add_bias_tile_h16(
    __half* __restrict__ y,
    const __half* __restrict__ bias,
    int m,
    int n_total,
    int r0,
    int rn) {
  const size_t total = (size_t)m * (size_t)rn;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int row = (int)(idx / (size_t)rn);
  const int col = (int)(idx % (size_t)rn);
  const size_t out_idx = (size_t)row * (size_t)n_total + (size_t)(r0 + col);
  y[out_idx] = __float2half_rn(__half2float(y[out_idx]) + __half2float(__ldg(bias + r0 + col)));
}


// ============================================================================
// Koyori native p11b SM70 Volta HMMA884 TensorCore decode/verify kernels
// + per-(op, M, N, K) live cudaEvent cost-benefit autotuner (zero static M cutoff).
// ============================================================================

template <int kPushWorld = 0>
__global__ void __launch_bounds__(256, 4)
k_p11b_hmma_bk128_n32_m8(
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ ex3_w,
    const uint2* __restrict__ tile_meta3,
    const uint16_t* __restrict__ b3_vals,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a,
    __half* __restrict__ c,
    uint4* s0_0, uint4* s0_1, uint4* s0_2,
    uint4* s1_0, uint4* s1_1, uint4* s1_2,
    const uint32_t* push_gen,
    int m,
    int n,
    int k,
    int has_escapes) {
  using namespace onecat::sm70::p11b_detail;
  __shared__ __align__(16) uint4 smem_u4[1280];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x);

  const P11BLut4 lut = load_lut4(exp_lut);
  const int n_steps = k >> 7;
  const bool do_tail64 = ((k & 64) != 0);
  const int n16 = k >> 4;
  const int n_tiles = (n16 + 31) >> 5;
  const int n_pairs = (n_tiles + 1) >> 1;

  const int b_r0 = tid >> 4;
  const int b_u4 = tid & 15;
  const int b_c8 = b_u4 << 3;
  const int b_swz = (b_r0 & 7) ^ ((b_r0 & 8) >> 1);
  const int wr_b0 = (b_r0 << 4) | (b_u4 ^ b_swz);
  const int wr_a = (b_r0 << 4) | (b_u4 ^ b_r0);

  const int quad = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col = (quad << 3) | r;
  const int col_swz = r ^ ((quad & 1) << 2);
  const int kw_u4 = warp << 1;
  const int rd_b0 = (col << 4) | (kw_u4 ^ col_swz);
  const int rd_a0 = (r << 4) | (kw_u4 ^ r);

  const int row0 = tile * 32 + b_r0;
  const int row1 = row0 + 16;
  const uint8_t* sm_r0 = sm + static_cast<size_t>(row0) * k;
  const uint32_t* ex3_r0 = ex3_w + static_cast<size_t>(row0) * n_pairs * 96;
  const uint2* meta_r0 = tile_meta3 + static_cast<size_t>(row0) * n_tiles;
  const uint8_t* sm_r1 = sm + static_cast<size_t>(row1) * k;
  const uint32_t* ex3_r1 = ex3_w + static_cast<size_t>(row1) * n_pairs * 96;
  const uint2* meta_r1 = tile_meta3 + static_cast<size_t>(row1) * n_tiles;

  const __half* a_ptr = (tid < 128 && b_r0 < m)
                            ? (a + static_cast<size_t>(b_r0) * k + b_c8)
                            : nullptr;
  if (tid < 128 && b_r0 >= m) {
    smem_u4[1024 + wr_a] = make_uint4(0u, 0u, 0u, 0u);
    smem_u4[1152 + wr_a] = make_uint4(0u, 0u, 0u, 0u);
  }
  const uint32_t sub8 = static_cast<uint32_t>(b_u4 & 1);
  const uint32_t lane_q0 = static_cast<uint32_t>(b_u4 >> 1);
  const uint32_t even_lane = static_cast<uint32_t>(lane & ~1);
  size_t k_off = static_cast<size_t>(b_c8);
  uint2 meta0 = (n_steps > 0) ? __ldg(meta_r0) : make_uint2(0u, 0u);
  uint2 meta1 = (n_steps > 0) ? __ldg(meta_r1) : make_uint2(0u, 0u);
  const uint32_t* ep0 = ex3_r0 + sub8 * 32u + lane_q0;
  const uint32_t* ep1 = ex3_r1 + sub8 * 32u + lane_q0;
  if (n_steps > 0) {
    uint32_t hb0 = 0u, hb1 = 0u;
    const P11BPrefetch8 pf0 = p11b_prefetch8_pair_meta(sm_r0 + k_off, ep0, meta0, b3_vals, lane_q0, 0u, sub8, even_lane, hb0);
    const P11BPrefetch8 pf1 = p11b_prefetch8_pair_meta(sm_r1 + k_off, ep1, meta1, b3_vals, lane_q0, 0u, sub8, even_lane, hb1);
    smem_u4[wr_b0] = p11b_decode8_h16_fast(pf0, lut, hb0);
    smem_u4[wr_b0 + 256] = p11b_decode8_h16_fast(pf1, lut, hb1);
    if (a_ptr != nullptr) {
      smem_u4[1024 + wr_a] = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
  }
  __syncthreads();

  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
  int sb_cur = 0;
  int sa_cur = 1024;

  for (int st = 1; st < n_steps; ++st) {
    k_off += 128u;
    const uint32_t st_in_t = static_cast<uint32_t>(st & 3);
    const uint32_t t = static_cast<uint32_t>(st >> 2);
    const uint32_t is_t1 = t & 1u;
    if (st_in_t == 0u) {
      meta0 = __ldg(meta_r0 + t);
      meta1 = __ldg(meta_r1 + t);
      const size_t base_e = static_cast<size_t>(t >> 1) * 96u + (is_t1 + sub8) * 32u + lane_q0;
      ep0 = ex3_r0 + base_e;
      ep1 = ex3_r1 + base_e;
    } else {
      ep0 += 8;
      ep1 += 8;
    }
    const uint32_t lq = (st_in_t << 3) | lane_q0;
    const P11BRawLoad8 ld0 = p11b_issue_load8_pair(sm_r0 + k_off, ep0, meta0, b3_vals, lq, sub8);
    const P11BRawLoad8 ld1 = p11b_issue_load8_pair(sm_r1 + k_off, ep1, meta1, b3_vals, lq, sub8);
    uint4 na = make_uint4(0u, 0u, 0u, 0u);
    if (a_ptr != nullptr) {
      a_ptr += 128;
      na = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
    onecat::sm70::fp16_detail::hmma_k16_smem_step(
        smem_u4, sb_cur, sa_cur, rd_b0, rd_a0, c0, c1, c2, c3, c4, c5, c6, c7);
    const int sb_nxt = sb_cur ^ 512;
    const int sa_nxt = sa_cur ^ 128;
    smem_u4[sb_nxt + wr_b0] = p11b_finish_decode8_pair(ld0, is_t1, sub8, even_lane, lut);
    smem_u4[sb_nxt + wr_b0 + 256] = p11b_finish_decode8_pair(ld1, is_t1, sub8, even_lane, lut);
    if (a_ptr != nullptr) {
      smem_u4[sa_nxt + wr_a] = na;
    }
    __syncthreads();
    sb_cur = sb_nxt;
    sa_cur = sa_nxt;
  }

  if (n_steps > 0) {
    onecat::sm70::fp16_detail::hmma_k16_smem_step(
        smem_u4, sb_cur, sa_cur, rd_b0, rd_a0, c0, c1, c2, c3, c4, c5, c6, c7);
  }

  if (do_tail64) {
    const int sb_t = sb_cur ^ 512;
    const int sa_t = sa_cur ^ 128;
    const size_t tail_step = (n_steps > 0) ? 128u : 0u;
    if (b_u4 < 8) {
      smem_u4[sb_t + wr_b0] = p11b_load8_h16(sm_r0, ex3_r0, meta_r0, b3_vals, k_off + tail_step, lut);
      smem_u4[sb_t + wr_b0 + 256] = p11b_load8_h16(sm_r1, ex3_r1, meta_r1, b3_vals, k_off + tail_step, lut);
      if (a_ptr != nullptr) {
        smem_u4[sa_t + wr_a] = __ldg(reinterpret_cast<const uint4*>(a_ptr + tail_step));
      }
    }
    __syncthreads();
    if (warp < 4) {
      onecat::sm70::fp16_detail::hmma_k16_smem_step(
          smem_u4, sb_t, sa_t, rd_b0, rd_a0, c0, c1, c2, c3, c4, c5, c6, c7);
    }
  }

  __syncthreads();
  auto sred = reinterpret_cast<float (*)[8][32]>(smem_u4);
  const int r_e = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int r_o = r_e | 2;
  const int col0 = (quad << 3) | (lane & 2);
  sred[warp][r_e][col0 + 0] = c0;
  sred[warp][r_e][col0 + 1] = c1;
  sred[warp][r_o][col0 + 0] = c2;
  sred[warp][r_o][col0 + 1] = c3;
  sred[warp][r_e][col0 + 4] = c4;
  sred[warp][r_e][col0 + 5] = c5;
  sred[warp][r_o][col0 + 4] = c6;
  sred[warp][r_o][col0 + 5] = c7;
  __syncthreads();

  if (has_escapes) {
    // 32-lane warp-parallel CSR escape accumulation (each of 8 warps handles 4 of the 32 rows).
#pragma unroll
    for (int c4 = 0; c4 < 4; ++c4) {
      const int cc = (warp << 2) + c4;
      const int out_col = tile * 32 + cc;
      const int p0 = __ldg(rowptr + out_col);
      const int p1 = __ldg(rowptr + out_col + 1);
      if (p0 < p1) {
        float eacc[8];
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) eacc[rr] = 0.0f;
        for (int p = p0 + lane; p < p1; p += 32) {
          const int ec = __ldg(ecol + p);
          const float ev = __ldg(eval + p);
#pragma unroll
          for (int rr = 0; rr < 8; ++rr) {
            if (rr < m) {
              eacc[rr] = fmaf(ev, __half2float(__ldg(a + static_cast<size_t>(rr) * k + ec)), eacc[rr]);
            }
          }
        }
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
          if (rr < m) {
            float v = eacc[rr];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
            if (lane == 0) sred[0][rr][cc] += v;
          }
        }
      }
    }
    __syncthreads();
  }

  const int elems = m * 32;
  if (tid < elems) {
    const int rr = tid >> 5;
    const int cc = tid & 31;
    const int out_col = tile * 32 + cc;
    float sum = ((sred[0][rr][cc] + sred[1][rr][cc]) +
                 (sred[2][rr][cc] + sred[3][rr][cc])) +
                ((sred[4][rr][cc] + sred[5][rr][cc]) +
                 (sred[6][rr][cc] + sred[7][rr][cc]));
    if (bias != nullptr) {
      sum += __half2float(__ldg(bias + out_col));
    }
    c[static_cast<size_t>(rr) * n + out_col] = __float2half_rn(sum);
  }
  if constexpr (kPushWorld == 4) {
    __syncthreads();
    const int total_u4 = m * 4;
    if (tid < total_u4) {
      const uint32_t slot = (onecat::sm70::nvfp4_detail::dp_ld_cv_u32(push_gen) + 1u) & 1u;
      uint4* const tx0 = (slot == 0u) ? s0_0 : s1_0;
      uint4* const tx1 = (slot == 0u) ? s0_1 : s1_1;
      uint4* const tx2 = (slot == 0u) ? s0_2 : s1_2;
      const int rr = tid >> 2;
      const int u4_col = tid & 3;
      const size_t idx_u4 = (static_cast<size_t>(rr) * n + static_cast<size_t>(tile) * 32) >> 3;
      const uint4 v = reinterpret_cast<const uint4*>(c)[idx_u4 + u4_col];
      const uint4 esc = onecat::sm70::dense_detail::dp_escape_u4(v);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx0 + idx_u4 + u4_col, esc);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx1 + idx_u4 + u4_col, esc);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx2 + idx_u4 + u4_col, esc);
    }
  }
}

template <bool kHasEscapes, bool kGeGlu = false>
__global__ void __launch_bounds__(256, 3)
k_p11b_hmma_bk128_n32_m8_glu(
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ ex3_w,
    const uint2* __restrict__ tile_meta3,
    const uint16_t* __restrict__ b3_vals,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a,
    __half* __restrict__ out_mid,
    int m,
    int inter_local,
    int k) {
  // 256 threads (8 warps = 8 gate rows + 8 up rows), BK = 512 (1 exact p11b tile), 16 KiB SMEM.
  // Shares sA[8][512] across gate & up rows and overlaps up HBM2 loads with gate HMMA.
  using namespace onecat::sm70::p11b_detail;
  __shared__ __align__(16) uint4 smem_u4[1024];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x);
  const int row_g = tile * 8 + warp;
  const int row_u = inter_local + row_g;

  const P11BLut4 lut_raw = load_lut4(exp_lut);
  const bool use_s6 = p11b_lut_all_scaled6_fp16(lut_raw);
  const P11BLut4 lut_s6 = use_s6 ? p11b_lut_to_scaled6_fp16(lut_raw) : lut_raw;
  const bool lo8_fp16 = use_s6 ? false : p11b_lut_lo8_normal_fp16(lut_raw);
  const P11BLut4 lut_fp16 = lo8_fp16 ? p11b_lut_to_fp16_exp(lut_raw) : lut_raw;
  const int n16 = k >> 4;
  const int n8 = k >> 3;
  const int n_tiles = (n16 + 31) >> 5;
  const int n_pairs = (n_tiles + 1) >> 1;
  const bool aligned1024 = ((k & 1023) == 0);
  const uint32_t lane_mask_lt = (1u << lane) - 1u;

  const uint4* sm_g = reinterpret_cast<const uint4*>(sm + static_cast<size_t>(row_g) * k);
  const uint32_t* e3_g = ex3_w + static_cast<size_t>(row_g) * n_pairs * 96 + lane;
  const uint2* mt_g = tile_meta3 + static_cast<size_t>(row_g) * n_tiles;

  const uint4* sm_u = reinterpret_cast<const uint4*>(sm + static_cast<size_t>(row_u) * k);
  const uint32_t* e3_u = ex3_w + static_cast<size_t>(row_u) * n_pairs * 96 + lane;
  const uint2* mt_u = tile_meta3 + static_cast<size_t>(row_u) * n_tiles;

  const uint4* a8_row = (warp < m) ? reinterpret_cast<const uint4*>(a + static_cast<size_t>(warp) * k) : nullptr;

  const int wr_swz = ((warp & 3) << 1) | (warp >> 2);
  const int wr_u4_0 = (warp << 6) | ((lane << 1) ^ wr_swz);
  const int wr_u4_1 = (warp << 6) | (((lane << 1) | 1) ^ wr_swz);

  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int r_swz = ((r & 3) << 1) | (r >> 2);
  const int rd_base0 = (r << 6) | ((warp * 8 + q_split) ^ r_swz);
  const int rd_base1 = (r << 6) | ((warp * 8 + 4 + q_split) ^ r_swz);

  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;

  auto decode_store_b = [&](uint4 v4, uint2 /*meta*/, uint32_t b3,
                            uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, bool active_q) {
    uint4 out0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 out1 = make_uint4(0u, 0u, 0u, 0u);
    if (active_q) {
      if (__builtin_expect(use_s6, 1)) {
        __half2 h0, h1, h2, h3;
        decode4_scaled6_fp16(v4.x, c0, b3 & 0xFu, lut_s6, h0, h1);
        decode4_scaled6_fp16(v4.y, c1, (b3 >> 4) & 0xFu, lut_s6, h2, h3);
        out0 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                          *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
        decode4_scaled6_fp16(v4.z, c2, (b3 >> 8) & 0xFu, lut_s6, h0, h1);
        decode4_scaled6_fp16(v4.w, c3, b3 >> 12, lut_s6, h2, h3);
        out1 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                          *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
      } else if (__builtin_expect(lo8_fp16, 1)) {
        p11b_decode16_direct_fp16(v4, c0, c1, c2, c3, b3, lut_fp16, lut_raw, out0, out1);
      } else {
        __half2 h0, h1, h2, h3;
        decode4_h2_p11b(v4.x, c0, b3 & 0xFu, lut_raw, h0, h1);
        decode4_h2_p11b(v4.y, c1, (b3 >> 4) & 0xFu, lut_raw, h2, h3);
        out0 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                          *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
        decode4_h2_p11b(v4.z, c2, (b3 >> 8) & 0xFu, lut_raw, h0, h1);
        decode4_h2_p11b(v4.w, c3, b3 >> 12, lut_raw, h2, h3);
        out1 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                          *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
      }
    }
    smem_u4[wr_u4_0] = out0;
    smem_u4[wr_u4_1] = out1;
  };

  auto step_glu_tile = [&](int t_idx,
                           uint32_t gc0, uint32_t gc1, uint32_t gc2, uint32_t gc3,
                           uint32_t uc0, uint32_t uc1, uint32_t uc2, uint32_t uc3) {
    const int q = t_idx * 32 + lane;
    const bool act = aligned1024 || q < n16;
    const int aq = q << 1;
    uint4 a0 = make_uint4(0u, 0u, 0u, 0u), a1 = make_uint4(0u, 0u, 0u, 0u);
    if (a8_row != nullptr) {
      if (aligned1024 || aq < n8) a0 = __ldg(a8_row + aq);
      if (aligned1024 || (aq + 1) < n8) a1 = __ldg(a8_row + aq + 1);
    }
    smem_u4[512 + wr_u4_0] = a0;
    smem_u4[512 + wr_u4_1] = a1;

    uint4 vg = make_uint4(0u, 0u, 0u, 0u);
    uint2 mg = make_uint2(0u, 0u);
    uint32_t bg = 0u;
    if (act) {
      vg = __ldcs(sm_g + q);
      mg = __ldg(mt_g + t_idx);
      if (mg.x != 0u && ((mg.x >> lane) & 1u)) {
        bg = static_cast<uint32_t>(__ldg(b3_vals + mg.y + __popc(mg.x & lane_mask_lt)));
      }
    }
    decode_store_b(vg, mg, bg, gc0, gc1, gc2, gc3, act);
    __syncthreads();

    uint4 vu = make_uint4(0u, 0u, 0u, 0u);
    uint2 mu = make_uint2(0u, 0u);
    uint32_t bu = 0u;
    if (act) {
      vu = __ldcs(sm_u + q);
      mu = __ldg(mt_u + t_idx);
      if (mu.x != 0u && ((mu.x >> lane) & 1u)) {
        bu = static_cast<uint32_t>(__ldg(b3_vals + mu.y + __popc(mu.x & lane_mask_lt)));
      }
    }
    onecat::sm70::fp16_detail::hmma_k8_smem_step(smem_u4, 0, 512, rd_base0, rd_base0, g0, g1, g2, g3, g4, g5, g6, g7);
    onecat::sm70::fp16_detail::hmma_k8_smem_step(smem_u4, 0, 512, rd_base1, rd_base1, g0, g1, g2, g3, g4, g5, g6, g7);
    __syncthreads();

    decode_store_b(vu, mu, bu, uc0, uc1, uc2, uc3, act);
    __syncthreads();
    onecat::sm70::fp16_detail::hmma_k8_smem_step(smem_u4, 0, 512, rd_base0, rd_base0, u0, u1, u2, u3, u4, u5, u6, u7);
    onecat::sm70::fp16_detail::hmma_k8_smem_step(smem_u4, 0, 512, rd_base1, rd_base1, u0, u1, u2, u3, u4, u5, u6, u7);
    __syncthreads();
  };

  for (int p = 0; p < n_pairs; ++p) {
    const int t0 = p << 1;
    const int t1 = t0 + 1;
    const uint32_t gw0 = __ldcs(e3_g), gw1 = __ldcs(e3_g + 32), gw2 = __ldcs(e3_g + 64);
    const uint32_t uw0 = __ldcs(e3_u), uw1 = __ldcs(e3_u + 32), uw2 = __ldcs(e3_u + 64);
    e3_g += 96; e3_u += 96;
    step_glu_tile(t0,
                  gw0 & 0xFFFu, (gw0 >> 12) & 0xFFFu, (gw0 >> 24) | ((gw1 & 0xFu) << 8), (gw1 >> 4) & 0xFFFu,
                  uw0 & 0xFFFu, (uw0 >> 12) & 0xFFFu, (uw0 >> 24) | ((uw1 & 0xFu) << 8), (uw1 >> 4) & 0xFFFu);
    if (aligned1024 || t1 < n_tiles) {
      step_glu_tile(t1,
                    (gw1 >> 16) & 0xFFFu, (gw1 >> 28) | ((gw2 & 0xFFu) << 4), (gw2 >> 8) & 0xFFFu, gw2 >> 20,
                    (uw1 >> 16) & 0xFFFu, (uw1 >> 28) | ((uw2 & 0xFFu) << 4), (uw2 >> 8) & 0xFFFu, uw2 >> 20);
    }
  }

  auto red4 = [](float v) -> float {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v;
  };
  const float s6_inv = use_s6 ? 0.015625f : 1.0f;
  g0 = red4(g0) * s6_inv; g1 = red4(g1) * s6_inv; g2 = red4(g2) * s6_inv; g3 = red4(g3) * s6_inv;
  g4 = red4(g4) * s6_inv; g5 = red4(g5) * s6_inv; g6 = red4(g6) * s6_inv; g7 = red4(g7) * s6_inv;
  u0 = red4(u0) * s6_inv; u1 = red4(u1) * s6_inv; u2 = red4(u2) * s6_inv; u3 = red4(u3) * s6_inv;
  u4 = red4(u4) * s6_inv; u5 = red4(u5) * s6_inv; u6 = red4(u6) * s6_inv; u7 = red4(u7) * s6_inv;

  auto sred = reinterpret_cast<float (*)[8][16]>(smem_u4);
  if (q_split == 0) {
    const int r_e = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int r_o = r_e | 2;
    const int col0 = lane & 2;
    sred[warp][r_e][col0 + 0] = g0; sred[warp][r_e][col0 + 1] = g1;
    sred[warp][r_o][col0 + 0] = g2; sred[warp][r_o][col0 + 1] = g3;
    sred[warp][r_e][col0 + 4] = g4; sred[warp][r_e][col0 + 5] = g5;
    sred[warp][r_o][col0 + 4] = g6; sred[warp][r_o][col0 + 5] = g7;
    sred[warp][r_e][8 + col0 + 0] = u0; sred[warp][r_e][8 + col0 + 1] = u1;
    sred[warp][r_o][8 + col0 + 0] = u2; sred[warp][r_o][8 + col0 + 1] = u3;
    sred[warp][r_e][8 + col0 + 4] = u4; sred[warp][r_e][8 + col0 + 5] = u5;
    sred[warp][r_o][8 + col0 + 4] = u6; sred[warp][r_o][8 + col0 + 5] = u7;
  }
  __syncthreads();

  if constexpr (kHasEscapes) {
    // 32-lane warp-parallel CSR escape accumulation for both gate (row_g) and up (row_u).
    const int pg0 = __ldg(rowptr + row_g), pg1 = __ldg(rowptr + row_g + 1);
    if (pg0 < pg1) {
      float eg[8];
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) eg[rr] = 0.0f;
      for (int p = pg0 + lane; p < pg1; p += 32) {
        const int ec = __ldg(ecol + p);
        const float ev = __ldg(eval + p);
        for (int rr = 0; rr < m; ++rr) eg[rr] = fmaf(ev, __half2float(__ldg(a + static_cast<size_t>(rr) * k + ec)), eg[rr]);
      }
      for (int rr = 0; rr < m; ++rr) {
        float v = eg[rr];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
        if (lane == 0) sred[0][rr][warp] += v;
      }
    }
    const int pu0 = __ldg(rowptr + row_u), pu1 = __ldg(rowptr + row_u + 1);
    if (pu0 < pu1) {
      float eu[8];
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) eu[rr] = 0.0f;
      for (int p = pu0 + lane; p < pu1; p += 32) {
        const int ec = __ldg(ecol + p);
        const float ev = __ldg(eval + p);
        for (int rr = 0; rr < m; ++rr) eu[rr] = fmaf(ev, __half2float(__ldg(a + static_cast<size_t>(rr) * k + ec)), eu[rr]);
      }
      for (int rr = 0; rr < m; ++rr) {
        float v = eu[rr];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
        if (lane == 0) sred[0][rr][8 + warp] += v;
      }
    }
    __syncthreads();
  }

  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    const int out_col = tile * 8 + cc;
    const int up_col = inter_local + out_col;
    float gv = ((sred[0][rr][cc] + sred[1][rr][cc]) +
                (sred[2][rr][cc] + sred[3][rr][cc])) +
               ((sred[4][rr][cc] + sred[5][rr][cc]) +
                (sred[6][rr][cc] + sred[7][rr][cc]));
    float uv = ((sred[0][rr][cc + 8] + sred[1][rr][cc + 8]) +
                (sred[2][rr][cc + 8] + sred[3][rr][cc + 8])) +
               ((sred[4][rr][cc + 8] + sred[5][rr][cc + 8]) +
                (sred[6][rr][cc + 8] + sred[7][rr][cc + 8]));
    if (bias != nullptr) {
      gv += __half2float(__ldg(bias + out_col));
      uv += __half2float(__ldg(bias + up_col));
    }
    const float act_g = onecat::sm70::p11b_detail::p11b_glu_act<kGeGlu>(gv);
    out_mid[static_cast<size_t>(rr) * inter_local + out_col] = __float2half_rn(act_g * uv);
  }
}

__device__ __forceinline__ void p11b_hmma_bk128_n8_accum(
    uint4* smem_u4,
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ ex3_w,
    const uint2* __restrict__ tile_meta3,
    const uint16_t* __restrict__ b3_vals,
    const uint8_t* __restrict__ exp_lut,
    const __half* __restrict__ a,
    int tile,
    int m,
    int k) {
  // 256 threads (8 warps = 8 rows), BK = 512 (1 exact p11b tile/step), 100% 128B coalesced uint4 + ex3 loads
  // with upfront pair (t0 + t1) HBM2 prefetch. smem_u4[1024] = 16 KiB -> 4 CTAs/SM, 0 spill.
  using namespace onecat::sm70::p11b_detail;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row = tile * 8 + warp;

  const P11BLut4 lut_raw = load_lut4(exp_lut);
  const bool use_s6 = p11b_lut_all_scaled6_fp16(lut_raw);
  const P11BLut4 lut_s6 = use_s6 ? p11b_lut_to_scaled6_fp16(lut_raw) : lut_raw;
  const bool lo8_fp16 = use_s6 ? false : p11b_lut_lo8_normal_fp16(lut_raw);
  const P11BLut4 lut_fp16 = lo8_fp16 ? p11b_lut_to_fp16_exp(lut_raw) : lut_raw;
  const int n16 = k >> 4;
  const int n8 = k >> 3;
  const int n_tiles = (n16 + 31) >> 5;
  const int n_pairs = (n_tiles + 1) >> 1;
  const bool aligned1024 = ((k & 1023) == 0);
  const uint32_t lane_mask_lt = (1u << lane) - 1u;

  const uint4* sm16 = reinterpret_cast<const uint4*>(sm + static_cast<size_t>(row) * k);
  const uint32_t* e3_ptr = ex3_w + static_cast<size_t>(row) * n_pairs * 96 + lane;
  const uint2* meta_row = tile_meta3 + static_cast<size_t>(row) * n_tiles;
  const uint4* a8_row = (warp < m) ? reinterpret_cast<const uint4*>(a + static_cast<size_t>(warp) * k) : nullptr;

  const int wr_swz = ((warp & 3) << 1) | (warp >> 2);
  const int wr_u4_0 = (warp << 6) | ((lane << 1) ^ wr_swz);
  const int wr_u4_1 = (warp << 6) | (((lane << 1) | 1) ^ wr_swz);

  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int r_swz = ((r & 3) << 1) | (r >> 2);
  const int rd_base0 = (r << 6) | ((warp * 8 + q_split) ^ r_swz);
  const int rd_base1 = (r << 6) | ((warp * 8 + 4 + q_split) ^ r_swz);

  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;

  auto decode_store_tile = [&](int q, uint4 v4, uint32_t b3,
                               uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, bool active_q) {
    uint4 out0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 out1 = make_uint4(0u, 0u, 0u, 0u);
    if (active_q) {
      if (__builtin_expect(use_s6, 1)) {
        __half2 h0, h1, h2, h3;
        decode4_scaled6_fp16(v4.x, g0, b3 & 0xFu, lut_s6, h0, h1);
        decode4_scaled6_fp16(v4.y, g1, (b3 >> 4) & 0xFu, lut_s6, h2, h3);
        out0 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                          *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
        decode4_scaled6_fp16(v4.z, g2, (b3 >> 8) & 0xFu, lut_s6, h0, h1);
        decode4_scaled6_fp16(v4.w, g3, b3 >> 12, lut_s6, h2, h3);
        out1 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                          *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
      } else if (__builtin_expect(lo8_fp16, 1)) {
        p11b_decode16_direct_fp16(v4, g0, g1, g2, g3, b3, lut_fp16, lut_raw, out0, out1);
      } else {
        __half2 h0, h1, h2, h3;
        decode4_h2_p11b(v4.x, g0, b3 & 0xFu, lut_raw, h0, h1);
        decode4_h2_p11b(v4.y, g1, (b3 >> 4) & 0xFu, lut_raw, h2, h3);
        out0 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                          *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
        decode4_h2_p11b(v4.z, g2, (b3 >> 8) & 0xFu, lut_raw, h0, h1);
        decode4_h2_p11b(v4.w, g3, b3 >> 12, lut_raw, h2, h3);
        out1 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                          *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
      }
    }
    const int a_q0 = q << 1;
    uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
    if (a8_row != nullptr) {
      if (aligned1024 || a_q0 < n8) a0 = __ldg(a8_row + a_q0);
      if (aligned1024 || (a_q0 + 1) < n8) a1 = __ldg(a8_row + a_q0 + 1);
    }
    smem_u4[wr_u4_0] = out0;
    smem_u4[wr_u4_1] = out1;
    smem_u4[512 + wr_u4_0] = a0;
    smem_u4[512 + wr_u4_1] = a1;
    __syncthreads();
  };

  // Software-pipelined BK=512 loop: issue next tile's HBM2 loads right before HMMA884
  // so memory latency overlaps TensorCore compute with zero read bubbles and lower register pressure.
  uint32_t u0 = 0u, u1 = 0u, u2 = 0u;
  uint4 v_cur = make_uint4(0u, 0u, 0u, 0u);
  uint32_t b3_cur = 0u;
  if (n_pairs > 0) {
    u0 = __ldcs(e3_ptr);
    u1 = __ldcs(e3_ptr + 32);
    u2 = __ldcs(e3_ptr + 64);
    e3_ptr += 96;
    if (aligned1024 || lane < n16) {
      v_cur = __ldcs(sm16 + lane);
      const uint2 m0 = __ldg(meta_row);
      if (m0.x != 0u && ((m0.x >> lane) & 1u)) {
        b3_cur = static_cast<uint32_t>(__ldg(b3_vals + m0.y + __popc(m0.x & lane_mask_lt)));
      }
    }
  }

  for (int p = 0; p < n_pairs; ++p) {
    const int t0 = p << 1;
    const int t1 = t0 + 1;
    const int q0 = t0 * 32 + lane;
    const int q1 = t1 * 32 + lane;
    const bool act0 = aligned1024 || q0 < n16;
    const bool act1 = aligned1024 || (t1 < n_tiles && q1 < n16);

    decode_store_tile(q0, v_cur, b3_cur,
                      u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
                      (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, act0);

    // Issue t1 global loads BEFORE t0 HMMA884 so HBM2 latency overlaps TensorCore execution!
    uint4 v_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint32_t b3_nxt = 0u;
    if (act1) {
      v_nxt = __ldcs(sm16 + q1);
      const uint2 m1 = __ldg(meta_row + t1);
      if (m1.x != 0u && ((m1.x >> lane) & 1u)) {
        b3_nxt = static_cast<uint32_t>(__ldg(b3_vals + m1.y + __popc(m1.x & lane_mask_lt)));
      }
    }
    onecat::sm70::fp16_detail::hmma_k8_smem_step(smem_u4, 0, 512, rd_base0, rd_base0, c0, c1, c2, c3, c4, c5, c6, c7);
    onecat::sm70::fp16_detail::hmma_k8_smem_step(smem_u4, 0, 512, rd_base1, rd_base1, c0, c1, c2, c3, c4, c5, c6, c7);
    __syncthreads();

    if (aligned1024 || t1 < n_tiles) {
      decode_store_tile(q1, v_nxt, b3_nxt,
                        (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
                        (u2 >> 8) & 0xFFFu, u2 >> 20, act1);

      // Issue (p+1) t0 global loads BEFORE t1 HMMA884!
      v_cur = make_uint4(0u, 0u, 0u, 0u);
      b3_cur = 0u;
      if (p + 1 < n_pairs) {
        u0 = __ldcs(e3_ptr);
        u1 = __ldcs(e3_ptr + 32);
        u2 = __ldcs(e3_ptr + 64);
        e3_ptr += 96;
        const int nt0 = (p + 1) << 1;
        const int nq0 = nt0 * 32 + lane;
        if (aligned1024 || nq0 < n16) {
          v_cur = __ldcs(sm16 + nq0);
          const uint2 nm0 = __ldg(meta_row + nt0);
          if (nm0.x != 0u && ((nm0.x >> lane) & 1u)) {
            b3_cur = static_cast<uint32_t>(__ldg(b3_vals + nm0.y + __popc(nm0.x & lane_mask_lt)));
          }
        }
      }
      onecat::sm70::fp16_detail::hmma_k8_smem_step(smem_u4, 0, 512, rd_base0, rd_base0, c0, c1, c2, c3, c4, c5, c6, c7);
      onecat::sm70::fp16_detail::hmma_k8_smem_step(smem_u4, 0, 512, rd_base1, rd_base1, c0, c1, c2, c3, c4, c5, c6, c7);
      __syncthreads();
    }
  }

  auto red4 = [](float v) -> float {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v;
  };
  const float s6_inv = use_s6 ? 0.015625f : 1.0f;
  c0 = red4(c0) * s6_inv; c1 = red4(c1) * s6_inv; c2 = red4(c2) * s6_inv; c3 = red4(c3) * s6_inv;
  c4 = red4(c4) * s6_inv; c5 = red4(c5) * s6_inv; c6 = red4(c6) * s6_inv; c7 = red4(c7) * s6_inv;

  auto sred = reinterpret_cast<float (*)[8][8]>(smem_u4);
  if (q_split == 0) {
    const int r_e = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int r_o = r_e | 2;
    const int col0 = lane & 2;
    sred[warp][r_e][col0 + 0] = c0; sred[warp][r_e][col0 + 1] = c1;
    sred[warp][r_o][col0 + 0] = c2; sred[warp][r_o][col0 + 1] = c3;
    sred[warp][r_e][col0 + 4] = c4; sred[warp][r_e][col0 + 5] = c5;
    sred[warp][r_o][col0 + 4] = c6; sred[warp][r_o][col0 + 5] = c7;
  }
  __syncthreads();
}

template <bool kHasEscapes, int kPushWorld = 0>
__global__ void __launch_bounds__(256, 4)
k_p11b_hmma_bk128_n8_m8(
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ ex3_w,
    const uint2* __restrict__ tile_meta3,
    const uint16_t* __restrict__ b3_vals,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a,
    __half* __restrict__ c,
    uint4* s0_0, uint4* s0_1, uint4* s0_2,
    uint4* s1_0, uint4* s1_1, uint4* s1_2,
    const uint32_t* push_gen,
    int m, int n, int k) {
  __shared__ __align__(16) uint4 smem_u4[1024];
  const int tid = static_cast<int>(threadIdx.x);
  const int tile = static_cast<int>(blockIdx.x);
  p11b_hmma_bk128_n8_accum(smem_u4, sm, ex3_w, tile_meta3, b3_vals, exp_lut, a, tile, m, k);
  auto sred = reinterpret_cast<float (*)[8][8]>(smem_u4);

  if constexpr (kHasEscapes) {
    // 32-lane warp-parallel CSR escape accumulation (1 warp per output row in this 8-row tile).
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int out_col = tile * 8 + warp;
    const int p0 = __ldg(rowptr + out_col);
    const int p1 = __ldg(rowptr + out_col + 1);
    if (p0 < p1) {
      float eacc[8];
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) eacc[rr] = 0.0f;
      for (int p = p0 + lane; p < p1; p += 32) {
        const int ec = __ldg(ecol + p);
        const float ev = __ldg(eval + p);
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
          if (rr < m) {
            eacc[rr] = fmaf(ev, __half2float(__ldg(a + static_cast<size_t>(rr) * k + ec)), eacc[rr]);
          }
        }
      }
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) {
        if (rr < m) {
          float v = eacc[rr];
          for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
          if (lane == 0) sred[0][rr][warp] += v;
        }
      }
    }
    __syncthreads();
  }

  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    const int out_col = tile * 8 + cc;
    float sum = ((sred[0][rr][cc] + sred[1][rr][cc]) +
                 (sred[2][rr][cc] + sred[3][rr][cc])) +
                ((sred[4][rr][cc] + sred[5][rr][cc]) +
                 (sred[6][rr][cc] + sred[7][rr][cc]));
    if (bias != nullptr) sum += __half2float(__ldg(bias + out_col));
    c[static_cast<size_t>(rr) * n + out_col] = __float2half_rn(sum);
  }
  if constexpr (kPushWorld == 4) {
    __syncthreads();
    if (tid < m) {
      const uint32_t slot = (onecat::sm70::nvfp4_detail::dp_ld_cv_u32(push_gen) + 1u) & 1u;
      uint4* const tx0 = (slot == 0u) ? s0_0 : s1_0;
      uint4* const tx1 = (slot == 0u) ? s0_1 : s1_1;
      uint4* const tx2 = (slot == 0u) ? s0_2 : s1_2;
      const size_t idx_u4 = (static_cast<size_t>(tid) * n + static_cast<size_t>(tile) * 8) >> 3;
      const uint4 v = reinterpret_cast<const uint4*>(c)[idx_u4];
      const uint4 esc = onecat::sm70::dense_detail::dp_escape_u4(v);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx0 + idx_u4, esc);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx1 + idx_u4, esc);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx2 + idx_u4, esc);
    }
  }
}

template <bool kHasEscapes>
__global__ void __launch_bounds__(256, 4)
k_p11b_hmma_bk128_n8_m8_split5(
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ ex3_w,
    const uint2* __restrict__ tile_meta3,
    const uint16_t* __restrict__ b3_vals,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ a,
    __half* __restrict__ out0,
    __half* __restrict__ out1,
    __half* __restrict__ out2,
    __half* __restrict__ out3,
    __half* __restrict__ out4,
    int d0, int d1, int d2, int d3, int d4,
    int m, int k) {
  __shared__ __align__(16) uint4 smem_u4[1024];
  const int tid = static_cast<int>(threadIdx.x);
  const int tile = static_cast<int>(blockIdx.x);
  p11b_hmma_bk128_n8_accum(smem_u4, sm, ex3_w, tile_meta3, b3_vals, exp_lut, a, tile, m, k);
  auto sred = reinterpret_cast<float (*)[8][8]>(smem_u4);

  const int tile_col = tile * 8;
  __half* dst = nullptr;
  int dst_ld = 0;
  int dst_col0 = 0;
  if (tile_col < d0) {
    dst = out0; dst_ld = d0; dst_col0 = tile_col;
  } else if (tile_col < d0 + d1) {
    dst = out1; dst_ld = d1; dst_col0 = tile_col - d0;
  } else if (tile_col < d0 + d1 + d2) {
    dst = out2; dst_ld = d2; dst_col0 = tile_col - d0 - d1;
  } else if (tile_col < d0 + d1 + d2 + d3) {
    dst = out3; dst_ld = d3; dst_col0 = tile_col - d0 - d1 - d2;
  } else {
    dst = out4; dst_ld = d4; dst_col0 = tile_col - d0 - d1 - d2 - d3;
  }

  if constexpr (kHasEscapes) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int out_col = tile_col + warp;
    const int p0 = __ldg(rowptr + out_col);
    const int p1 = __ldg(rowptr + out_col + 1);
    if (p0 < p1) {
      float eacc[8];
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) eacc[rr] = 0.0f;
      for (int p = p0 + lane; p < p1; p += 32) {
        const int ec = __ldg(ecol + p);
        const float ev = __ldg(eval + p);
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
          if (rr < m) {
            eacc[rr] = fmaf(ev, __half2float(__ldg(a + static_cast<size_t>(rr) * k + ec)), eacc[rr]);
          }
        }
      }
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) {
        if (rr < m) {
          float v = eacc[rr];
          for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
          if (lane == 0) sred[0][rr][warp] += v;
        }
      }
    }
    __syncthreads();
  }

  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    const int out_col = tile_col + cc;
    float sum = ((sred[0][rr][cc] + sred[1][rr][cc]) +
                 (sred[2][rr][cc] + sred[3][rr][cc])) +
                ((sred[4][rr][cc] + sred[5][rr][cc]) +
                 (sred[6][rr][cc] + sred[7][rr][cc]));
    if (bias != nullptr) sum += __half2float(__ldg(bias + out_col));
    if ((dst_col0 + cc) < dst_ld) {
      dst[static_cast<size_t>(rr) * dst_ld + dst_col0 + cc] = __float2half_rn(sum);
    }
  }
}

// Live selector (0=gemv, 1=hmma_n32, 2=hmma_n8, 3=paired GEMV) for general p11b GEMM.
template <typename GemvFn, typename PairFn, typename N32Fn, typename N8Fn>
int p11b_select_kernel_live(
    int m, int n, int k, int has_esc, bool allow_n32, bool allow_n8,
    cudaStream_t cu_stream,
    GemvFn&& run_gemv, PairFn&& run_pair, N32Fn&& run_n32, N8Fn&& run_n8) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 0;
  using Key = std::tuple<int, int, int, int, bool>;
  thread_local std::map<Key, int> cache;
  const Key key{dev, m, n, k, has_esc != 0};
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  // Capture and timing errors use the original GEMV without a shape heuristic.
  constexpr int fallback_choice = 0;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cu_stream, &cap_st) != cudaSuccess ||
      cap_st != cudaStreamCaptureStatusNone) {
    return fallback_choice;
  }
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) {
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    return fallback_choice;
  }
  constexpr int kIters = 3;
  bool ok = true;
  auto bench = [&](auto&& fn) -> float {
    if (!ok) return 1e9f;
    fn();
    if (cudaEventRecord(e0, cu_stream) != cudaSuccess) { ok = false; return 1e9f; }
    for (int i = 0; i < kIters; ++i) fn();
    if (cudaEventRecord(e1, cu_stream) != cudaSuccess ||
        cudaEventSynchronize(e1) != cudaSuccess) {
      ok = false;
      return 1e9f;
    }
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, e0, e1) != cudaSuccess ||
        cudaGetLastError() != cudaSuccess || !(ms > 0.0f)) {
      ok = false;
      return 1e9f;
    }
    return ms;
  };
  const float ms_gemv = bench(run_gemv);
  const float ms_pair = bench(run_pair);
  const float ms_n32 = allow_n32 ? bench(run_n32) : 1e9f;
  const float ms_n8  = allow_n8  ? bench(run_n8)  : 1e9f;
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  if (!ok) return fallback_choice;

  int winner = 0;
  float best = ms_gemv;
  if (ms_pair < best) { best = ms_pair; winner = 3; }
  if (ms_n32 < best) { best = ms_n32; winner = 1; }
  if (ms_n8 < best)  { best = ms_n8;  winner = 2; }
  cache.emplace(key, winner);
  if (dev == 0) {
    const char* wname = (winner == 3) ? "gemv_pair" : (winner == 1) ? "hmma_n32" : ((winner == 2) ? "hmma_n8" : "gemv");
    std::fprintf(
        stderr,
        "[p11b-autotune] op=gemm m=%d n=%d k=%d us_gemv=%.1f us_pair=%.1f us_n32=%.1f us_n8=%.1f winner=%s\n",
        m, n, k,
        (ms_gemv * 1000.0f) / kIters,
        (ms_pair * 1000.0f) / kIters,
        allow_n32 ? (ms_n32 * 1000.0f) / kIters : -1.0f,
        allow_n8  ? (ms_n8  * 1000.0f) / kIters : -1.0f,
        wname);
  }
  return winner;
}

template <typename GemvFn, typename HmmaFn>
bool p11b_select_hmma_live(
    const char* op_tag,
    uint64_t op_id,
    int m,
    int n,
    int k,
    int has_esc,
    cudaStream_t cu_stream,
    GemvFn&& run_gemv_probe,
    HmmaFn&& run_hmma_probe) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
  thread_local std::unordered_map<uint64_t, bool> cache;
  const uint64_t key = ((static_cast<uint64_t>(dev) & 0xFu) << 60)
                     | ((static_cast<uint64_t>(has_esc != 0 ? 1 : 0)) << 59)
                     | ((op_id & 0xFFull) << 48)
                     | ((static_cast<uint64_t>(m) & 0xFFull) << 40)
                     | ((static_cast<uint64_t>(n) & 0xFFFFFull) << 20)
                     | (static_cast<uint64_t>(k) & 0xFFFFFull);
  auto it = cache.find(key);
  if (it != cache.end()) {
    return it->second;
  }
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cu_stream, &cap_st) != cudaSuccess ||
      cap_st != cudaStreamCaptureStatusNone) {
    return (m >= 6);
  }
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) {
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    return (m >= 6);
  }
  constexpr int kIters = 3;
  bool ok = true;
  auto bench = [&](auto&& fn) -> float {
    if (!ok) return 1e9f;
    fn();
    if (cudaEventRecord(e0, cu_stream) != cudaSuccess) { ok = false; return 1e9f; }
    for (int i = 0; i < kIters; ++i) fn();
    if (cudaEventRecord(e1, cu_stream) != cudaSuccess ||
        cudaEventSynchronize(e1) != cudaSuccess) {
      ok = false;
      return 1e9f;
    }
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, e0, e1) != cudaSuccess ||
        cudaGetLastError() != cudaSuccess || !(ms > 0.0f)) {
      ok = false;
      return 1e9f;
    }
    return ms;
  };
  const float ms_gemv = bench(run_gemv_probe);
  const float ms_hmma = bench(run_hmma_probe);

  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  if (!ok) return (m >= 6);

  const bool use_hmma = (ms_hmma < ms_gemv);
  cache.emplace(key, use_hmma);
  if (dev == 0) {
    std::fprintf(
        stderr,
        "[p11b-autotune] op=%s m=%d n=%d k=%d us_gemv=%.1f us_hmma=%.1f winner=%s\n",
        op_tag, m, n, k,
        (ms_gemv * 1000.0f) / static_cast<float>(kIters),
        (ms_hmma * 1000.0f) / static_cast<float>(kIters),
        use_hmma ? "hmma" : "gemv");
  }
  return use_hmma;
}

static inline bool p11b_desc_valid(const OnecatGemmP12Desc* d) {
  if (d == nullptr || d->input == nullptr || d->sm == nullptr ||
      d->p11b_ex3 == nullptr || d->p11b_meta == nullptr || d->exp_lut == nullptr) {
    return false;
  }
  if (d->num_escapes > 0 && (d->rowptr == nullptr || d->ecol == nullptr || d->eval == nullptr)) {
    return false;
  }
  return true;
}

static inline bool p11b_dp_slots_valid(const OnecatGemmP12Desc* d) {
  if (d->dp_push_gen == nullptr) return true;
  if (d->dp_world_size == 2) {
    return d->dp_slot0[0] != nullptr && d->dp_slot1[0] != nullptr;
  }
  if (d->dp_world_size == 4) {
    return d->dp_slot0[0] != nullptr && d->dp_slot0[1] != nullptr && d->dp_slot0[2] != nullptr &&
           d->dp_slot1[0] != nullptr && d->dp_slot1[1] != nullptr && d->dp_slot1[2] != nullptr;
  }
  return true;
}

// Fused M=1 pipelined p11b GEMV + NVLink world=4 direct_push epilogue:
// 256 threads = 8 warps = 8 rows = 1 exact uint4 -> zero post-GEMV HBM2 round-trip & launch gap!
template <bool kAligned1024>
__global__ void __launch_bounds__(256, 4)
k_gemv_p11b_m1_dp4(
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ ex3_w,
    const uint2* __restrict__ tile_meta3,
    const uint16_t* __restrict__ b3_vals,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    uint4* s0_0, uint4* s0_1, uint4* s0_2,
    uint4* s1_0, uint4* s1_1, uint4* s1_2,
    const uint32_t* push_gen,
    int rows, int cols, int has_escapes) {
  using namespace onecat::sm70::p11b_detail;
  __shared__ __align__(16) __half s_out[8];
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 3) + warp_in_blk;

  const P11BLut4 lut = load_lut4(exp_lut);
  const int n16 = cols >> 4;
  const int n_tiles = (n16 + 31) >> 5;
  const int n_pairs = (n_tiles + 1) >> 1;

  const uint4* a16 = reinterpret_cast<const uint4*>(sm + static_cast<size_t>(r) * cols);
  const uint32_t* e3_ptr = ex3_w + static_cast<size_t>(r) * n_pairs * 96 + lane;
  const uint2* meta_row = tile_meta3 + static_cast<size_t>(r) * n_tiles;
  const uint4* x8_base = reinterpret_cast<const uint4*>(x);
  const uint32_t lane_mask_lt = (1u << lane) - 1u;

  float acc = 0.0f;
  auto step16 = [&](int q, uint4 v4, uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, uint2 meta, uint32_t b3) {
    float w0, w1, w2, w3, w4, w5, w6, w7;
    if (__builtin_expect(meta.x == 0u, 1)) {
      decode4_f32_p11b_nob3(v4.x, g0, lut, w0, w1, w2, w3);
      decode4_f32_p11b_nob3(v4.y, g1, lut, w4, w5, w6, w7);
      acc = dot8_f32_u4(w0, w1, w2, w3, w4, w5, w6, w7, __ldg(x8_base + (q << 1)), acc);
      decode4_f32_p11b_nob3(v4.z, g2, lut, w0, w1, w2, w3);
      decode4_f32_p11b_nob3(v4.w, g3, lut, w4, w5, w6, w7);
      acc = dot8_f32_u4(w0, w1, w2, w3, w4, w5, w6, w7, __ldg(x8_base + (q << 1) + 1), acc);
    } else {
      decode4_f32_p11b(v4.x, g0, b3 & 0xFu, lut, w0, w1, w2, w3);
      decode4_f32_p11b(v4.y, g1, (b3 >> 4) & 0xFu, lut, w4, w5, w6, w7);
      acc = dot8_f32_u4(w0, w1, w2, w3, w4, w5, w6, w7, __ldg(x8_base + (q << 1)), acc);
      decode4_f32_p11b(v4.z, g2, (b3 >> 8) & 0xFu, lut, w0, w1, w2, w3);
      decode4_f32_p11b(v4.w, g3, b3 >> 12, lut, w4, w5, w6, w7);
      acc = dot8_f32_u4(w0, w1, w2, w3, w4, w5, w6, w7, __ldg(x8_base + (q << 1) + 1), acc);
    }
  };

  for (int p = 0; p < n_pairs; ++p) {
    const int t0 = p << 1;
    const int t1 = t0 + 1;
    const uint32_t u0 = __ldcs(e3_ptr);
    const uint32_t u1 = __ldcs(e3_ptr + 32);
    const uint32_t u2 = __ldcs(e3_ptr + 64);
    e3_ptr += 96;

    const int q0 = t0 * 32 + lane;
    const int q1 = q0 + 32;
    const bool valid0 = kAligned1024 || q0 < n16;
    const bool valid1 = kAligned1024 || q1 < n16;
    const uint2 m0 = __ldg(meta_row + t0);
    const uint2 m1 = (kAligned1024 || t1 < n_tiles) ? __ldg(meta_row + t1) : uint2{};
    const uint4 v0 = valid0 ? __ldcs(a16 + q0) : uint4{};
    const uint4 v1 = valid1 ? __ldcs(a16 + q1) : uint4{};
    const uint32_t b0 = (valid0 && ((m0.x >> lane) & 1u))
        ? static_cast<uint32_t>(__ldg(b3_vals + m0.y + __popc(m0.x & lane_mask_lt))) : 0u;
    const uint32_t b1 = (valid1 && ((m1.x >> lane) & 1u))
        ? static_cast<uint32_t>(__ldg(b3_vals + m1.y + __popc(m1.x & lane_mask_lt))) : 0u;
    if (valid0)
      step16(q0, v0, u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
             (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, m0, b0);
    if (valid1)
      step16(q1, v1, (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
             (u2 >> 8) & 0xFFFu, u2 >> 20, m1, b1);
  }

  if (has_escapes && rowptr != nullptr) {
    const int s0 = __ldg(rowptr + r);
    const int s1 = __ldg(rowptr + r + 1);
    for (int i = s0 + lane; i < s1; i += 32) {
      acc = fmaf(__ldg(eval + i), __half2float(__ldg(x + __ldg(ecol + i))), acc);
    }
  }

  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  if (lane == 0) {
    if (bias != nullptr) acc += __half2float(__ldg(bias + r));
    const __half h = __float2half_rn(acc);
    y[r] = h;
    s_out[warp_in_blk] = h;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t slot = (onecat::sm70::nvfp4_detail::dp_ld_cv_u32(push_gen) + 1u) & 1u;
    uint4* const tx0 = (slot == 0u) ? s0_0 : s1_0;
    uint4* const tx1 = (slot == 0u) ? s0_1 : s1_1;
    uint4* const tx2 = (slot == 0u) ? s0_2 : s1_2;
    const uint4 v = *reinterpret_cast<const uint4*>(s_out);
    const uint4 esc = onecat::sm70::dense_detail::dp_escape_u4(v);
    const size_t idx_u4 = static_cast<size_t>(blockIdx.x);
    onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx0 + idx_u4, esc);
    onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx1 + idx_u4, esc);
    onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx2 + idx_u4, esc);
  }
}

bool launch_gemv_batch(
    const OnecatGemmP12Desc* d,
    const __half* x,
    __half* y,
    int m_batch,
    bool allow_fused_dp,
    cudaStream_t cu_stream) {
  if (d->p11b_ex3 != nullptr) {
    const int has_esc = (d->num_escapes > 0 && d->rowptr != nullptr) ? 1 : 0;
    const bool fuse_dp4_m1 = (m_batch == 1) && allow_fused_dp &&
        d->dp_push_gen != nullptr && d->dp_world_size == 4 &&
        (d->n & 7) == 0 && p11b_dp_slots_valid(d);
    if (fuse_dp4_m1) {
      if ((d->k & 1023) == 0) {
        k_gemv_p11b_m1_dp4<true><<<d->n / 8, 256, 0, cu_stream>>>(
            static_cast<const uint8_t*>(d->sm),
            static_cast<const uint32_t*>(d->p11b_ex3),
            static_cast<const uint2*>(d->p11b_meta),
            static_cast<const uint16_t*>(d->p11b_b3),
            static_cast<const uint8_t*>(d->exp_lut),
            static_cast<const int32_t*>(d->rowptr),
            static_cast<const int32_t*>(d->ecol),
            static_cast<const float*>(d->eval),
            static_cast<const __half*>(d->bias),
            x, y,
            static_cast<uint4*>(d->dp_slot0[0]), static_cast<uint4*>(d->dp_slot0[1]), static_cast<uint4*>(d->dp_slot0[2]),
            static_cast<uint4*>(d->dp_slot1[0]), static_cast<uint4*>(d->dp_slot1[1]), static_cast<uint4*>(d->dp_slot1[2]),
            static_cast<const uint32_t*>(d->dp_push_gen),
            d->n, d->k, has_esc);
      } else {
        k_gemv_p11b_m1_dp4<false><<<d->n / 8, 256, 0, cu_stream>>>(
            static_cast<const uint8_t*>(d->sm),
            static_cast<const uint32_t*>(d->p11b_ex3),
            static_cast<const uint2*>(d->p11b_meta),
            static_cast<const uint16_t*>(d->p11b_b3),
            static_cast<const uint8_t*>(d->exp_lut),
            static_cast<const int32_t*>(d->rowptr),
            static_cast<const int32_t*>(d->ecol),
            static_cast<const float*>(d->eval),
            static_cast<const __half*>(d->bias),
            x, y,
            static_cast<uint4*>(d->dp_slot0[0]), static_cast<uint4*>(d->dp_slot0[1]), static_cast<uint4*>(d->dp_slot0[2]),
            static_cast<uint4*>(d->dp_slot1[0]), static_cast<uint4*>(d->dp_slot1[1]), static_cast<uint4*>(d->dp_slot1[2]),
            static_cast<const uint32_t*>(d->dp_push_gen),
            d->n, d->k, has_esc);
      }
      return true;
    }
    auto dispatch = [&](auto paired) {
      onecat::sm70::p11b_detail::launch_p11b_gemv<decltype(paired)::value>(
          static_cast<const uint8_t*>(d->sm),
          static_cast<const uint32_t*>(d->p11b_ex3),
          static_cast<const uint2*>(d->p11b_meta),
          static_cast<const uint16_t*>(d->p11b_b3),
          static_cast<const uint8_t*>(d->exp_lut),
          static_cast<const int32_t*>(d->rowptr),
          static_cast<const int32_t*>(d->ecol),
          static_cast<const float*>(d->eval),
          static_cast<const __half*>(d->bias),
          x, y, m_batch, d->n, d->k, has_esc, cu_stream);
    };
    const bool allow_n32 = (m_batch >= 2 && m_batch <= 8 && (d->n & 31) == 0 && (d->k & 63) == 0);
    const bool allow_n8  = (m_batch >= 2 && m_batch <= 8 && (d->n & 7) == 0 && (d->k & 15) == 0);
    if (m_batch == 1) { dispatch(std::true_type{}); return false; }
    auto run_gemv = [&]() { dispatch(std::false_type{}); };
    auto run_pair = [&]() { dispatch(std::true_type{}); };
    {
      auto run_n32_nodp = [&]() {
        k_p11b_hmma_bk128_n32_m8<0><<<d->n / 32, 256, 0, cu_stream>>>(
            static_cast<const uint8_t*>(d->sm),
            static_cast<const uint32_t*>(d->p11b_ex3),
            static_cast<const uint2*>(d->p11b_meta),
            static_cast<const uint16_t*>(d->p11b_b3),
            static_cast<const uint8_t*>(d->exp_lut),
            static_cast<const int32_t*>(d->rowptr),
            static_cast<const int32_t*>(d->ecol),
            static_cast<const float*>(d->eval),
            static_cast<const __half*>(d->bias),
            x, y,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            m_batch, d->n, d->k, has_esc);
      };
      auto run_n8_impl = [&](auto esc_tag, auto pw_tag) {
        constexpr bool kEsc = decltype(esc_tag)::value;
        constexpr int kPw = decltype(pw_tag)::value;
        k_p11b_hmma_bk128_n8_m8<kEsc, kPw><<<d->n / 8, 256, 0, cu_stream>>>(
            static_cast<const uint8_t*>(d->sm),
            static_cast<const uint32_t*>(d->p11b_ex3),
            static_cast<const uint2*>(d->p11b_meta),
            static_cast<const uint16_t*>(d->p11b_b3),
            static_cast<const uint8_t*>(d->exp_lut),
            kEsc ? static_cast<const int32_t*>(d->rowptr) : nullptr,
            kEsc ? static_cast<const int32_t*>(d->ecol) : nullptr,
            kEsc ? static_cast<const float*>(d->eval) : nullptr,
            static_cast<const __half*>(d->bias),
            x, y,
            kPw ? static_cast<uint4*>(d->dp_slot0[0]) : nullptr,
            kPw ? static_cast<uint4*>(d->dp_slot0[1]) : nullptr,
            kPw ? static_cast<uint4*>(d->dp_slot0[2]) : nullptr,
            kPw ? static_cast<uint4*>(d->dp_slot1[0]) : nullptr,
            kPw ? static_cast<uint4*>(d->dp_slot1[1]) : nullptr,
            kPw ? static_cast<uint4*>(d->dp_slot1[2]) : nullptr,
            kPw ? static_cast<const uint32_t*>(d->dp_push_gen) : nullptr,
            m_batch, d->n, d->k);
      };
      auto run_n8_nodp = [&]() {
        if (has_esc) run_n8_impl(std::true_type{}, std::integral_constant<int, 0>{});
        else run_n8_impl(std::false_type{}, std::integral_constant<int, 0>{});
      };
      const int winner = p11b_select_kernel_live(
          m_batch, d->n, d->k, has_esc, allow_n32, allow_n8, cu_stream,
          run_gemv, run_pair, run_n32_nodp, run_n8_nodp);
      if (winner == 3) { run_pair(); return false; }
      const bool fuse_dp4 = allow_fused_dp && d->dp_push_gen != nullptr &&
          d->dp_world_size == 4 && p11b_dp_slots_valid(d);
      if (winner == 1) {
        if (fuse_dp4) {
          k_p11b_hmma_bk128_n32_m8<4><<<d->n / 32, 256, 0, cu_stream>>>(
              static_cast<const uint8_t*>(d->sm),
              static_cast<const uint32_t*>(d->p11b_ex3),
              static_cast<const uint2*>(d->p11b_meta),
              static_cast<const uint16_t*>(d->p11b_b3),
              static_cast<const uint8_t*>(d->exp_lut),
              static_cast<const int32_t*>(d->rowptr),
              static_cast<const int32_t*>(d->ecol),
              static_cast<const float*>(d->eval),
              static_cast<const __half*>(d->bias),
              x, y,
              static_cast<uint4*>(d->dp_slot0[0]), static_cast<uint4*>(d->dp_slot0[1]), static_cast<uint4*>(d->dp_slot0[2]),
              static_cast<uint4*>(d->dp_slot1[0]), static_cast<uint4*>(d->dp_slot1[1]), static_cast<uint4*>(d->dp_slot1[2]),
              static_cast<const uint32_t*>(d->dp_push_gen),
              m_batch, d->n, d->k, has_esc);
          return true;
        }
        run_n32_nodp();
        return false;
      }
      if (winner == 2) {
        if (fuse_dp4) {
          if (has_esc) run_n8_impl(std::true_type{}, std::integral_constant<int, 4>{});
          else run_n8_impl(std::false_type{}, std::integral_constant<int, 4>{});
          return true;
        }
        run_n8_nodp();
        return false;
      }
    }
    run_gemv();
    return false;
  }
  return false;
}

template <int PushWorld>
__global__ __launch_bounds__(256, 4) void p12_direct_push_post_fp16_kernel(
    const uint4* __restrict__ src_u4,
    uint4* s0_0, uint4* s0_1, uint4* s0_2,
    uint4* s1_0, uint4* s1_1, uint4* s1_2,
    const uint32_t* push_gen,
    size_t total_u4) {
  const uint32_t slot = (onecat::sm70::nvfp4_detail::dp_ld_cv_u32(push_gen) + 1u) & 1u;
  uint4* const tx0 = (slot == 0u) ? s0_0 : s1_0;
  uint4* const tx1 = (PushWorld == 4) ? ((slot == 0u) ? s0_1 : s1_1) : nullptr;
  uint4* const tx2 = (PushWorld == 4) ? ((slot == 0u) ? s0_2 : s1_2) : nullptr;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total_u4; idx += stride) {
    const uint4 esc = onecat::sm70::dense_detail::dp_escape_u4(__ldg(src_u4 + idx));
    onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx0 + idx, esc);
    if constexpr (PushWorld == 4) {
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx1 + idx, esc);
      onecat::sm70::nvfp4_detail::dp_st_vol_v4(tx2 + idx, esc);
    }
  }
}

static inline OnecatStatus maybe_launch_p12_direct_push(
    const OnecatGemmP12Desc* desc, cudaStream_t cu_stream) {
  if (desc->dp_push_gen == nullptr || (desc->dp_world_size != 2 && desc->dp_world_size != 4)) {
    return ONECAT_OK;
  }
  if ((desc->n & 7) != 0 || !p11b_dp_slots_valid(desc)) return ONECAT_ERR_INVALID_ARG;
  const size_t total_u4 = (size_t)desc->m * (size_t)(desc->n >> 3);
  if (total_u4 == 0) return ONECAT_OK;
  const unsigned int blocks = (unsigned int)min((size_t)160, ceil_div(total_u4, (size_t)256));
  const auto* src_u4 = static_cast<const uint4*>(desc->output);
  auto* s0_0 = static_cast<uint4*>(desc->dp_slot0[0]);
  auto* s0_1 = static_cast<uint4*>(desc->dp_slot0[1]);
  auto* s0_2 = static_cast<uint4*>(desc->dp_slot0[2]);
  auto* s1_0 = static_cast<uint4*>(desc->dp_slot1[0]);
  auto* s1_1 = static_cast<uint4*>(desc->dp_slot1[1]);
  auto* s1_2 = static_cast<uint4*>(desc->dp_slot1[2]);
  const auto* pg = static_cast<const uint32_t*>(desc->dp_push_gen);
  if (desc->dp_world_size == 4) {
    p12_direct_push_post_fp16_kernel<4><<<blocks, 256, 0, cu_stream>>>(
        src_u4, s0_0, s0_1, s0_2, s1_0, s1_1, s1_2, pg, total_u4);
  } else {
    p12_direct_push_post_fp16_kernel<2><<<blocks, 256, 0, cu_stream>>>(
        src_u4, s0_0, s0_1, s0_2, s1_0, s1_1, s1_2, pg, total_u4);
  }
  return check_kernel_launch("onecat_gemm_p12:direct_push");
}



}  // namespace

extern "C" OnecatStatus onecat_gemm_p12(OnecatSession sess,
                                        const OnecatGemmP12Desc* desc,
                                        OnecatStream stream) {
  if (sess == nullptr || !p11b_desc_valid(desc) ||
      desc->output == nullptr || desc->m < 0 || desc->n <= 0 || desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  if ((desc->k & 15) != 0) return ONECAT_ERR_UNSUPPORTED;
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_p12");
  }

  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* x_base = static_cast<const __half*>(desc->input);
  auto* y_base = static_cast<__half*>(desc->output);

  // Decode fast path (M <= 12): direct in-register P12 GEMV, zero workspace.
  if (desc->m <= 12) {
    bool did_fused_dp = false;
    const bool single_shot = (desc->m <= 8);
    int rem = desc->m;
    int m_off = 0;
    while (rem > 0) {
      int step = (rem >= 8) ? 8 : rem;
      did_fused_dp = launch_gemv_batch(
          desc,
          x_base + (size_t)m_off * desc->k,
          y_base + (size_t)m_off * desc->n,
          step,
          single_shot,
          cu_stream);
      m_off += step;
      rem -= step;
    }
    OnecatStatus st = check_kernel_launch("onecat_gemm_p12:gemv");
    if (st != ONECAT_OK) return st;
    if (did_fused_dp) return ONECAT_OK;
    return maybe_launch_p12_direct_push(desc, cu_stream);
  }

  // Prefill path (M > 12): unpack rows into workspace FP16 + cuBLASLt FP16 GEMM (FP32 acc).
  const size_t row_bytes = (size_t)desc->k * sizeof(__half);
  if (desc->workspace == nullptr || desc->workspace_bytes < row_bytes) {
    // Fallback to chunked GEMV if no workspace was provided.
    int rem = desc->m;
    int m_off = 0;
    while (rem > 0) {
      int step = (rem >= 8) ? 8 : rem;
      launch_gemv_batch(
          desc,
          x_base + (size_t)m_off * desc->k,
          y_base + (size_t)m_off * desc->n,
          step,
          false,
          cu_stream);
      m_off += step;
      rem -= step;
    }
    OnecatStatus st = check_kernel_launch("onecat_gemm_p12:gemv_fallback");
    if (st != ONECAT_OK) return st;
    return maybe_launch_p12_direct_push(desc, cu_stream);
  }

  int max_rows = (int)min((size_t)desc->n, desc->workspace_bytes / row_bytes);
  if (max_rows >= 8) {
    max_rows &= ~7;  // keep tile N multiple of 8 for SM70 Tensor Cores
  }
  auto* ws_fp16 = static_cast<__half*>(desc->workspace);
  const auto* sm_base = static_cast<const uint8_t*>(desc->sm);
  const auto* lut = static_cast<const uint8_t*>(desc->exp_lut);
  const auto* rowptr = static_cast<const int32_t*>(desc->rowptr);
  const auto* ecol = static_cast<const int32_t*>(desc->ecol);
  const auto* eval = static_cast<const float*>(desc->eval);
  const auto* bias_h = static_cast<const __half*>(desc->bias);
  const bool tiled = (max_rows < desc->n);
  cublasHandle_t cublas = nullptr;
  if (tiled) {
    cublas = onecat::detail::unwrap_cublas(sess);
    OnecatStatus st = onecat::sm70::check_cublas(
        cublasSetStream(cublas, cu_stream), "onecat_gemm_p12 cublasSetStream");
    if (st != ONECAT_OK) return st;
  }

  for (int r0 = 0; r0 < desc->n; r0 += max_rows) {
    const int rn = min(max_rows, desc->n - r0);
    const int32_t* esc_rp = (desc->num_escapes > 0) ? rowptr : nullptr;
    if ((desc->k & 1023) == 0) {
      onecat::sm70::p11b_detail::k_unpack_p11b_h16_range<true><<<ceil_div(rn, 4), 128, 0, cu_stream>>>(
          sm_base,
          static_cast<const uint32_t*>(desc->p11b_ex3),
          static_cast<const uint2*>(desc->p11b_meta),
          static_cast<const uint16_t*>(desc->p11b_b3),
          lut, esc_rp, ecol, eval, ws_fp16, r0, rn, desc->k);
    } else {
      onecat::sm70::p11b_detail::k_unpack_p11b_h16_range<false><<<ceil_div(rn, 4), 128, 0, cu_stream>>>(
          sm_base,
          static_cast<const uint32_t*>(desc->p11b_ex3),
          static_cast<const uint2*>(desc->p11b_meta),
          static_cast<const uint16_t*>(desc->p11b_b3),
          lut, esc_rp, ecol, eval, ws_fp16, r0, rn, desc->k);
    }
    OnecatStatus st = check_kernel_launch("onecat_gemm_p12:unpack");
    if (st != ONECAT_OK) return st;

    // Full-N path: single cuBLASLt HMMA884 GEMM via onecat_gemm_fp16.
    if (!tiled) {
      OnecatGemmFp16Desc gdesc{};
      gdesc.a = desc->input;
      gdesc.b = ws_fp16;
      gdesc.bias = desc->bias;
      gdesc.c = desc->output;
      gdesc.m = desc->m;
      gdesc.n = desc->n;
      gdesc.k = desc->k;
      gdesc.alpha = 1.0f;
      gdesc.beta = 0.0f;
      gdesc.out_fp32 = false;
      gdesc.accumulate_fp32 = true;
      OnecatStatus gst = onecat_gemm_fp16(sess, &gdesc, stream);
      if (gst != ONECAT_OK) return gst;
      return maybe_launch_p12_direct_push(desc, cu_stream);
    }

    // Row-tiled TensorCore GEMM: writes directly to C[:, r0:r0+rn] with ldc = desc->n.
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t cb_st = cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        rn, desc->m, desc->k,
        &alpha,
        ws_fp16, CUDA_R_16F, desc->k,
        desc->input, CUDA_R_16F, desc->k,
        &beta,
        y_base + r0, CUDA_R_16F, desc->n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cb_st == CUBLAS_STATUS_NOT_SUPPORTED) {
      cb_st = cublasGemmEx(
          cublas, CUBLAS_OP_T, CUBLAS_OP_N,
          rn, desc->m, desc->k,
          &alpha,
          ws_fp16, CUDA_R_16F, desc->k,
          desc->input, CUDA_R_16F, desc->k,
          &beta,
          y_base + r0, CUDA_R_16F, desc->n,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
    st = onecat::sm70::check_cublas(cb_st, "onecat_gemm_p12:tiled_gemm");
    if (st != ONECAT_OK) return st;

    if (bias_h != nullptr) {
      const size_t total = (size_t)desc->m * (size_t)rn;
      k_add_bias_tile_h16<<<(unsigned int)ceil_div(total, (size_t)256), 256, 0, cu_stream>>>(
          y_base, bias_h, desc->m, desc->n, r0, rn);
      st = check_kernel_launch("onecat_gemm_p12:tiled_bias");
      if (st != ONECAT_OK) return st;
    }
  }
  return maybe_launch_p12_direct_push(desc, cu_stream);
}


extern "C" OnecatStatus onecat_gemm_p12_split5(
    OnecatSession sess,
    const OnecatGemmP12Desc* desc,
    void* out0, void* out1, void* out2, void* out3, void* out4,
    int32_t d0, int32_t d1, int32_t d2, int32_t d3, int32_t d4,
    OnecatStream stream) {
  if (sess == nullptr || !p11b_desc_valid(desc) ||
      out0 == nullptr || out1 == nullptr ||
      (d2 > 0 && out2 == nullptr) || (d3 > 0 && out3 == nullptr) || (d4 > 0 && out4 == nullptr) ||
      desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t last_pad = (d4 > 0) ? ((d4 + 7) & ~7)
                         : ((d3 > 0) ? ((d3 + 7) & ~7) : 0);
  const int32_t expected_n = (d4 > 0) ? (d0 + d1 + d2 + d3 + last_pad)
                                      : (d0 + d1 + d2 + last_pad);
  const bool k_ok = (desc->m == 1) ? ((desc->k & 15) == 0) : ((desc->k & 127) == 0);
  if (desc->m < 1 || desc->m > 16 || !k_ok ||
      d0 <= 0 || d1 <= 0 || d2 < 0 || d3 < 0 || d4 < 0 ||
      (d2 == 0 && (d3 > 0 || d4 > 0)) || (d3 == 0 && d4 > 0) ||
      (d0 & 7) != 0 || (d1 & 7) != 0 || (d2 & 7) != 0 || (d4 > 0 && (d3 & 7) != 0) ||
      expected_n != desc->n) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_p12_split5");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool has_esc = (desc->num_escapes > 0 && desc->rowptr != nullptr);
  if (desc->p11b_ex3 != nullptr) {
    auto run_gemv = [&]() {
      onecat::sm70::p11b_detail::launch_p11b_gemv_split5(
          static_cast<const uint8_t*>(desc->sm),
          static_cast<const uint32_t*>(desc->p11b_ex3),
          static_cast<const uint2*>(desc->p11b_meta),
          static_cast<const uint16_t*>(desc->p11b_b3),
          static_cast<const uint8_t*>(desc->exp_lut),
          static_cast<const int32_t*>(desc->rowptr),
          static_cast<const int32_t*>(desc->ecol),
          static_cast<const float*>(desc->eval),
          static_cast<const __half*>(desc->bias),
          static_cast<const __half*>(desc->input),
          static_cast<__half*>(out0), static_cast<__half*>(out1),
          static_cast<__half*>(out2), static_cast<__half*>(out3), static_cast<__half*>(out4),
          desc->m, d0, d1, d2, d3, d4, desc->k, has_esc ? 1 : 0, cu_stream);
    };
    if (desc->m >= 2 && desc->m <= 8 && (desc->n & 7) == 0 && (desc->k & 127) == 0 &&
        (d0 & 7) == 0 && (d1 & 7) == 0 && (d2 & 7) == 0 && (d4 == 0 || (d3 & 7) == 0)) {
      auto run_hmma = [&]() {
        if (has_esc) {
          k_p11b_hmma_bk128_n8_m8_split5<true><<<desc->n / 8, 256, 0, cu_stream>>>(
              static_cast<const uint8_t*>(desc->sm),
              static_cast<const uint32_t*>(desc->p11b_ex3),
              static_cast<const uint2*>(desc->p11b_meta),
              static_cast<const uint16_t*>(desc->p11b_b3),
              static_cast<const uint8_t*>(desc->exp_lut),
              static_cast<const int32_t*>(desc->rowptr),
              static_cast<const int32_t*>(desc->ecol),
              static_cast<const float*>(desc->eval),
              static_cast<const __half*>(desc->bias),
              static_cast<const __half*>(desc->input),
              static_cast<__half*>(out0), static_cast<__half*>(out1),
              static_cast<__half*>(out2), static_cast<__half*>(out3), static_cast<__half*>(out4),
              d0, d1, d2, d3, d4, desc->m, desc->k);
        } else {
          k_p11b_hmma_bk128_n8_m8_split5<false><<<desc->n / 8, 256, 0, cu_stream>>>(
              static_cast<const uint8_t*>(desc->sm),
              static_cast<const uint32_t*>(desc->p11b_ex3),
              static_cast<const uint2*>(desc->p11b_meta),
              static_cast<const uint16_t*>(desc->p11b_b3),
              static_cast<const uint8_t*>(desc->exp_lut),
              nullptr, nullptr, nullptr,
              static_cast<const __half*>(desc->bias),
              static_cast<const __half*>(desc->input),
              static_cast<__half*>(out0), static_cast<__half*>(out1),
              static_cast<__half*>(out2), static_cast<__half*>(out3), static_cast<__half*>(out4),
              d0, d1, d2, d3, d4, desc->m, desc->k);
        }
      };
      if (p11b_select_hmma_live(d4 > 0 ? "split5" : "split4", 2ull, desc->m, desc->n, desc->k, has_esc ? 1 : 0, cu_stream, run_gemv, run_hmma)) {
        run_hmma();
        return check_kernel_launch("onecat_gemm_p12_split5:p11b_hmma");
      }
    }
    run_gemv();
    return check_kernel_launch("onecat_gemm_p12_split5:p11b");
  }
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_gemm_p12_split4(
    OnecatSession sess,
    const OnecatGemmP12Desc* desc,
    void* out0, void* out1, void* out2, void* out3,
    int32_t d0, int32_t d1, int32_t d2, int32_t d3,
    OnecatStream stream) {
  return onecat_gemm_p12_split5(sess, desc, out0, out1, out2, out3, nullptr, d0, d1, d2, d3, 0, stream);
}

template <bool kGeGlu>
static OnecatStatus launch_gemm_p12_glu(
    OnecatSession sess,
    const OnecatGemmP12Desc* desc,
    void* out_mid,
    int32_t inter_local,
    OnecatStream stream,
    const char* tag) {
  if (sess == nullptr || !p11b_desc_valid(desc) ||
      out_mid == nullptr || desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m < 1 || desc->m > 8 || (desc->k & 15) != 0 ||
      inter_local <= 0 || (inter_local & 7) != 0 || desc->n != 2 * inter_local) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, tag);
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool has_esc = (desc->num_escapes > 0 && desc->rowptr != nullptr);
  if (desc->p11b_ex3 != nullptr) {
    auto run_gemv = [&]() {
      onecat::sm70::p11b_detail::launch_p11b_glu<kGeGlu>(
          static_cast<const uint8_t*>(desc->sm),
          static_cast<const uint32_t*>(desc->p11b_ex3),
          static_cast<const uint2*>(desc->p11b_meta),
          static_cast<const uint16_t*>(desc->p11b_b3),
          static_cast<const uint8_t*>(desc->exp_lut),
          static_cast<const int32_t*>(desc->rowptr),
          static_cast<const int32_t*>(desc->ecol),
          static_cast<const float*>(desc->eval),
          static_cast<const __half*>(desc->bias),
          static_cast<const __half*>(desc->input),
          static_cast<__half*>(out_mid),
          desc->m, inter_local, desc->k, has_esc ? 1 : 0, cu_stream);
    };
    if (desc->m >= 2 && desc->m <= 8 && (inter_local & 7) == 0 && (desc->k & 15) == 0) {
      auto run_hmma = [&]() {
        if (has_esc) {
          k_p11b_hmma_bk128_n32_m8_glu<true, kGeGlu><<<inter_local / 8, 256, 0, cu_stream>>>(
              static_cast<const uint8_t*>(desc->sm),
              static_cast<const uint32_t*>(desc->p11b_ex3),
              static_cast<const uint2*>(desc->p11b_meta),
              static_cast<const uint16_t*>(desc->p11b_b3),
              static_cast<const uint8_t*>(desc->exp_lut),
              static_cast<const int32_t*>(desc->rowptr),
              static_cast<const int32_t*>(desc->ecol),
              static_cast<const float*>(desc->eval),
              static_cast<const __half*>(desc->bias),
              static_cast<const __half*>(desc->input),
              static_cast<__half*>(out_mid),
              desc->m, inter_local, desc->k);
        } else {
          k_p11b_hmma_bk128_n32_m8_glu<false, kGeGlu><<<inter_local / 8, 256, 0, cu_stream>>>(
              static_cast<const uint8_t*>(desc->sm),
              static_cast<const uint32_t*>(desc->p11b_ex3),
              static_cast<const uint2*>(desc->p11b_meta),
              static_cast<const uint16_t*>(desc->p11b_b3),
              static_cast<const uint8_t*>(desc->exp_lut),
              nullptr, nullptr, nullptr,
              static_cast<const __half*>(desc->bias),
              static_cast<const __half*>(desc->input),
              static_cast<__half*>(out_mid),
              desc->m, inter_local, desc->k);
        }
      };
      if (p11b_select_hmma_live("glu", 3ull, desc->m, inter_local, desc->k, has_esc ? 1 : 0, cu_stream, run_gemv, run_hmma)) {
        run_hmma();
        return check_kernel_launch(tag);
      }
    }
    run_gemv();
    return check_kernel_launch(tag);
  }
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_gemm_p12_swiglu(
    OnecatSession sess, const OnecatGemmP12Desc* desc,
    void* out_mid, int32_t inter_local, OnecatStream stream) {
  return launch_gemm_p12_glu<false>(sess, desc, out_mid, inter_local, stream, "onecat_gemm_p12_swiglu");
}

extern "C" OnecatStatus onecat_gemm_p12_geglu(
    OnecatSession sess, const OnecatGemmP12Desc* desc,
    void* out_mid, int32_t inter_local, OnecatStream stream) {
  return launch_gemm_p12_glu<true>(sess, desc, out_mid, inter_local, stream, "onecat_gemm_p12_geglu");
}

__global__ void k_p12_scale_expert_weights(
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ per_expert_scale,
    float* __restrict__ out_weights,
    int32_t count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    int e = expert_ids[i];
    out_weights[i] = expert_weights[i] * per_expert_scale[e];
  }
}

extern "C" void onecat_p12_scale_expert_weights(
    const int32_t* expert_ids,
    const float* expert_weights,
    const float* per_expert_scale,
    float* out_weights,
    int32_t count,
    cudaStream_t stream) {
  if (count <= 0) return;
  int blocks = (count + 255) / 256;
  k_p12_scale_expert_weights<<<blocks, 256, 0, stream>>>(
      expert_ids, expert_weights, per_expert_scale, out_weights, count);
}

// ============================================================================
// Generic Fused P12 Epilogues: Clamped-ReLU^2, 2-Way FP16+FP32 Split, and
// Strided-Input Beta Accumulate (SM70 Volta HMMA884 + Warp-GEMV, lmem == 0)
// ============================================================================

extern "C" OnecatStatus onecat_gemm_p12_relu2(
    OnecatSession sess,
    const OnecatGemmP12Desc* desc,
    float clamp_scale,
    OnecatStream stream) {
  if (sess == nullptr || !p11b_desc_valid(desc) ||
      desc->output == nullptr || desc->m < 0 || desc->n <= 0 || desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  if (desc->m > 16 || (desc->k & 15) != 0) return ONECAT_ERR_UNSUPPORTED;
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_p12_relu2");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* x = static_cast<const __half*>(desc->input);
  auto* y = static_cast<__half*>(desc->output);
  const bool has_esc = (desc->num_escapes > 0 && desc->rowptr != nullptr);
  if (desc->p11b_ex3 != nullptr) {
    onecat::sm70::p11b_detail::launch_p11b_gemv_epilogue<true, false>(
        static_cast<const uint8_t*>(desc->sm),
        static_cast<const uint32_t*>(desc->p11b_ex3),
        static_cast<const uint2*>(desc->p11b_meta),
        static_cast<const uint16_t*>(desc->p11b_b3),
        static_cast<const uint8_t*>(desc->exp_lut),
        static_cast<const int32_t*>(desc->rowptr),
        static_cast<const int32_t*>(desc->ecol),
        static_cast<const float*>(desc->eval),
        static_cast<const __half*>(desc->bias),
        x, y, desc->m, desc->n, desc->k, desc->k, clamp_scale, has_esc ? 1 : 0, cu_stream);
    return check_kernel_launch("onecat_gemm_p12_relu2:p11b");
  }
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_gemm_p12_split2_fp32(
    OnecatSession sess,
    const OnecatGemmP12Desc* desc,
    void* out0_fp16,
    void* out1_fp32,
    int32_t d0,
    int32_t d1,
    OnecatStream stream) {
  if (sess == nullptr || !p11b_desc_valid(desc) ||
      out0_fp16 == nullptr || out1_fp32 == nullptr || desc->m < 0 || desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  if ((desc->k & 15) != 0 || d0 <= 0 || d1 <= 0 ||
      (d0 & 7) != 0 || (d1 & 7) != 0 || (d0 + d1) != desc->n) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_p12_split2_fp32");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool has_esc = (desc->num_escapes > 0 && desc->rowptr != nullptr);
  const auto* x_base = static_cast<const __half*>(desc->input);
  auto* y0_base = static_cast<__half*>(out0_fp16);
  auto* y1_base = static_cast<float*>(out1_fp32);

  const size_t row_bytes = (size_t)desc->k * sizeof(__half);
  if (desc->m <= 16 || desc->workspace == nullptr || desc->workspace_bytes < row_bytes || desc->bias != nullptr) {
    onecat::sm70::p11b_detail::launch_p11b_gemv_split2_fp32(
        static_cast<const uint8_t*>(desc->sm),
        static_cast<const uint32_t*>(desc->p11b_ex3),
        static_cast<const uint2*>(desc->p11b_meta),
        static_cast<const uint16_t*>(desc->p11b_b3),
        static_cast<const uint8_t*>(desc->exp_lut),
        static_cast<const int32_t*>(desc->rowptr),
        static_cast<const int32_t*>(desc->ecol),
        static_cast<const float*>(desc->eval),
        static_cast<const __half*>(desc->bias),
        x_base, y0_base, y1_base, desc->m, d0, d1, desc->k, has_esc ? 1 : 0, cu_stream);
    return check_kernel_launch("onecat_gemm_p12_split2_fp32:p11b");
  }

  // Prefill path (M > 16): unpack both [0, d0) -> out0_fp16 and [d0, d0+d1) -> out1_fp32.
  auto* ws_fp16 = static_cast<__half*>(desc->workspace);
  const auto* sm_base = static_cast<const uint8_t*>(desc->sm);
  const auto* lut = static_cast<const uint8_t*>(desc->exp_lut);
  const auto* rowptr = static_cast<const int32_t*>(desc->rowptr);
  const auto* ecol = static_cast<const int32_t*>(desc->ecol);
  const auto* eval = static_cast<const float*>(desc->eval);
  const int cap_rows = (int)max((size_t)1, desc->workspace_bytes / row_bytes);

  auto run_slice = [&](int base_row, int slice_n, void* out_ptr, bool out_fp32) -> OnecatStatus {
    int max_rows = min(slice_n, cap_rows);
    if (max_rows >= 8) max_rows &= ~7;
    const bool tiled = (max_rows < slice_n);
    cublasHandle_t cublas = nullptr;
    if (tiled) {
      cublas = onecat::detail::unwrap_cublas(sess);
      OnecatStatus cst = onecat::sm70::check_cublas(
          cublasSetStream(cublas, cu_stream), "onecat_gemm_p12_split2_fp32 cublasSetStream");
      if (cst != ONECAT_OK) return cst;
    }
    for (int off = 0; off < slice_n; off += max_rows) {
      const int r0 = base_row + off;
      const int rn = min(max_rows, slice_n - off);
      const int32_t* esc_rp = has_esc ? rowptr : nullptr;
      onecat::sm70::p11b_detail::k_unpack_p11b_h16_range<<<ceil_div(rn, 4), 128, 0, cu_stream>>>(
          sm_base,
          static_cast<const uint32_t*>(desc->p11b_ex3),
          static_cast<const uint2*>(desc->p11b_meta),
          static_cast<const uint16_t*>(desc->p11b_b3),
          lut, esc_rp, ecol, eval, ws_fp16, r0, rn, desc->k);
      OnecatStatus ust = check_kernel_launch("onecat_gemm_p12_split2_fp32:unpack");
      if (ust != ONECAT_OK) return ust;
      if (!tiled) {
        OnecatGemmFp16Desc gdesc{};
        gdesc.a = desc->input;
        gdesc.b = ws_fp16;
        gdesc.c = out_ptr;
        gdesc.m = desc->m;
        gdesc.n = slice_n;
        gdesc.k = desc->k;
        gdesc.alpha = 1.0f;
        gdesc.beta = 0.0f;
        gdesc.out_fp32 = out_fp32;
        gdesc.accumulate_fp32 = true;
        return onecat_gemm_fp16(sess, &gdesc, stream);
      }
      const float alpha = 1.0f;
      const float beta = 0.0f;
      void* dst_tile = out_fp32
          ? static_cast<void*>(static_cast<float*>(out_ptr) + off)
          : static_cast<void*>(static_cast<__half*>(out_ptr) + off);
      const cudaDataType_t c_type = out_fp32 ? CUDA_R_32F : CUDA_R_16F;
      cublasStatus_t cb_st = cublasGemmEx(
          cublas, CUBLAS_OP_T, CUBLAS_OP_N,
          rn, desc->m, desc->k,
          &alpha, ws_fp16, CUDA_R_16F, desc->k,
          desc->input, CUDA_R_16F, desc->k,
          &beta, dst_tile, c_type, slice_n,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (cb_st == CUBLAS_STATUS_NOT_SUPPORTED) {
        cb_st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            rn, desc->m, desc->k,
            &alpha, ws_fp16, CUDA_R_16F, desc->k,
            desc->input, CUDA_R_16F, desc->k,
            &beta, dst_tile, c_type, slice_n,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
      }
      ust = onecat::sm70::check_cublas(cb_st, "onecat_gemm_p12_split2_fp32:tiled");
      if (ust != ONECAT_OK) return ust;
    }
    return ONECAT_OK;
  };

  OnecatStatus st0 = run_slice(0, d0, out0_fp16, false);
  if (st0 != ONECAT_OK) return st0;
  return run_slice(d0, d1, out1_fp32, true);
}

extern "C" OnecatStatus onecat_gemm_p12_beta_strided(
    OnecatSession sess,
    const OnecatGemmP12Desc* desc,
    int32_t a_row_stride,
    float beta,
    OnecatStream stream) {
  if (sess == nullptr || !p11b_desc_valid(desc) ||
      desc->output == nullptr || desc->m < 0 || desc->n <= 0 || desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  const int32_t a_stride = (a_row_stride > 0) ? a_row_stride : desc->k;
  if ((desc->k & 15) != 0 || a_stride < desc->k) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_p12_beta_strided");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* x_base = static_cast<const __half*>(desc->input);
  auto* y_base = static_cast<__half*>(desc->output);
  const bool has_esc = (desc->num_escapes > 0 && desc->rowptr != nullptr);
  const size_t row_bytes = (size_t)desc->k * sizeof(__half);

  // Decode / verify fast path (M <= 12): zero workspace, direct in-register strided A + beta.
  if (desc->p11b_ex3 != nullptr && (desc->m <= 12 || desc->workspace == nullptr || desc->workspace_bytes < row_bytes)) {
    onecat::sm70::p11b_detail::launch_p11b_gemv_epilogue<false, true>(
        static_cast<const uint8_t*>(desc->sm),
        static_cast<const uint32_t*>(desc->p11b_ex3),
        static_cast<const uint2*>(desc->p11b_meta),
        static_cast<const uint16_t*>(desc->p11b_b3),
        static_cast<const uint8_t*>(desc->exp_lut),
        static_cast<const int32_t*>(desc->rowptr),
        static_cast<const int32_t*>(desc->ecol),
        static_cast<const float*>(desc->eval),
        static_cast<const __half*>(desc->bias),
        x_base, y_base, desc->m, desc->n, desc->k, a_stride, beta, has_esc ? 1 : 0, cu_stream);
    return check_kernel_launch("onecat_gemm_p12_beta_strided:p11b");
  }


  // Prefill path (M > 12): unpack P12 rows into workspace FP16 + strided cuBLAS TensorCore GEMM.
  int max_rows = (int)min((size_t)desc->n, desc->workspace_bytes / row_bytes);
  if (max_rows >= 8) max_rows &= ~7;
  auto* ws_fp16 = static_cast<__half*>(desc->workspace);
  const auto* sm_base = static_cast<const uint8_t*>(desc->sm);
  const auto* lut = static_cast<const uint8_t*>(desc->exp_lut);
  const auto* rowptr = static_cast<const int32_t*>(desc->rowptr);
  const auto* ecol = static_cast<const int32_t*>(desc->ecol);
  const auto* eval = static_cast<const float*>(desc->eval);
  const auto* bias_h = static_cast<const __half*>(desc->bias);
  cublasHandle_t cublas = onecat::detail::unwrap_cublas(sess);
  OnecatStatus st = onecat::sm70::check_cublas(
      cublasSetStream(cublas, cu_stream), "onecat_gemm_p12_beta_strided cublasSetStream");
  if (st != ONECAT_OK) return st;

  for (int r0 = 0; r0 < desc->n; r0 += max_rows) {
    const int rn = min(max_rows, desc->n - r0);
    const int32_t* esc_rp = has_esc ? rowptr : nullptr;
    if ((desc->k & 1023) == 0) {
      onecat::sm70::p11b_detail::k_unpack_p11b_h16_range<true><<<ceil_div(rn, 4), 128, 0, cu_stream>>>(
          sm_base,
          static_cast<const uint32_t*>(desc->p11b_ex3),
          static_cast<const uint2*>(desc->p11b_meta),
          static_cast<const uint16_t*>(desc->p11b_b3),
          lut, esc_rp, ecol, eval, ws_fp16, r0, rn, desc->k);
    } else {
      onecat::sm70::p11b_detail::k_unpack_p11b_h16_range<false><<<ceil_div(rn, 4), 128, 0, cu_stream>>>(
          sm_base,
          static_cast<const uint32_t*>(desc->p11b_ex3),
          static_cast<const uint2*>(desc->p11b_meta),
          static_cast<const uint16_t*>(desc->p11b_b3),
          lut, esc_rp, ecol, eval, ws_fp16, r0, rn, desc->k);
    }
    st = check_kernel_launch("onecat_gemm_p12_beta_strided:unpack");
    if (st != ONECAT_OK) return st;

    const float alpha = 1.0f;
    cublasStatus_t cb_st = cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        rn, desc->m, desc->k,
        &alpha, ws_fp16, CUDA_R_16F, desc->k,
        desc->input, CUDA_R_16F, a_stride,
        &beta, y_base + r0, CUDA_R_16F, desc->n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cb_st == CUBLAS_STATUS_NOT_SUPPORTED) {
      cb_st = cublasGemmEx(
          cublas, CUBLAS_OP_T, CUBLAS_OP_N,
          rn, desc->m, desc->k,
          &alpha, ws_fp16, CUDA_R_16F, desc->k,
          desc->input, CUDA_R_16F, a_stride,
          &beta, y_base + r0, CUDA_R_16F, desc->n,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
    st = onecat::sm70::check_cublas(cb_st, "onecat_gemm_p12_beta_strided:cublas");
    if (st != ONECAT_OK) return st;

    if (bias_h != nullptr) {
      const size_t total = (size_t)desc->m * (size_t)rn;
      k_add_bias_tile_h16<<<(unsigned int)ceil_div(total, (size_t)256), 256, 0, cu_stream>>>(
          y_base, bias_h, desc->m, desc->n, r0, rn);
      st = check_kernel_launch("onecat_gemm_p12_beta_strided:bias");
      if (st != ONECAT_OK) return st;
    }
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_gemm_p12_fp16_tail(
    OnecatSession sess,
    const OnecatGemmP12Desc* desc,
    const void* tail_weight,
    void* tail_output,
    int32_t tail_n,
    OnecatStream stream) {
  if (sess == nullptr || !p11b_desc_valid(desc) || desc->output == nullptr ||
      tail_weight == nullptr || tail_output == nullptr || desc->k <= 0) {
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m < 1 || desc->m > 8 || desc->n <= 0 || tail_n <= 0 ||
      (desc->k & 15) != 0 || desc->p11b_ex3 == nullptr) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_p12_fp16_tail");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int has_esc = (desc->num_escapes > 0 && desc->rowptr != nullptr) ? 1 : 0;
  onecat::sm70::p11b_detail::launch_p11b_gemv_fp16_tail(
      static_cast<const uint8_t*>(desc->sm),
      static_cast<const uint32_t*>(desc->p11b_ex3),
      static_cast<const uint2*>(desc->p11b_meta),
      static_cast<const uint16_t*>(desc->p11b_b3),
      static_cast<const uint8_t*>(desc->exp_lut),
      static_cast<const int32_t*>(desc->rowptr),
      static_cast<const int32_t*>(desc->ecol),
      static_cast<const float*>(desc->eval),
      static_cast<const __half*>(desc->bias),
      static_cast<const __half*>(desc->input),
      static_cast<__half*>(desc->output),
      static_cast<const __half*>(tail_weight),
      static_cast<__half*>(tail_output),
      desc->m, desc->n, tail_n, desc->k, has_esc, cu_stream);
  return check_kernel_launch("onecat_gemm_p12_fp16_tail");
}
