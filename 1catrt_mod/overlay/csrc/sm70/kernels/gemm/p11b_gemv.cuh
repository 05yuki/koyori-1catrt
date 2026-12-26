#pragma once
// SPDX-License-Identifier: Apache-2.0
// Koyori native p11b: 100% parallel bit-plane sub-12-bit lossless BF16 GEMV + prefill unpack.
// Branchless 2-PRMT decode + Volta __hfma2 FP16x2 dot8 (2x FMA throughput), zero SMEM, zero lmem spill.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include <cuda_fp16.h>
#include <stdint.h>

namespace onecat::sm70::p11b_detail {

struct P11BLut4 {
  uint32_t w0, w1, w2, w3;
};

__device__ __forceinline__ P11BLut4 load_lut4(const uint8_t* exp_lut) {
  const uint4 v = __ldg(reinterpret_cast<const uint4*>(exp_lut));
  return P11BLut4{v.x, v.y, v.z, v.w};
}

__device__ __forceinline__ uint32_t u12_to_sel(uint32_t u12) {
  return (u12 & 0x7u)
       | ((u12 & 0x38u) << 1)
       | ((u12 & 0x1C0u) << 2)
       | ((u12 & 0xE00u) << 3);
}

__device__ __forceinline__ uint32_t lut_exp4_p11b(uint32_t u12, uint32_t b3_4, P11BLut4 lut) {
  const uint32_t sel = u12_to_sel(u12);
  const uint32_t e_lo = __byte_perm(lut.w0, lut.w1, sel);
  const uint32_t e_hi = __byte_perm(lut.w2, lut.w3, sel);
  const uint32_t m_sel = (((b3_4 & 0x5u) * 0x0104u) & 0x0404u)
                       | (((b3_4 & 0xAu) * 0x0820u) & 0x4040u);
  const uint32_t m = __byte_perm(0u, 0xFFFFFFFFu, m_sel);
  return (e_lo & ~m) | (e_hi & m);
}

__device__ __forceinline__ void decode4_h2_p11b(
    uint32_t sm4, uint32_t u12, uint32_t b3_4, P11BLut4 lut,
    __half2& h01, __half2& h23) {
  const uint32_t exp4 = lut_exp4_p11b(u12, b3_4, lut);
  const uint32_t sm01 = __byte_perm(sm4, 0u, 0x4140u);
  const uint32_t ex01 = __byte_perm(exp4, 0u, 0x4140u);
  const uint32_t bf01 = ((sm01 & 0x00800080u) << 8) | (ex01 << 7) | (sm01 & 0x007F007Fu);
  const uint32_t sm23 = __byte_perm(sm4, 0u, 0x4342u);
  const uint32_t ex23 = __byte_perm(exp4, 0u, 0x4342u);
  const uint32_t bf23 = ((sm23 & 0x00800080u) << 8) | (ex23 << 7) | (sm23 & 0x007F007Fu);
  h01 = __floats2half2_rn(__uint_as_float(bf01 << 16), __uint_as_float(bf01 & 0xFFFF0000u));
  h23 = __floats2half2_rn(__uint_as_float(bf23 << 16), __uint_as_float(bf23 & 0xFFFF0000u));
}

__device__ __forceinline__ float dot8_h2_u4(
    __half2 h0, __half2 h1, __half2 h2, __half2 h3, uint4 xv, float acc) {
  const __half2* xh = reinterpret_cast<const __half2*>(&xv);
  __half2 p = __hmul2(h0, xh[0]);
  p = __hfma2(h1, xh[1], p);
  p = __hfma2(h2, xh[2], p);
  p = __hfma2(h3, xh[3], p);
  const float2 f = __half22float2(p);
  return acc + f.x + f.y;
}

template <int M_BATCH, bool kAligned1024>
__global__ void __launch_bounds__(128, M_BATCH <= 4 ? 8 : 4)
k_gemv_p11b_h16(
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
    int rows, int cols, int has_escapes) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= rows) return;

  const P11BLut4 lut = load_lut4(exp_lut);
  const int n16 = cols >> 4;
  const int n8 = cols >> 3;
  const int n_tiles = (n16 + 31) >> 5;
  const int n_pairs = (n_tiles + 1) >> 1;

  const uint4* a16 = reinterpret_cast<const uint4*>(sm + static_cast<size_t>(r) * cols);
  const uint32_t* e3_ptr = ex3_w + static_cast<size_t>(r) * n_pairs * 96 + lane;
  const uint2* meta_row = tile_meta3 + static_cast<size_t>(r) * n_tiles;
  const uint4* x8_base = reinterpret_cast<const uint4*>(x);
  const uint32_t lane_mask_lt = (1u << lane) - 1u;

  float acc[M_BATCH];
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

  auto step16 = [&](int q, uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, uint32_t b3) {
    const uint4 v4 = __ldcs(a16 + q);
    __half2 h0, h1, h2, h3;
    decode4_h2_p11b(v4.x, g0, b3 & 0xFu, lut, h0, h1);
    decode4_h2_p11b(v4.y, g1, (b3 >> 4) & 0xFu, lut, h2, h3);
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
      acc[m] = dot8_h2_u4(h0, h1, h2, h3,
                          __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1)), acc[m]);
    }
    decode4_h2_p11b(v4.z, g2, (b3 >> 8) & 0xFu, lut, h0, h1);
    decode4_h2_p11b(v4.w, g3, b3 >> 12, lut, h2, h3);
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
      acc[m] = dot8_h2_u4(h0, h1, h2, h3,
                          __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1) + 1), acc[m]);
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
    if (kAligned1024 || q0 < n16) {
      const uint2 m0 = __ldg(meta_row + t0);
      uint32_t b3_0 = 0u;
      if ((m0.x >> lane) & 1u) {
        b3_0 = static_cast<uint32_t>(__ldg(b3_vals + m0.y + __popc(m0.x & lane_mask_lt)));
      }
      step16(q0,
             u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
             (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu,
             b3_0);
    }

    if (kAligned1024 || t1 < n_tiles) {
      const int q1 = t1 * 32 + lane;
      if (kAligned1024 || q1 < n16) {
        const uint2 m1 = __ldg(meta_row + t1);
        uint32_t b3_1 = 0u;
        if ((m1.x >> lane) & 1u) {
          b3_1 = static_cast<uint32_t>(__ldg(b3_vals + m1.y + __popc(m1.x & lane_mask_lt)));
        }
        step16(q1,
               (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
               (u2 >> 8) & 0xFFFu, u2 >> 20,
               b3_1);
      }
    }
  }

  if (has_escapes && rowptr != nullptr) {
    const int s0 = __ldg(rowptr + r);
    const int s1 = __ldg(rowptr + r + 1);
    for (int i = s0 + lane; i < s1; i += 32) {
      const float ev = __ldg(eval + i);
      const int c = __ldg(ecol + i);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = fmaf(ev, __half2float(__ldg(x + static_cast<size_t>(m) * cols + c)), acc[m]);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    float a = acc[m];
    for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
    if (lane == 0) {
      if (bias != nullptr) a += __half2float(__ldg(bias + r));
      y[static_cast<size_t>(m) * rows + r] = __float2half_rn(a);
    }
  }
}

__global__ void __launch_bounds__(128, 8)
k_unpack_p11b_h16_range(
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ ex3_w,
    const uint2* __restrict__ tile_meta3,
    const uint16_t* __restrict__ b3_vals,
    const uint8_t* __restrict__ exp_lut,
    __half* __restrict__ out_h16,
    int r0, int rn, int cols) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r_loc = (blockIdx.x << 2) + warp_in_blk;
  if (r_loc >= rn) return;
  const int r = r0 + r_loc;

  const P11BLut4 lut = load_lut4(exp_lut);
  const int n16 = cols >> 4;
  const int n_tiles = (n16 + 31) >> 5;
  const int n_pairs = (n_tiles + 1) >> 1;

  const uint4* a16 = reinterpret_cast<const uint4*>(sm + static_cast<size_t>(r) * cols);
  uint4* o8 = reinterpret_cast<uint4*>(out_h16 + static_cast<size_t>(r_loc) * cols);
  const uint32_t* e3_ptr = ex3_w + static_cast<size_t>(r) * n_pairs * 96 + lane;
  const uint2* meta_row = tile_meta3 + static_cast<size_t>(r) * n_tiles;
  const uint32_t lane_mask_lt = (1u << lane) - 1u;

  auto emit16 = [&](int q, uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, uint32_t b3) {
    const uint4 v4 = __ldcs(a16 + q);
    __half2 h0, h1, h2, h3;
    decode4_h2_p11b(v4.x, g0, b3 & 0xFu, lut, h0, h1);
    decode4_h2_p11b(v4.y, g1, (b3 >> 4) & 0xFu, lut, h2, h3);
    uint4 out0;
    auto* p0 = reinterpret_cast<__half2*>(&out0);
    p0[0] = h0; p0[1] = h1; p0[2] = h2; p0[3] = h3;
    o8[q * 2] = out0;

    decode4_h2_p11b(v4.z, g2, (b3 >> 8) & 0xFu, lut, h0, h1);
    decode4_h2_p11b(v4.w, g3, b3 >> 12, lut, h2, h3);
    uint4 out1;
    auto* p1 = reinterpret_cast<__half2*>(&out1);
    p1[0] = h0; p1[1] = h1; p1[2] = h2; p1[3] = h3;
    o8[q * 2 + 1] = out1;
  };

  for (int p = 0; p < n_pairs; ++p) {
    const int t0 = p << 1;
    const int t1 = t0 + 1;
    const uint32_t u0 = __ldcs(e3_ptr);
    const uint32_t u1 = __ldcs(e3_ptr + 32);
    const uint32_t u2 = __ldcs(e3_ptr + 64);
    e3_ptr += 96;

    const int q0 = t0 * 32 + lane;
    if (q0 < n16) {
      const uint2 m0 = __ldg(meta_row + t0);
      uint32_t b3_0 = ((m0.x >> lane) & 1u)
          ? static_cast<uint32_t>(__ldg(b3_vals + m0.y + __popc(m0.x & lane_mask_lt))) : 0u;
      emit16(q0, u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
             (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, b3_0);
    }
    if (t1 < n_tiles) {
      const int q1 = t1 * 32 + lane;
      if (q1 < n16) {
        const uint2 m1 = __ldg(meta_row + t1);
        uint32_t b3_1 = ((m1.x >> lane) & 1u)
            ? static_cast<uint32_t>(__ldg(b3_vals + m1.y + __popc(m1.x & lane_mask_lt))) : 0u;
        emit16(q1, (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
               (u2 >> 8) & 0xFFFu, u2 >> 20, b3_1);
      }
    }
  }
}

inline void launch_p11b_gemv(
    const uint8_t* sm, const uint32_t* ex3_w, const uint2* tile_meta3,
    const uint16_t* b3_vals, const uint8_t* lut,
    const int32_t* rowptr, const int32_t* ecol, const float* eval,
    const __half* bias, const __half* x, __half* y,
    int m_batch, int rows, int cols, int has_esc, cudaStream_t stream) {
  dim3 grid((rows + 3) / 4);
  dim3 block(128);
  const bool aligned = ((cols & 1023) == 0);
  auto run = [&](auto mb_tag) {
    constexpr int M = decltype(mb_tag)::value;
    if (aligned) {
      k_gemv_p11b_h16<M, true><<<grid, block, 0, stream>>>(
          sm, ex3_w, tile_meta3, b3_vals, lut, rowptr, ecol, eval, bias, x, y, rows, cols, has_esc);
    } else {
      k_gemv_p11b_h16<M, false><<<grid, block, 0, stream>>>(
          sm, ex3_w, tile_meta3, b3_vals, lut, rowptr, ecol, eval, bias, x, y, rows, cols, has_esc);
    }
  };
  switch (m_batch) {
    case 1: run(std::integral_constant<int, 1>{}); break;
    case 2: run(std::integral_constant<int, 2>{}); break;
    case 3: run(std::integral_constant<int, 3>{}); break;
    case 4: run(std::integral_constant<int, 4>{}); break;
    case 5: run(std::integral_constant<int, 5>{}); break;
    case 6: run(std::integral_constant<int, 6>{}); break;
    case 7: run(std::integral_constant<int, 7>{}); break;
    default: run(std::integral_constant<int, 8>{}); break;
  }
}


template <int M_BATCH, bool kAligned1024, bool kGeGlu>
__global__ void __launch_bounds__(128, M_BATCH <= 4 ? 6 : 4)
k_gemv_p11b_h16_glu(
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
    __half* __restrict__ out_mid,
    int inter_local, int cols, int has_escapes) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= inter_local) return;
  const int r_u = r + inter_local;

  const P11BLut4 lut = load_lut4(exp_lut);
  const int n16 = cols >> 4;
  const int n8 = cols >> 3;
  const int n_tiles = (n16 + 31) >> 5;
  const int n_pairs = (n_tiles + 1) >> 1;

  const uint4* ag = reinterpret_cast<const uint4*>(sm + static_cast<size_t>(r) * cols);
  const uint4* au = reinterpret_cast<const uint4*>(sm + static_cast<size_t>(r_u) * cols);
  const uint32_t* eg3 = ex3_w + static_cast<size_t>(r) * n_pairs * 96 + lane;
  const uint32_t* eu3 = ex3_w + static_cast<size_t>(r_u) * n_pairs * 96 + lane;
  const uint2* mg = tile_meta3 + static_cast<size_t>(r) * n_tiles;
  const uint2* mu = tile_meta3 + static_cast<size_t>(r_u) * n_tiles;
  const uint4* x8_base = reinterpret_cast<const uint4*>(x);
  const uint32_t lane_mask_lt = (1u << lane) - 1u;

  float acc_g[M_BATCH];
  float acc_u[M_BATCH];
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

  auto step16_glu = [&](int q,
                        uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, uint32_t b3g,
                        uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, uint32_t b3u) {
    const uint4 vg = __ldcs(ag + q);
    const uint4 vu = __ldcs(au + q);
    __half2 hg0, hg1, hg2, hg3, hu0, hu1, hu2, hu3;
    decode4_h2_p11b(vg.x, g0, b3g & 0xFu, lut, hg0, hg1);
    decode4_h2_p11b(vg.y, g1, (b3g >> 4) & 0xFu, lut, hg2, hg3);
    decode4_h2_p11b(vu.x, u0, b3u & 0xFu, lut, hu0, hu1);
    decode4_h2_p11b(vu.y, u1, (b3u >> 4) & 0xFu, lut, hu2, hu3);
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
      const uint4 xv = __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1));
      acc_g[m] = dot8_h2_u4(hg0, hg1, hg2, hg3, xv, acc_g[m]);
      acc_u[m] = dot8_h2_u4(hu0, hu1, hu2, hu3, xv, acc_u[m]);
    }
    decode4_h2_p11b(vg.z, g2, (b3g >> 8) & 0xFu, lut, hg0, hg1);
    decode4_h2_p11b(vg.w, g3, b3g >> 12, lut, hg2, hg3);
    decode4_h2_p11b(vu.z, u2, (b3u >> 8) & 0xFu, lut, hu0, hu1);
    decode4_h2_p11b(vu.w, u3, b3u >> 12, lut, hu2, hu3);
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
      const uint4 xv = __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1) + 1);
      acc_g[m] = dot8_h2_u4(hg0, hg1, hg2, hg3, xv, acc_g[m]);
      acc_u[m] = dot8_h2_u4(hu0, hu1, hu2, hu3, xv, acc_u[m]);
    }
  };

  for (int p = 0; p < n_pairs; ++p) {
    const int t0 = p << 1;
    const int t1 = t0 + 1;
    const uint32_t gw0 = __ldcs(eg3), gw1 = __ldcs(eg3 + 32), gw2 = __ldcs(eg3 + 64);
    const uint32_t uw0 = __ldcs(eu3), uw1 = __ldcs(eu3 + 32), uw2 = __ldcs(eu3 + 64);
    eg3 += 96; eu3 += 96;

    const int q0 = t0 * 32 + lane;
    if (kAligned1024 || q0 < n16) {
      const uint2 m0g = __ldg(mg + t0), m0u = __ldg(mu + t0);
      const uint32_t b3g = ((m0g.x >> lane) & 1u)
          ? static_cast<uint32_t>(__ldg(b3_vals + m0g.y + __popc(m0g.x & lane_mask_lt))) : 0u;
      const uint32_t b3u = ((m0u.x >> lane) & 1u)
          ? static_cast<uint32_t>(__ldg(b3_vals + m0u.y + __popc(m0u.x & lane_mask_lt))) : 0u;
      step16_glu(q0,
                 gw0 & 0xFFFu, (gw0 >> 12) & 0xFFFu, (gw0 >> 24) | ((gw1 & 0xFu) << 8), (gw1 >> 4) & 0xFFFu, b3g,
                 uw0 & 0xFFFu, (uw0 >> 12) & 0xFFFu, (uw0 >> 24) | ((uw1 & 0xFu) << 8), (uw1 >> 4) & 0xFFFu, b3u);
    }
    if (kAligned1024 || t1 < n_tiles) {
      const int q1 = t1 * 32 + lane;
      if (kAligned1024 || q1 < n16) {
        const uint2 m1g = __ldg(mg + t1), m1u = __ldg(mu + t1);
        const uint32_t b3g = ((m1g.x >> lane) & 1u)
            ? static_cast<uint32_t>(__ldg(b3_vals + m1g.y + __popc(m1g.x & lane_mask_lt))) : 0u;
        const uint32_t b3u = ((m1u.x >> lane) & 1u)
            ? static_cast<uint32_t>(__ldg(b3_vals + m1u.y + __popc(m1u.x & lane_mask_lt))) : 0u;
        step16_glu(q1,
                   (gw1 >> 16) & 0xFFFu, (gw1 >> 28) | ((gw2 & 0xFFu) << 4), (gw2 >> 8) & 0xFFFu, gw2 >> 20, b3g,
                   (uw1 >> 16) & 0xFFFu, (uw1 >> 28) | ((uw2 & 0xFFu) << 4), (uw2 >> 8) & 0xFFFu, uw2 >> 20, b3u);
      }
    }
  }

  if (has_escapes && rowptr != nullptr) {
    const int sg0 = __ldg(rowptr + r), sg1 = __ldg(rowptr + r + 1);
    for (int i = sg0 + lane; i < sg1; i += 32) {
      const float ev = __ldg(eval + i); const int c = __ldg(ecol + i);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m)
        acc_g[m] = fmaf(ev, __half2float(__ldg(x + static_cast<size_t>(m) * cols + c)), acc_g[m]);
    }
    const int su0 = __ldg(rowptr + r_u), su1 = __ldg(rowptr + r_u + 1);
    for (int i = su0 + lane; i < su1; i += 32) {
      const float ev = __ldg(eval + i); const int c = __ldg(ecol + i);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m)
        acc_u[m] = fmaf(ev, __half2float(__ldg(x + static_cast<size_t>(m) * cols + c)), acc_u[m]);
    }
  }

#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    float g = acc_g[m], u = acc_u[m];
    for (int o = 16; o > 0; o >>= 1) {
      g += __shfl_down_sync(0xffffffffu, g, o);
      u += __shfl_down_sync(0xffffffffu, u, o);
    }
    if (lane == 0) {
      if (bias != nullptr) {
        g += __half2float(__ldg(bias + r));
        u += __half2float(__ldg(bias + r_u));
      }
      float act;
      if constexpr (kGeGlu) {
        const float t = 0.7978845608f * (g + 0.044715f * g * g * g);
        act = 0.5f * g * (1.0f + tanhf(t));
      } else {
        act = g / (1.0f + expf(-g));
      }
      out_mid[static_cast<size_t>(m) * inter_local + r] = __float2half_rn(act * u);
    }
  }
}

template <bool kGeGlu>
inline void launch_p11b_glu(
    const uint8_t* sm, const uint32_t* ex3_w, const uint2* tile_meta3,
    const uint16_t* b3_vals, const uint8_t* lut,
    const int32_t* rowptr, const int32_t* ecol, const float* eval,
    const __half* bias, const __half* x, __half* out_mid,
    int m_batch, int inter_local, int cols, int has_esc, cudaStream_t stream) {
  dim3 grid((inter_local + 3) / 4);
  dim3 block(128);
  const bool aligned = ((cols & 1023) == 0);
  auto run = [&](auto mb_tag) {
    constexpr int M = decltype(mb_tag)::value;
    if (aligned) {
      k_gemv_p11b_h16_glu<M, true, kGeGlu><<<grid, block, 0, stream>>>(
          sm, ex3_w, tile_meta3, b3_vals, lut, rowptr, ecol, eval, bias, x, out_mid, inter_local, cols, has_esc);
    } else {
      k_gemv_p11b_h16_glu<M, false, kGeGlu><<<grid, block, 0, stream>>>(
          sm, ex3_w, tile_meta3, b3_vals, lut, rowptr, ecol, eval, bias, x, out_mid, inter_local, cols, has_esc);
    }
  };
  switch (m_batch) {
    case 1: run(std::integral_constant<int, 1>{}); break;
    case 2: run(std::integral_constant<int, 2>{}); break;
    case 3: run(std::integral_constant<int, 3>{}); break;
    case 4: run(std::integral_constant<int, 4>{}); break;
    case 5: run(std::integral_constant<int, 5>{}); break;
    case 6: run(std::integral_constant<int, 6>{}); break;
    case 7: run(std::integral_constant<int, 7>{}); break;
    default: run(std::integral_constant<int, 8>{}); break;
  }
}

}  // namespace onecat::sm70::p11b_detail
