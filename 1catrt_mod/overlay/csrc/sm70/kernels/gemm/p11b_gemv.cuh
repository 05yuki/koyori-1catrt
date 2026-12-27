#pragma once
// SPDX-License-Identifier: Apache-2.0
// Koyori native p11b: 100% parallel bit-plane sub-12-bit lossless BF16 GEMV + prefill unpack.
// Branchless 2-PRMT decode + direct FP32 FMA GEMV + warp-uniform nob3 fast path, zero SMEM, zero lmem spill.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include <cuda_fp16.h>
#include <stdint.h>
#include <type_traits>

namespace onecat::sm70::p11b_detail {

struct P11BLut4 {
  uint32_t w0, w1, w2, w3;
};

__device__ __forceinline__ P11BLut4 load_lut4(const uint8_t* exp_lut) {
  const uint4 v = __ldg(reinterpret_cast<const uint4*>(exp_lut));
  return P11BLut4{v.x, v.y, v.z, v.w};
}

__device__ __forceinline__ uint32_t u12_to_sel(uint32_t u12) {
  const uint32_t x = (u12 & 0x03Fu) | ((u12 & 0xFC0u) << 2);
  return (x & 0x0707u) | ((x & 0x3838u) << 1);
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

// Direct BF16->FP32 decode for GEMV (avoids FP32->FP16->FP32 round-trip & preserves full BF16 range).
__device__ __forceinline__ void decode4_f32_p11b(
    uint32_t sm4, uint32_t u12, uint32_t b3_4, P11BLut4 lut,
    float& w0, float& w1, float& w2, float& w3) {
  const uint32_t exp4 = lut_exp4_p11b(u12, b3_4, lut);
  const uint32_t sm01 = __byte_perm(sm4, 0u, 0x4140u);
  const uint32_t ex01 = __byte_perm(exp4, 0u, 0x4140u);
  const uint32_t bf01 = ((sm01 & 0x00800080u) << 8) | (ex01 << 7) | (sm01 & 0x007F007Fu);
  const uint32_t sm23 = __byte_perm(sm4, 0u, 0x4342u);
  const uint32_t ex23 = __byte_perm(exp4, 0u, 0x4342u);
  const uint32_t bf23 = ((sm23 & 0x00800080u) << 8) | (ex23 << 7) | (sm23 & 0x007F007Fu);
  w0 = __uint_as_float(bf01 << 16);
  w1 = __uint_as_float(bf01 & 0xFFFF0000u);
  w2 = __uint_as_float(bf23 << 16);
  w3 = __uint_as_float(bf23 & 0xFFFF0000u);
}

__device__ __forceinline__ void decode4_f32_p11b_nob3(
    uint32_t sm4, uint32_t u12, P11BLut4 lut,
    float& w0, float& w1, float& w2, float& w3) {
  const uint32_t exp4 = __byte_perm(lut.w0, lut.w1, u12_to_sel(u12));
  const uint32_t sm01 = __byte_perm(sm4, 0u, 0x4140u);
  const uint32_t ex01 = __byte_perm(exp4, 0u, 0x4140u);
  const uint32_t bf01 = ((sm01 & 0x00800080u) << 8) | (ex01 << 7) | (sm01 & 0x007F007Fu);
  const uint32_t sm23 = __byte_perm(sm4, 0u, 0x4342u);
  const uint32_t ex23 = __byte_perm(exp4, 0u, 0x4342u);
  const uint32_t bf23 = ((sm23 & 0x00800080u) << 8) | (ex23 << 7) | (sm23 & 0x007F007Fu);
  w0 = __uint_as_float(bf01 << 16);
  w1 = __uint_as_float(bf01 & 0xFFFF0000u);
  w2 = __uint_as_float(bf23 << 16);
  w3 = __uint_as_float(bf23 & 0xFFFF0000u);
}

__device__ __forceinline__ float dot8_f32_u4(
    float w0, float w1, float w2, float w3,
    float w4, float w5, float w6, float w7,
    uint4 xv, float acc) {
  const __half2* xh = reinterpret_cast<const __half2*>(&xv);
  const float2 x0 = __half22float2(xh[0]);
  const float2 x1 = __half22float2(xh[1]);
  const float2 x2 = __half22float2(xh[2]);
  const float2 x3 = __half22float2(xh[3]);
  acc = fmaf(w0, x0.x, acc);
  acc = fmaf(w1, x0.y, acc);
  acc = fmaf(w2, x1.x, acc);
  acc = fmaf(w3, x1.y, acc);
  acc = fmaf(w4, x2.x, acc);
  acc = fmaf(w5, x2.y, acc);
  acc = fmaf(w6, x3.x, acc);
  acc = fmaf(w7, x3.y, acc);
  return acc;
}

// 0-ULP parity with `clamped_relu2_scalar` in `wide_res.cu`: rounds `sum` to FP16 first.
__device__ __forceinline__ __half p12_clamped_relu2_h16(float sum, float clamp_scale) {
  const __half xh = __float2half_rn(sum);
  const float xf = __half2float(xh);
  if (isnan(xf)) return xh;
  if (xf <= 0.0f) return __ushort_as_half(0u);
  const float clamped =
      (clamp_scale > 0.0f) ? (clamp_scale * tanhf(xf / clamp_scale)) : xf;
  if (isnan(clamped)) return __float2half_rn(clamped);
  const float r = fmaxf(0.0f, __half2float(__float2half_rn(clamped)));
  return __float2half_rn(r * r);
}

template <bool kGeGlu>
__device__ __forceinline__ float p11b_glu_act(float g) {
  if constexpr (kGeGlu) {
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * g * (1.0f + 0.044715f * g * g)));
  } else {
    return g / (1.0f + expf(-g));
  }
}

struct P11BPrefetch8 {
  uint2 sm8;
  uint32_t g0;
  uint32_t g1;
  uint32_t b3_8;
};

__device__ __forceinline__ P11BPrefetch8 p11b_prefetch8(
    const uint8_t* __restrict__ sm_row,
    const uint32_t* __restrict__ ex3_row,
    const uint2* __restrict__ meta_row,
    const uint16_t* __restrict__ b3_vals,
    size_t k_off) {
  P11BPrefetch8 pf;
  pf.sm8 = __ldcs(reinterpret_cast<const uint2*>(sm_row + k_off));
  const size_t q = k_off >> 4;
  const size_t t = q >> 5;
  const uint32_t lane_q = static_cast<uint32_t>(q & 31u);
  const size_t p = t >> 1;
  const uint32_t is_t1 = static_cast<uint32_t>(t & 1u);
  const uint32_t sub8 = static_cast<uint32_t>((k_off >> 3) & 1u);
  const uint32_t* ep = ex3_row + p * 96u + lane_q;
  if (is_t1 == 0u) {
    const uint32_t u0 = __ldg(ep);
    if (sub8 == 0u) {
      pf.g0 = u0 & 0xFFFu;
      pf.g1 = (u0 >> 12) & 0xFFFu;
    } else {
      const uint32_t u1 = __ldg(ep + 32);
      pf.g0 = (u0 >> 24) | ((u1 & 0xFu) << 8);
      pf.g1 = (u1 >> 4) & 0xFFFu;
    }
  } else {
    if (sub8 == 0u) {
      const uint32_t u1 = __ldg(ep + 32);
      const uint32_t u2 = __ldg(ep + 64);
      pf.g0 = (u1 >> 16) & 0xFFFu;
      pf.g1 = (u1 >> 28) | ((u2 & 0xFFu) << 4);
    } else {
      const uint32_t u2 = __ldg(ep + 64);
      pf.g0 = (u2 >> 8) & 0xFFFu;
      pf.g1 = u2 >> 20;
    }
  }
  const uint2 meta = __ldg(meta_row + t);
  uint32_t b3_8 = 0u;
  if (meta.x != 0u && ((meta.x >> lane_q) & 1u)) {
    const uint32_t b3_16 = static_cast<uint32_t>(
        __ldg(b3_vals + meta.y + __popc(meta.x & ((1u << lane_q) - 1u))));
    b3_8 = sub8 ? (b3_16 >> 8) : (b3_16 & 0xFFu);
  }
  pf.b3_8 = b3_8;
  return pf;
}

// Warp-paired prefetch: even/odd lane pairs share (q, t, p) -> 1 L1 __ldg per thread + 1 shfl_xor.
__device__ __forceinline__ P11BPrefetch8 p11b_prefetch8_pair(
    const uint8_t* __restrict__ sm_row,
    const uint32_t* __restrict__ ex3_row,
    const uint2* __restrict__ meta_row,
    const uint16_t* __restrict__ b3_vals,
    size_t k_off) {
  P11BPrefetch8 pf;
  pf.sm8 = __ldcs(reinterpret_cast<const uint2*>(sm_row + k_off));
  const size_t q = k_off >> 4;
  const size_t t = q >> 5;
  const uint32_t lane_q = static_cast<uint32_t>(q & 31u);
  const size_t p = t >> 1;
  const uint32_t is_t1 = static_cast<uint32_t>(t & 1u);
  const uint32_t sub8 = static_cast<uint32_t>((k_off >> 3) & 1u);
  const uint32_t* ep = ex3_row + p * 96u + lane_q;
  const uint32_t u_mine = __ldg(ep + (is_t1 + sub8) * 32u);
  const uint32_t u_peer = __shfl_xor_sync(0xFFFFFFFFu, u_mine, 1);
  if (is_t1 == 0u) {
    pf.g0 = sub8 ? ((u_peer >> 24) | ((u_mine & 0xFu) << 8)) : (u_mine & 0xFFFu);
    pf.g1 = sub8 ? ((u_mine >> 4) & 0xFFFu) : ((u_mine >> 12) & 0xFFFu);
  } else {
    pf.g0 = sub8 ? ((u_mine >> 8) & 0xFFFu) : ((u_mine >> 16) & 0xFFFu);
    pf.g1 = sub8 ? (u_mine >> 20) : ((u_mine >> 28) | ((u_peer & 0xFFu) << 4));
  }
  const uint2 meta = __ldg(meta_row + t);
  uint32_t b3_16 = 0u;
  if (sub8 == 0u && meta.x != 0u && ((meta.x >> lane_q) & 1u)) {
    b3_16 = static_cast<uint32_t>(
        __ldg(b3_vals + meta.y + __popc(meta.x & ((1u << lane_q) - 1u))));
  }
  const uint32_t b3_shared = __shfl_sync(0xFFFFFFFFu, b3_16, (threadIdx.x & 31u) & ~1u);
  pf.b3_8 = sub8 ? (b3_shared >> 8) : (b3_shared & 0xFFu);
  return pf;
}

__device__ __forceinline__ uint4 p11b_decode8_h16(P11BPrefetch8 pf, P11BLut4 lut) {
  __half2 h0, h1, h2, h3;
  decode4_h2_p11b(pf.sm8.x, pf.g0, pf.b3_8 & 0xFu, lut, h0, h1);
  decode4_h2_p11b(pf.sm8.y, pf.g1, pf.b3_8 >> 4, lut, h2, h3);
  uint4 out;
  out.x = *reinterpret_cast<const uint32_t*>(&h0);
  out.y = *reinterpret_cast<const uint32_t*>(&h1);
  out.z = *reinterpret_cast<const uint32_t*>(&h2);
  out.w = *reinterpret_cast<const uint32_t*>(&h3);
  return out;
}

__device__ __forceinline__ uint4 p11b_load8_h16(
    const uint8_t* __restrict__ sm_row,
    const uint32_t* __restrict__ ex3_row,
    const uint2* __restrict__ meta_row,
    const uint16_t* __restrict__ b3_vals,
    size_t k_off,
    P11BLut4 lut) {
  return p11b_decode8_h16(p11b_prefetch8(sm_row, ex3_row, meta_row, b3_vals, k_off), lut);
}

__device__ __forceinline__ uint4 p11b_load8_h16_pair(
    const uint8_t* __restrict__ sm_row,
    const uint32_t* __restrict__ ex3_row,
    const uint2* __restrict__ meta_row,
    const uint16_t* __restrict__ b3_vals,
    size_t k_off,
    P11BLut4 lut) {
  return p11b_decode8_h16(p11b_prefetch8_pair(sm_row, ex3_row, meta_row, b3_vals, k_off), lut);
}

__device__ __forceinline__ void decode4_h2_p11b_nob3(
    uint32_t sm4, uint32_t u12, P11BLut4 lut,
    __half2& h01, __half2& h23) {
  const uint32_t x = (u12 & 0x03Fu) | ((u12 & 0xFC0u) << 2);
  const uint32_t sel = (x & 0x0707u) | ((x & 0x3838u) << 1);
  const uint32_t exp4 = __byte_perm(lut.w0, lut.w1, sel);
  const uint32_t sm01 = __byte_perm(sm4, 0u, 0x4140u);
  const uint32_t ex01 = __byte_perm(exp4, 0u, 0x4140u);
  const uint32_t bf01 = ((sm01 & 0x00800080u) << 8) | (ex01 << 7) | (sm01 & 0x007F007Fu);
  const uint32_t sm23 = __byte_perm(sm4, 0u, 0x4342u);
  const uint32_t ex23 = __byte_perm(exp4, 0u, 0x4342u);
  const uint32_t bf23 = ((sm23 & 0x00800080u) << 8) | (ex23 << 7) | (sm23 & 0x007F007Fu);
  h01 = __floats2half2_rn(__uint_as_float(bf01 << 16), __uint_as_float(bf01 & 0xFFFF0000u));
  h23 = __floats2half2_rn(__uint_as_float(bf23 << 16), __uint_as_float(bf23 & 0xFFFF0000u));
}

__device__ __forceinline__ uint4 p11b_decode8_h16_nob3(P11BPrefetch8 pf, P11BLut4 lut) {
  __half2 h0, h1, h2, h3;
  decode4_h2_p11b_nob3(pf.sm8.x, pf.g0, lut, h0, h1);
  decode4_h2_p11b_nob3(pf.sm8.y, pf.g1, lut, h2, h3);
  uint4 out;
  out.x = *reinterpret_cast<const uint32_t*>(&h0);
  out.y = *reinterpret_cast<const uint32_t*>(&h1);
  out.z = *reinterpret_cast<const uint32_t*>(&h2);
  out.w = *reinterpret_cast<const uint32_t*>(&h3);
  return out;
}

__device__ __forceinline__ uint4 p11b_decode8_h16_fast(P11BPrefetch8 pf, P11BLut4 lut, uint32_t has_b3_warp) {
  return has_b3_warp ? p11b_decode8_h16(pf, lut) : p11b_decode8_h16_nob3(pf, lut);
}

// Fast pair prefetch using pre-loaded tile meta (hoisted once per 4 BK=128 steps = 512 elements).
// Uses 8-lane step-local __any_sync so steps without b3 skip b3 loads and use nob3 decode warp-uniformly.
__device__ __forceinline__ P11BPrefetch8 p11b_prefetch8_pair_meta(
    const uint8_t* __restrict__ sm_ptr,
    const uint32_t* __restrict__ ep,
    uint2 meta,
    const uint16_t* __restrict__ b3_vals,
    uint32_t lane_q,
    uint32_t is_t1,
    uint32_t sub8,
    uint32_t even_lane,
    uint32_t& has_b3_warp) {
  P11BPrefetch8 pf;
  pf.sm8 = __ldcs(reinterpret_cast<const uint2*>(sm_ptr));
  const uint32_t u_mine = __ldg(ep);
  const uint32_t u_peer = __shfl_xor_sync(0xFFFFFFFFu, u_mine, 1);
  if (is_t1 == 0u) {
    pf.g0 = sub8 ? ((u_peer >> 24) | ((u_mine & 0xFu) << 8)) : (u_mine & 0xFFFu);
    pf.g1 = sub8 ? ((u_mine >> 4) & 0xFFFu) : ((u_mine >> 12) & 0xFFFu);
  } else {
    pf.g0 = sub8 ? ((u_mine >> 8) & 0xFFFu) : ((u_mine >> 16) & 0xFFFu);
    pf.g1 = sub8 ? (u_mine >> 20) : ((u_mine >> 28) | ((u_peer & 0xFFu) << 4));
  }
  const uint32_t step_mask = 0xFFu << (lane_q & ~7u);
  has_b3_warp = __any_sync(0xFFFFFFFFu, (meta.x & step_mask) != 0u) ? 1u : 0u;
  if (__builtin_expect(has_b3_warp != 0u, 0)) {
    uint32_t b3_16 = 0u;
    if (sub8 == 0u && ((meta.x >> lane_q) & 1u)) {
      b3_16 = static_cast<uint32_t>(
          __ldg(b3_vals + meta.y + __popc(meta.x & ((1u << lane_q) - 1u))));
    }
    const uint32_t b3_shared = __shfl_sync(0xFFFFFFFFu, b3_16, even_lane);
    pf.b3_8 = sub8 ? (b3_shared >> 8) : (b3_shared & 0xFFu);
  } else {
    pf.b3_8 = 0u;
  }
  return pf;
}

struct P11BRawLoad8 {
  uint2 sm8;
  uint32_t u_mine;
  uint32_t b3_16;
  uint32_t has_b3_warp;
};

// Pure global-load issue: ZERO shfl, ZERO consumption -> overlaps 100% with HMMA884!
// Step-local 8-lane b3 check enables warp-uniform nob3 decode whenever this 128-K step has no b3.
__device__ __forceinline__ P11BRawLoad8 p11b_issue_load8_pair(
    const uint8_t* __restrict__ sm_ptr,
    const uint32_t* __restrict__ ep,
    uint2 meta,
    const uint16_t* __restrict__ b3_vals,
    uint32_t lane_q,
    uint32_t sub8) {
  P11BRawLoad8 ld;
  ld.sm8 = __ldcs(reinterpret_cast<const uint2*>(sm_ptr));
  ld.u_mine = __ldg(ep);
  const uint32_t step_mask = 0xFFu << (lane_q & ~7u);
  ld.has_b3_warp = __any_sync(0xFFFFFFFFu, (meta.x & step_mask) != 0u) ? 1u : 0u;
  uint32_t b3_16 = 0u;
  if (ld.has_b3_warp && sub8 == 0u && ((meta.x >> lane_q) & 1u)) {
    b3_16 = static_cast<uint32_t>(
        __ldg(b3_vals + meta.y + __popc(meta.x & ((1u << lane_q) - 1u))));
  }
  ld.b3_16 = b3_16;
  return ld;
}

// Consumes raw loads AFTER hmma_k16_smem_step completes.
__device__ __forceinline__ uint4 p11b_finish_decode8_pair(
    P11BRawLoad8 ld,
    uint32_t is_t1,
    uint32_t sub8,
    uint32_t even_lane,
    P11BLut4 lut) {
  const uint32_t u_peer = __shfl_xor_sync(0xFFFFFFFFu, ld.u_mine, 1);
  P11BPrefetch8 pf;
  pf.sm8 = ld.sm8;
  if (is_t1 == 0u) {
    pf.g0 = sub8 ? ((u_peer >> 24) | ((ld.u_mine & 0xFu) << 8)) : (ld.u_mine & 0xFFFu);
    pf.g1 = sub8 ? ((ld.u_mine >> 4) & 0xFFFu) : ((ld.u_mine >> 12) & 0xFFFu);
  } else {
    pf.g0 = sub8 ? ((ld.u_mine >> 8) & 0xFFFu) : ((ld.u_mine >> 16) & 0xFFFu);
    pf.g1 = sub8 ? (ld.u_mine >> 20) : ((ld.u_mine >> 28) | ((u_peer & 0xFFu) << 4));
  }
  if (ld.has_b3_warp) {
    const uint32_t b3_shared = __shfl_sync(0xFFFFFFFFu, ld.b3_16, even_lane);
    pf.b3_8 = sub8 ? (b3_shared >> 8) : (b3_shared & 0xFFu);
    return p11b_decode8_h16(pf, lut);
  }
  pf.b3_8 = 0u;
  return p11b_decode8_h16_nob3(pf, lut);
}

__device__ __forceinline__ float dot8_h2_u4(
    __half2 h0, __half2 h1, __half2 h2, __half2 h3, uint4 xv, float acc) {
  const __half2* xh = reinterpret_cast<const __half2*>(&xv);
  const float2 w0 = __half22float2(h0), x0 = __half22float2(xh[0]);
  const float2 w1 = __half22float2(h1), x1 = __half22float2(xh[1]);
  const float2 w2 = __half22float2(h2), x2 = __half22float2(xh[2]);
  const float2 w3 = __half22float2(h3), x3 = __half22float2(xh[3]);
  acc = fmaf(w0.x, x0.x, acc);
  acc = fmaf(w0.y, x0.y, acc);
  acc = fmaf(w1.x, x1.x, acc);
  acc = fmaf(w1.y, x1.y, acc);
  acc = fmaf(w2.x, x2.x, acc);
  acc = fmaf(w2.y, x2.y, acc);
  acc = fmaf(w3.x, x3.x, acc);
  acc = fmaf(w3.y, x3.y, acc);
  return acc;
}

template <int M_BATCH, bool kAligned1024, bool Paired = false>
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

  auto step16 = [&](int q, uint4 v4, uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, uint2 meta, uint32_t b3) {
    float w0, w1, w2, w3, w4, w5, w6, w7;
    if (__builtin_expect(meta.x == 0u, 1)) {
      decode4_f32_p11b_nob3(v4.x, g0, lut, w0, w1, w2, w3);
      decode4_f32_p11b_nob3(v4.y, g1, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = dot8_f32_u4(w0, w1, w2, w3, w4, w5, w6, w7,
                             __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1)), acc[m]);
      }
      decode4_f32_p11b_nob3(v4.z, g2, lut, w0, w1, w2, w3);
      decode4_f32_p11b_nob3(v4.w, g3, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = dot8_f32_u4(w0, w1, w2, w3, w4, w5, w6, w7,
                             __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1) + 1), acc[m]);
      }
    } else {
      if constexpr (!Paired) {
        if ((meta.x >> lane) & 1u)
          b3 = __ldg(b3_vals + meta.y + __popc(meta.x & lane_mask_lt));
      }
      decode4_f32_p11b(v4.x, g0, b3 & 0xFu, lut, w0, w1, w2, w3);
      decode4_f32_p11b(v4.y, g1, (b3 >> 4) & 0xFu, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = dot8_f32_u4(w0, w1, w2, w3, w4, w5, w6, w7,
                             __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1)), acc[m]);
      }
      decode4_f32_p11b(v4.z, g2, (b3 >> 8) & 0xFu, lut, w0, w1, w2, w3);
      decode4_f32_p11b(v4.w, g3, b3 >> 12, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = dot8_f32_u4(w0, w1, w2, w3, w4, w5, w6, w7,
                             __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1) + 1), acc[m]);
      }
    }
  };

  for (int p = 0; p < n_pairs; ++p) {
    const int t0 = p << 1;
    const int t1 = t0 + 1;
    const uint32_t u0 = __ldcs(e3_ptr);
    const uint32_t u1 = __ldcs(e3_ptr + 32);
    const uint32_t u2 = __ldcs(e3_ptr + 64);
    e3_ptr += 96;

    if constexpr (Paired) {
      const int q0 = t0 * 32 + lane;
      const int q1 = q0 + 32;
      const bool valid0 = kAligned1024 || q0 < n16;
      const bool valid1 = kAligned1024 || q1 < n16;
      // Issue both independent planes before consuming either sparse mask.
      const uint2 m0 = __ldg(meta_row + t0);
      const uint2 m1 = (kAligned1024 || t1 < n_tiles) ? __ldg(meta_row + t1) : uint2{};
      const uint4 v0 = valid0 ? __ldcs(a16 + q0) : uint4{};
      const uint4 v1 = valid1 ? __ldcs(a16 + q1) : uint4{};
      auto high = [&](uint2 m, bool valid) -> uint32_t {
        if (valid && ((m.x >> lane) & 1u))
          return __ldg(b3_vals + m.y + __popc(m.x & lane_mask_lt));
        return 0u;
      };
      const uint32_t b0 = high(m0, valid0);
      const uint32_t b1 = high(m1, valid1);
      if (valid0)
        step16(q0, v0, u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
               (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, m0, b0);
      if (valid1)
        step16(q1, v1, (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
               (u2 >> 8) & 0xFFFu, u2 >> 20, m1, b1);
    } else {
      const int q0 = t0 * 32 + lane;
      if (kAligned1024 || q0 < n16) {
        const uint2 m0 = __ldg(meta_row + t0);
        step16(q0, __ldcs(a16 + q0),
               u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
               (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu,
               m0, 0u);
      }

      if (kAligned1024 || t1 < n_tiles) {
        const int q1 = t1 * 32 + lane;
        if (kAligned1024 || q1 < n16) {
          const uint2 m1 = __ldg(meta_row + t1);
          step16(q1, __ldcs(a16 + q1),
                 (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
                 (u2 >> 8) & 0xFFFu, u2 >> 20,
                 m1, 0u);
        }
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

static __global__ void __launch_bounds__(128, 8)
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

template <bool Paired = false>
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
      k_gemv_p11b_h16<M, true, Paired><<<grid, block, 0, stream>>>(
          sm, ex3_w, tile_meta3, b3_vals, lut, rowptr, ecol, eval, bias, x, y, rows, cols, has_esc);
    } else {
      k_gemv_p11b_h16<M, false, Paired><<<grid, block, 0, stream>>>(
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
                        uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, uint2 metag,
                        uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, uint2 metau) {
    const uint4 vg = __ldcs(ag + q);
    const uint4 vu = __ldcs(au + q);
    uint32_t b3g = 0u, b3u = 0u;
    if (metag.x != 0u && ((metag.x >> lane) & 1u)) {
      b3g = static_cast<uint32_t>(__ldg(b3_vals + metag.y + __popc(metag.x & lane_mask_lt)));
    }
    if (metau.x != 0u && ((metau.x >> lane) & 1u)) {
      b3u = static_cast<uint32_t>(__ldg(b3_vals + metau.y + __popc(metau.x & lane_mask_lt)));
    }
    float gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7;
    float uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7;
    if (__builtin_expect((metag.x | metau.x) == 0u, 1)) {
      decode4_f32_p11b_nob3(vg.x, g0, lut, gw0, gw1, gw2, gw3);
      decode4_f32_p11b_nob3(vg.y, g1, lut, gw4, gw5, gw6, gw7);
      decode4_f32_p11b_nob3(vu.x, u0, lut, uw0, uw1, uw2, uw3);
      decode4_f32_p11b_nob3(vu.y, u1, lut, uw4, uw5, uw6, uw7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        const uint4 xv = __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1));
        acc_g[m] = dot8_f32_u4(gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7, xv, acc_g[m]);
        acc_u[m] = dot8_f32_u4(uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7, xv, acc_u[m]);
      }
      decode4_f32_p11b_nob3(vg.z, g2, lut, gw0, gw1, gw2, gw3);
      decode4_f32_p11b_nob3(vg.w, g3, lut, gw4, gw5, gw6, gw7);
      decode4_f32_p11b_nob3(vu.z, u2, lut, uw0, uw1, uw2, uw3);
      decode4_f32_p11b_nob3(vu.w, u3, lut, uw4, uw5, uw6, uw7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        const uint4 xv = __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1) + 1);
        acc_g[m] = dot8_f32_u4(gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7, xv, acc_g[m]);
        acc_u[m] = dot8_f32_u4(uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7, xv, acc_u[m]);
      }
    } else {
      decode4_f32_p11b(vg.x, g0, b3g & 0xFu, lut, gw0, gw1, gw2, gw3);
      decode4_f32_p11b(vg.y, g1, (b3g >> 4) & 0xFu, lut, gw4, gw5, gw6, gw7);
      decode4_f32_p11b(vu.x, u0, b3u & 0xFu, lut, uw0, uw1, uw2, uw3);
      decode4_f32_p11b(vu.y, u1, (b3u >> 4) & 0xFu, lut, uw4, uw5, uw6, uw7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        const uint4 xv = __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1));
        acc_g[m] = dot8_f32_u4(gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7, xv, acc_g[m]);
        acc_u[m] = dot8_f32_u4(uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7, xv, acc_u[m]);
      }
      decode4_f32_p11b(vg.z, g2, (b3g >> 8) & 0xFu, lut, gw0, gw1, gw2, gw3);
      decode4_f32_p11b(vg.w, g3, b3g >> 12, lut, gw4, gw5, gw6, gw7);
      decode4_f32_p11b(vu.z, u2, (b3u >> 8) & 0xFu, lut, uw0, uw1, uw2, uw3);
      decode4_f32_p11b(vu.w, u3, b3u >> 12, lut, uw4, uw5, uw6, uw7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        const uint4 xv = __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1) + 1);
        acc_g[m] = dot8_f32_u4(gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7, xv, acc_g[m]);
        acc_u[m] = dot8_f32_u4(uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7, xv, acc_u[m]);
      }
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
      step16_glu(q0,
                 gw0 & 0xFFFu, (gw0 >> 12) & 0xFFFu, (gw0 >> 24) | ((gw1 & 0xFu) << 8), (gw1 >> 4) & 0xFFFu, m0g,
                 uw0 & 0xFFFu, (uw0 >> 12) & 0xFFFu, (uw0 >> 24) | ((uw1 & 0xFu) << 8), (uw1 >> 4) & 0xFFFu, m0u);
    }
    if (kAligned1024 || t1 < n_tiles) {
      const int q1 = t1 * 32 + lane;
      if (kAligned1024 || q1 < n16) {
        const uint2 m1g = __ldg(mg + t1), m1u = __ldg(mu + t1);
        step16_glu(q1,
                   (gw1 >> 16) & 0xFFFu, (gw1 >> 28) | ((gw2 & 0xFFu) << 4), (gw2 >> 8) & 0xFFFu, gw2 >> 20, m1g,
                   (uw1 >> 16) & 0xFFFu, (uw1 >> 28) | ((uw2 & 0xFFu) << 4), (uw2 >> 8) & 0xFFFu, uw2 >> 20, m1u);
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
      const float act = p11b_glu_act<kGeGlu>(g);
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


template <int M_BATCH, bool kAligned1024>
__global__ void __launch_bounds__(128, M_BATCH <= 4 ? 8 : 4)
k_gemv_p11b_h16_split2_fp32(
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
    __half* __restrict__ y0,
    float* __restrict__ y1,
    int d0, int d1, int cols, int has_escapes) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  const int rows = d0 + d1;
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

  auto step16 = [&](int q, uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, uint2 meta) {
    const uint4 v4 = __ldcs(a16 + q);
    float w0, w1, w2, w3, w4, w5, w6, w7;
    if (__builtin_expect(meta.x == 0u, 1)) {
      decode4_f32_p11b_nob3(v4.x, g0, lut, w0, w1, w2, w3);
      decode4_f32_p11b_nob3(v4.y, g1, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = dot8_f32_u4(w0, w1, w2, w3, w4, w5, w6, w7,
                             __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1)), acc[m]);
      }
      decode4_f32_p11b_nob3(v4.z, g2, lut, w0, w1, w2, w3);
      decode4_f32_p11b_nob3(v4.w, g3, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = dot8_f32_u4(w0, w1, w2, w3, w4, w5, w6, w7,
                             __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1) + 1), acc[m]);
      }
    } else {
      uint32_t b3 = ((meta.x >> lane) & 1u)
          ? static_cast<uint32_t>(__ldg(b3_vals + meta.y + __popc(meta.x & lane_mask_lt))) : 0u;
      decode4_f32_p11b(v4.x, g0, b3 & 0xFu, lut, w0, w1, w2, w3);
      decode4_f32_p11b(v4.y, g1, (b3 >> 4) & 0xFu, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = dot8_f32_u4(w0, w1, w2, w3, w4, w5, w6, w7,
                             __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1)), acc[m]);
      }
      decode4_f32_p11b(v4.z, g2, (b3 >> 8) & 0xFu, lut, w0, w1, w2, w3);
      decode4_f32_p11b(v4.w, g3, b3 >> 12, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = dot8_f32_u4(w0, w1, w2, w3, w4, w5, w6, w7,
                             __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1) + 1), acc[m]);
      }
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
      step16(q0, u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
             (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, m0);
    }
    if (kAligned1024 || t1 < n_tiles) {
      const int q1 = t1 * 32 + lane;
      if (kAligned1024 || q1 < n16) {
        const uint2 m1 = __ldg(meta_row + t1);
        step16(q1, (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
               (u2 >> 8) & 0xFFFu, u2 >> 20, m1);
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
      if (r < d0) {
        y0[static_cast<size_t>(m) * d0 + r] = __float2half_rn(a);
      } else {
        y1[static_cast<size_t>(m) * d1 + (r - d0)] = a;
      }
    }
  }
}

inline void launch_p11b_gemv_split2_fp32(
    const uint8_t* sm, const uint32_t* ex3_w, const uint2* tile_meta3,
    const uint16_t* b3_vals, const uint8_t* lut,
    const int32_t* rowptr, const int32_t* ecol, const float* eval,
    const __half* bias, const __half* x, __half* y0, float* y1,
    int total_m, int d0, int d1, int cols, int has_esc, cudaStream_t stream) {
  const int rows = d0 + d1;
  dim3 grid((rows + 3) / 4);
  dim3 block(128);
  const bool aligned = ((cols & 1023) == 0);
  int m_off = 0;
  while (m_off < total_m) {
    const int step = (total_m - m_off >= 8) ? 8 : (total_m - m_off);
    const __half* xm = x + static_cast<size_t>(m_off) * cols;
    __half* y0m = y0 + static_cast<size_t>(m_off) * d0;
    float* y1m = y1 + static_cast<size_t>(m_off) * d1;
    auto run = [&](auto mb_tag) {
      constexpr int M = decltype(mb_tag)::value;
      if (aligned) {
        k_gemv_p11b_h16_split2_fp32<M, true><<<grid, block, 0, stream>>>(
            sm, ex3_w, tile_meta3, b3_vals, lut, rowptr, ecol, eval, bias, xm, y0m, y1m, d0, d1, cols, has_esc);
      } else {
        k_gemv_p11b_h16_split2_fp32<M, false><<<grid, block, 0, stream>>>(
            sm, ex3_w, tile_meta3, b3_vals, lut, rowptr, ecol, eval, bias, xm, y0m, y1m, d0, d1, cols, has_esc);
      }
    };
    switch (step) {
      case 1: run(std::integral_constant<int, 1>{}); break;
      case 2: run(std::integral_constant<int, 2>{}); break;
      case 3: run(std::integral_constant<int, 3>{}); break;
      case 4: run(std::integral_constant<int, 4>{}); break;
      case 5: run(std::integral_constant<int, 5>{}); break;
      case 6: run(std::integral_constant<int, 6>{}); break;
      case 7: run(std::integral_constant<int, 7>{}); break;
      default: run(std::integral_constant<int, 8>{}); break;
    }
    m_off += step;
  }
}


template <int M_BATCH, bool kAligned1024>
__global__ void __launch_bounds__(128, M_BATCH <= 4 ? 8 : 4)
k_gemv_p11b_h16_split4(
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
    __half* __restrict__ y0, __half* __restrict__ y1,
    __half* __restrict__ y2, __half* __restrict__ y3,
    int d0, int d1, int d2, int d3, int cols, int has_escapes) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  const int rows = d0 + d1 + d2 + d3;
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

  auto step16 = [&](int q, uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, uint2 meta) {
    const uint4 v4 = __ldcs(a16 + q);
    float w0, w1, w2, w3, w4, w5, w6, w7;
    if (__builtin_expect(meta.x == 0u, 1)) {
      decode4_f32_p11b_nob3(v4.x, g0, lut, w0, w1, w2, w3);
      decode4_f32_p11b_nob3(v4.y, g1, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = dot8_f32_u4(w0, w1, w2, w3, w4, w5, w6, w7,
                             __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1)), acc[m]);
      }
      decode4_f32_p11b_nob3(v4.z, g2, lut, w0, w1, w2, w3);
      decode4_f32_p11b_nob3(v4.w, g3, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = dot8_f32_u4(w0, w1, w2, w3, w4, w5, w6, w7,
                             __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1) + 1), acc[m]);
      }
    } else {
      uint32_t b3 = ((meta.x >> lane) & 1u)
          ? static_cast<uint32_t>(__ldg(b3_vals + meta.y + __popc(meta.x & lane_mask_lt))) : 0u;
      decode4_f32_p11b(v4.x, g0, b3 & 0xFu, lut, w0, w1, w2, w3);
      decode4_f32_p11b(v4.y, g1, (b3 >> 4) & 0xFu, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = dot8_f32_u4(w0, w1, w2, w3, w4, w5, w6, w7,
                             __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1)), acc[m]);
      }
      decode4_f32_p11b(v4.z, g2, (b3 >> 8) & 0xFu, lut, w0, w1, w2, w3);
      decode4_f32_p11b(v4.w, g3, b3 >> 12, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = dot8_f32_u4(w0, w1, w2, w3, w4, w5, w6, w7,
                             __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1) + 1), acc[m]);
      }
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
      step16(q0, u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
             (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, m0);
    }
    if (kAligned1024 || t1 < n_tiles) {
      const int q1 = t1 * 32 + lane;
      if (kAligned1024 || q1 < n16) {
        const uint2 m1 = __ldg(meta_row + t1);
        step16(q1, (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
               (u2 >> 8) & 0xFFFu, u2 >> 20, m1);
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

  const int d01 = d0 + d1;
  const int d012 = d01 + d2;
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    float a = acc[m];
    for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
    if (lane == 0) {
      if (bias != nullptr) a += __half2float(__ldg(bias + r));
      const __half out_h = __float2half_rn(a);
      if (r < d0) y0[static_cast<size_t>(m) * d0 + r] = out_h;
      else if (r < d01) y1[static_cast<size_t>(m) * d1 + (r - d0)] = out_h;
      else if (r < d012) y2[static_cast<size_t>(m) * d2 + (r - d01)] = out_h;
      else y3[static_cast<size_t>(m) * d3 + (r - d012)] = out_h;
    }
  }
}

inline void launch_p11b_gemv_split4(
    const uint8_t* sm, const uint32_t* ex3_w, const uint2* tile_meta3,
    const uint16_t* b3_vals, const uint8_t* lut,
    const int32_t* rowptr, const int32_t* ecol, const float* eval,
    const __half* bias, const __half* x,
    __half* y0, __half* y1, __half* y2, __half* y3,
    int total_m, int d0, int d1, int d2, int d3, int cols, int has_esc, cudaStream_t stream) {
  dim3 grid((d0 + d1 + d2 + d3 + 3) / 4);
  dim3 block(128);
  const bool aligned = ((cols & 1023) == 0);
  int m_off = 0;
  while (m_off < total_m) {
    const int step = (total_m - m_off >= 8) ? 8 : (total_m - m_off);
    const __half* xm = x + static_cast<size_t>(m_off) * cols;
    __half* y0m = y0 + static_cast<size_t>(m_off) * d0;
    __half* y1m = y1 + static_cast<size_t>(m_off) * d1;
    __half* y2m = y2 + static_cast<size_t>(m_off) * d2;
    __half* y3m = y3 + static_cast<size_t>(m_off) * d3;
    auto run = [&](auto mb_tag) {
      constexpr int M = decltype(mb_tag)::value;
      if (aligned) {
        k_gemv_p11b_h16_split4<M, true><<<grid, block, 0, stream>>>(
            sm, ex3_w, tile_meta3, b3_vals, lut, rowptr, ecol, eval, bias, xm,
            y0m, y1m, y2m, y3m, d0, d1, d2, d3, cols, has_esc);
      } else {
        k_gemv_p11b_h16_split4<M, false><<<grid, block, 0, stream>>>(
            sm, ex3_w, tile_meta3, b3_vals, lut, rowptr, ecol, eval, bias, xm,
            y0m, y1m, y2m, y3m, d0, d1, d2, d3, cols, has_esc);
      }
    };
    switch (step) {
      case 1: run(std::integral_constant<int, 1>{}); break;
      case 2: run(std::integral_constant<int, 2>{}); break;
      case 3: run(std::integral_constant<int, 3>{}); break;
      case 4: run(std::integral_constant<int, 4>{}); break;
      case 5: run(std::integral_constant<int, 5>{}); break;
      case 6: run(std::integral_constant<int, 6>{}); break;
      case 7: run(std::integral_constant<int, 7>{}); break;
      default: run(std::integral_constant<int, 8>{}); break;
    }
    m_off += step;
  }
}

template <int M_BATCH, bool kAligned1024, bool kRelu2, bool kBeta>
__global__ void __launch_bounds__(128, M_BATCH <= 4 ? 8 : 4)
k_gemv_p11b_h16_epilogue(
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
    int rows, int cols, int a_stride, float param, int has_escapes) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  if (r >= rows) return;

  const P11BLut4 lut = load_lut4(exp_lut);
  const int n16 = cols >> 4;
  const int n_tiles = (n16 + 31) >> 5;
  const int n_pairs = (n_tiles + 1) >> 1;

  const uint4* a16 = reinterpret_cast<const uint4*>(sm + static_cast<size_t>(r) * cols);
  const uint32_t* e3_ptr = ex3_w + static_cast<size_t>(r) * n_pairs * 96 + lane;
  const uint2* meta_row = tile_meta3 + static_cast<size_t>(r) * n_tiles;
  const uint32_t lane_mask_lt = (1u << lane) - 1u;

  float acc[M_BATCH];
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

  auto load_x8 = [&](int m, int c8) -> uint4 {
    const __half* xp = x + static_cast<size_t>(m) * a_stride + (c8 << 3);
    if ((a_stride & 7) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
      return __ldg(reinterpret_cast<const uint4*>(xp));
    }
    uint4 out;
    auto* hp = reinterpret_cast<__half*>(&out);
#pragma unroll
    for (int i = 0; i < 8; ++i) hp[i] = __ldg(xp + i);
    return out;
  };

  auto step16 = [&](int q, uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, uint2 meta) {
    const uint4 v4 = __ldcs(a16 + q);
    float w0, w1, w2, w3, w4, w5, w6, w7;
    if (__builtin_expect(meta.x == 0u, 1)) {
      decode4_f32_p11b_nob3(v4.x, g0, lut, w0, w1, w2, w3);
      decode4_f32_p11b_nob3(v4.y, g1, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = dot8_f32_u4(w0, w1, w2, w3, w4, w5, w6, w7, load_x8(m, q << 1), acc[m]);
      }
      decode4_f32_p11b_nob3(v4.z, g2, lut, w0, w1, w2, w3);
      decode4_f32_p11b_nob3(v4.w, g3, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = dot8_f32_u4(w0, w1, w2, w3, w4, w5, w6, w7, load_x8(m, (q << 1) + 1), acc[m]);
      }
    } else {
      uint32_t b3 = ((meta.x >> lane) & 1u)
          ? static_cast<uint32_t>(__ldg(b3_vals + meta.y + __popc(meta.x & lane_mask_lt))) : 0u;
      decode4_f32_p11b(v4.x, g0, b3 & 0xFu, lut, w0, w1, w2, w3);
      decode4_f32_p11b(v4.y, g1, (b3 >> 4) & 0xFu, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = dot8_f32_u4(w0, w1, w2, w3, w4, w5, w6, w7, load_x8(m, q << 1), acc[m]);
      }
      decode4_f32_p11b(v4.z, g2, (b3 >> 8) & 0xFu, lut, w0, w1, w2, w3);
      decode4_f32_p11b(v4.w, g3, b3 >> 12, lut, w4, w5, w6, w7);
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = dot8_f32_u4(w0, w1, w2, w3, w4, w5, w6, w7, load_x8(m, (q << 1) + 1), acc[m]);
      }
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
      step16(q0, u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
             (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, m0);
    }
    if (kAligned1024 || t1 < n_tiles) {
      const int q1 = t1 * 32 + lane;
      if (kAligned1024 || q1 < n16) {
        const uint2 m1 = __ldg(meta_row + t1);
        step16(q1, (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
               (u2 >> 8) & 0xFFFu, u2 >> 20, m1);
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
        acc[m] = fmaf(ev, __half2float(__ldg(x + static_cast<size_t>(m) * a_stride + c)), acc[m]);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    float a = acc[m];
    for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
    if (lane == 0) {
      if (bias != nullptr) a += __half2float(__ldg(bias + r));
      if constexpr (kRelu2) {
        y[static_cast<size_t>(m) * rows + r] = p12_clamped_relu2_h16(a, param);
      } else {
        if constexpr (kBeta) {
          if (param != 0.0f) {
            a = fmaf(param, __half2float(y[static_cast<size_t>(m) * rows + r]), a);
          }
        }
        y[static_cast<size_t>(m) * rows + r] = __float2half_rn(a);
      }
    }
  }
}

template <bool kRelu2, bool kBeta>
inline void launch_p11b_gemv_epilogue(
    const uint8_t* sm, const uint32_t* ex3_w, const uint2* tile_meta3,
    const uint16_t* b3_vals, const uint8_t* lut,
    const int32_t* rowptr, const int32_t* ecol, const float* eval,
    const __half* bias, const __half* x, __half* y,
    int total_m, int rows, int cols, int a_stride, float param, int has_esc, cudaStream_t stream) {
  dim3 grid((rows + 3) / 4);
  dim3 block(128);
  const bool aligned = ((cols & 1023) == 0);
  int m_off = 0;
  while (m_off < total_m) {
    const int step = (total_m - m_off >= 8) ? 8 : (total_m - m_off);
    const __half* xm = x + static_cast<size_t>(m_off) * a_stride;
    __half* ym = y + static_cast<size_t>(m_off) * rows;
    auto run = [&](auto mb_tag) {
      constexpr int M = decltype(mb_tag)::value;
      if (aligned) {
        k_gemv_p11b_h16_epilogue<M, true, kRelu2, kBeta><<<grid, block, 0, stream>>>(
            sm, ex3_w, tile_meta3, b3_vals, lut, rowptr, ecol, eval, bias, xm, ym,
            rows, cols, a_stride, param, has_esc);
      } else {
        k_gemv_p11b_h16_epilogue<M, false, kRelu2, kBeta><<<grid, block, 0, stream>>>(
            sm, ex3_w, tile_meta3, b3_vals, lut, rowptr, ecol, eval, bias, xm, ym,
            rows, cols, a_stride, param, has_esc);
      }
    };
    switch (step) {
      case 1: run(std::integral_constant<int, 1>{}); break;
      case 2: run(std::integral_constant<int, 2>{}); break;
      case 3: run(std::integral_constant<int, 3>{}); break;
      case 4: run(std::integral_constant<int, 4>{}); break;
      case 5: run(std::integral_constant<int, 5>{}); break;
      case 6: run(std::integral_constant<int, 6>{}); break;
      case 7: run(std::integral_constant<int, 7>{}); break;
      default: run(std::integral_constant<int, 8>{}); break;
    }
    m_off += step;
  }
}

}  // namespace onecat::sm70::p11b_detail
