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
  const uint32_t m = ((b3_4 * 0x00204081u) & 0x01010101u) * 0xFFu;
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

__device__ __forceinline__ bool p11b_word_scaled6_fp16(uint32_t w) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t e = (w >> (i * 8)) & 0xFFu;
    if (e != 0u && (e < 107u || e > 136u)) return false;
  }
  return true;
}

__device__ __forceinline__ bool p11b_lut_all_scaled6_fp16(P11BLut4 lut) {
  return p11b_word_scaled6_fp16(lut.w0) && p11b_word_scaled6_fp16(lut.w1) &&
         p11b_word_scaled6_fp16(lut.w2) && p11b_word_scaled6_fp16(lut.w3);
}

__device__ __forceinline__ uint32_t p11b_word_to_scaled6_fp16(uint32_t w) {
  uint32_t out = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t e = (w >> (i * 8)) & 0xFFu;
    const uint32_t fe = (e == 0u) ? 0u : (e - 106u);
    out |= (fe << (i * 8));
  }
  return out;
}

__device__ __forceinline__ P11BLut4 p11b_lut_to_scaled6_fp16(P11BLut4 lut) {
  return P11BLut4{
      p11b_word_to_scaled6_fp16(lut.w0),
      p11b_word_to_scaled6_fp16(lut.w1),
      p11b_word_to_scaled6_fp16(lut.w2),
      p11b_word_to_scaled6_fp16(lut.w3)};
}

// Branchless zero-F2F 2^6-scaled direct-FP16 decode: maps BF16 exp [107..136] -> normal FP16 [1..30]
// and exp==0 -> 0 (requires mantissa==0 when exp==0, enforced by the p11b packer).
// Exact up to power-of-two factor 2^6 (undone once at reduction by * 0.015625f), guarded by warp-wide
// isfinite() check with automatic FP32 FMA retry on massive-activation FP16 overflow.
__device__ __forceinline__ void decode4_scaled6_fp16(
    uint32_t sm4, uint32_t u12, uint32_t b3_4, P11BLut4 lut_s6,
    __half2& h01, __half2& h23) {
  const uint32_t exp4 = lut_exp4_p11b(u12, b3_4, lut_s6);
  const uint32_t sm01 = __byte_perm(sm4, 0u, 0x4140u);
  const uint32_t ex01 = __byte_perm(exp4, 0u, 0x4140u);
  const uint32_t u01 = ((sm01 & 0x00800080u) << 8) | (ex01 << 10) | ((sm01 & 0x007F007Fu) << 3);
  const uint32_t sm23 = __byte_perm(sm4, 0u, 0x4342u);
  const uint32_t ex23 = __byte_perm(exp4, 0u, 0x4342u);
  const uint32_t u23 = ((sm23 & 0x00800080u) << 8) | (ex23 << 10) | ((sm23 & 0x007F007Fu) << 3);
  h01 = *reinterpret_cast<const __half2*>(&u01);
  h23 = *reinterpret_cast<const __half2*>(&u23);
}

__device__ __forceinline__ void decode4_scaled6_fp16_nob3(
    uint32_t sm4, uint32_t u12, P11BLut4 lut_s6,
    __half2& h01, __half2& h23) {
  const uint32_t exp4 = __byte_perm(lut_s6.w0, lut_s6.w1, u12_to_sel(u12));
  const uint32_t sm01 = __byte_perm(sm4, 0u, 0x4140u);
  const uint32_t ex01 = __byte_perm(exp4, 0u, 0x4140u);
  const uint32_t u01 = ((sm01 & 0x00800080u) << 8) | (ex01 << 10) | ((sm01 & 0x007F007Fu) << 3);
  const uint32_t sm23 = __byte_perm(sm4, 0u, 0x4342u);
  const uint32_t ex23 = __byte_perm(exp4, 0u, 0x4342u);
  const uint32_t u23 = ((sm23 & 0x00800080u) << 8) | (ex23 << 10) | ((sm23 & 0x007F007Fu) << 3);
  h01 = *reinterpret_cast<const __half2*>(&u01);
  h23 = *reinterpret_cast<const __half2*>(&u23);
}

__device__ __forceinline__ __half2 dot8_hfma2_s6_u4_init(
    __half2 h0, __half2 h1, __half2 h2, __half2 h3, uint4 xv) {
  const __half2* xh = reinterpret_cast<const __half2*>(&xv);
  __half2 p = __hmul2(h0, xh[0]);
  p = __hfma2(h1, xh[1], p);
  p = __hfma2(h2, xh[2], p);
  return __hfma2(h3, xh[3], p);
}

__device__ __forceinline__ float dot8_hfma2_s6_u4_finish(
    __half2 h0, __half2 h1, __half2 h2, __half2 h3, uint4 xv, __half2 p, float acc) {
  const __half2* xh = reinterpret_cast<const __half2*>(&xv);
  p = __hfma2(h0, xh[0], p);
  p = __hfma2(h1, xh[1], p);
  p = __hfma2(h2, xh[2], p);
  p = __hfma2(h3, xh[3], p);
  const float2 f = __half22float2(p);
  return acc + f.x + f.y;
}

__device__ __forceinline__ float dot8_hfma2_s6_u4(
    __half2 h0, __half2 h1, __half2 h2, __half2 h3, uint4 xv, float acc) {
  const __half2* xh = reinterpret_cast<const __half2*>(&xv);
  __half2 p = __hmul2(h0, xh[0]);
  p = __hfma2(h1, xh[1], p);
  p = __hfma2(h2, xh[2], p);
  p = __hfma2(h3, xh[3], p);
  const float2 f = __half22float2(p);
  return acc + f.x + f.y;
}

__device__ __forceinline__ bool p11b_word_all_normal_fp16(uint32_t w) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t e = (w >> (i * 8)) & 0xFFu;
    if (e < 113u || e > 142u) return false;
  }
  return true;
}

// Returns true iff the top-8 most-frequent BF16 exponents (used by the nob3 fast path) are normal FP16 [113, 142].
__device__ __forceinline__ bool p11b_lut_lo8_normal_fp16(P11BLut4 lut) {
  return p11b_word_all_normal_fp16(lut.w0) && p11b_word_all_normal_fp16(lut.w1);
}

// Returns true iff all 16 BF16 exponent bytes in `lut` lie in normal FP16 range [113, 142] (0x71..0x8E),
// where BF16 -> FP16 is bit-exact via pure integer shifts with zero F2F.F16.F32 instructions.
__device__ __forceinline__ bool p11b_lut_all_normal_fp16(P11BLut4 lut) {
  return p11b_lut_lo8_normal_fp16(lut) &&
         p11b_word_all_normal_fp16(lut.w2) && p11b_word_all_normal_fp16(lut.w3);
}

__device__ __forceinline__ P11BLut4 p11b_lut_to_fp16_exp(P11BLut4 lut) {
  lut.w0 -= 0x70707070u;
  lut.w1 -= 0x70707070u;
  lut.w2 -= 0x70707070u;
  lut.w3 -= 0x70707070u;
  return lut;
}

__device__ __forceinline__ void decode4_direct_fp16_nob3(
    uint32_t sm4, uint32_t u12, P11BLut4 fp16_lut, uint32_t& h01, uint32_t& h23) {
  const uint32_t x = (u12 & 0x03Fu) | ((u12 & 0xFC0u) << 2);
  const uint32_t sel = (x & 0x0707u) | ((x & 0x3838u) << 1);
  const uint32_t exp4 = __byte_perm(fp16_lut.w0, fp16_lut.w1, sel);
  const uint32_t sm01 = __byte_perm(sm4, 0u, 0x4140u);
  const uint32_t ex01 = __byte_perm(exp4, 0u, 0x4140u);
  h01 = ((sm01 & 0x00800080u) << 8) | (ex01 << 10) | ((sm01 & 0x007F007Fu) << 3);
  const uint32_t sm23 = __byte_perm(sm4, 0u, 0x4342u);
  const uint32_t ex23 = __byte_perm(exp4, 0u, 0x4342u);
  h23 = ((sm23 & 0x00800080u) << 8) | (ex23 << 10) | ((sm23 & 0x007F007Fu) << 3);
}

__device__ __forceinline__ uint32_t p11b_patch2_h16(
    uint32_t h01, uint32_t sm2, uint32_t g6, uint32_t b3_2, P11BLut4 lut_raw) {
  if (b3_2 & 1u) {
    const uint32_t sm0 = sm2 & 0xFFu;
    const uint32_t e0 = __byte_perm(lut_raw.w2, lut_raw.w3, g6 & 7u) & 0xFFu;
    const __half h0 = __float2half_rn(__uint_as_float(((sm0 & 0x80u) << 24) | (e0 << 23) | ((sm0 & 0x7Fu) << 16)));
    h01 = (h01 & 0xFFFF0000u) | static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h0));
  }
  if (b3_2 & 2u) {
    const uint32_t sm1 = (sm2 >> 8) & 0xFFu;
    const uint32_t e1 = __byte_perm(lut_raw.w2, lut_raw.w3, (g6 >> 3) & 7u) & 0xFFu;
    const __half h1 = __float2half_rn(__uint_as_float(((sm1 & 0x80u) << 24) | (e1 << 23) | ((sm1 & 0x7Fu) << 16)));
    h01 = (h01 & 0x0000FFFFu) | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h1)) << 16);
  }
  return h01;
}

// Divergence-free 16-element direct-FP16 decode: all 32 lanes run zero-F2F nob3 together,
// then only lanes with b3 != 0 patch the ~1-2 individual elements whose b3 bit is set.
__device__ __forceinline__ void p11b_decode16_direct_fp16(
    uint4 v4, uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, uint32_t b3,
    P11BLut4 lut_fp16, P11BLut4 lut_raw, uint4& out0, uint4& out1) {
  decode4_direct_fp16_nob3(v4.x, g0, lut_fp16, out0.x, out0.y);
  decode4_direct_fp16_nob3(v4.y, g1, lut_fp16, out0.z, out0.w);
  decode4_direct_fp16_nob3(v4.z, g2, lut_fp16, out1.x, out1.y);
  decode4_direct_fp16_nob3(v4.w, g3, lut_fp16, out1.z, out1.w);
  if (__builtin_expect(b3 != 0u, 0)) {
    if (b3 & 0x0003u) out0.x = p11b_patch2_h16(out0.x, v4.x & 0xFFFFu, g0 & 0x3Fu, b3 & 3u, lut_raw);
    if (b3 & 0x000Cu) out0.y = p11b_patch2_h16(out0.y, v4.x >> 16, (g0 >> 6) & 0x3Fu, (b3 >> 2) & 3u, lut_raw);
    if (b3 & 0x0030u) out0.z = p11b_patch2_h16(out0.z, v4.y & 0xFFFFu, g1 & 0x3Fu, (b3 >> 4) & 3u, lut_raw);
    if (b3 & 0x00C0u) out0.w = p11b_patch2_h16(out0.w, v4.y >> 16, (g1 >> 6) & 0x3Fu, (b3 >> 6) & 3u, lut_raw);
    if (b3 & 0x0300u) out1.x = p11b_patch2_h16(out1.x, v4.z & 0xFFFFu, g2 & 0x3Fu, (b3 >> 8) & 3u, lut_raw);
    if (b3 & 0x0C00u) out1.y = p11b_patch2_h16(out1.y, v4.z >> 16, (g2 >> 6) & 0x3Fu, (b3 >> 10) & 3u, lut_raw);
    if (b3 & 0x3000u) out1.z = p11b_patch2_h16(out1.z, v4.w & 0xFFFFu, g3 & 0x3Fu, (b3 >> 12) & 3u, lut_raw);
    if (b3 & 0xC000u) out1.w = p11b_patch2_h16(out1.w, v4.w >> 16, (g3 >> 6) & 0x3Fu, (b3 >> 14) & 3u, lut_raw);
  }
}

__device__ __forceinline__ bool p11b_word_all_normal_or_zero_fp16(uint32_t w) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t e = (w >> (i * 8)) & 0xFFu;
    if (e != 0u && (e < 113u || e > 142u)) return false;
  }
  return true;
}

__device__ __forceinline__ bool p11b_lut_all_normal_or_zero_fp16(P11BLut4 lut) {
  return p11b_word_all_normal_or_zero_fp16(lut.w0) &&
         p11b_word_all_normal_or_zero_fp16(lut.w1) &&
         p11b_word_all_normal_or_zero_fp16(lut.w2) &&
         p11b_word_all_normal_or_zero_fp16(lut.w3);
}

__device__ __forceinline__ P11BLut4 p11b_lut_to_fp16_exp_safe(P11BLut4 lut) {
  uint32_t ws[4] = {lut.w0, lut.w1, lut.w2, lut.w3};
#pragma unroll
  for (int wi = 0; wi < 4; ++wi) {
    uint32_t w = ws[wi], out = 0u;
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
      const uint32_t e = (w >> (bi * 8)) & 0xFFu;
      const uint32_t fe = (e == 0u) ? 0u : (e - 112u);
      out |= (fe << (bi * 8));
    }
    ws[wi] = out;
  }
  return {ws[0], ws[1], ws[2], ws[3]};
}

__device__ __forceinline__ void decode4_direct_fp16(
    uint32_t sm4, uint32_t u12, uint32_t b3_4, P11BLut4 fp16_lut, uint32_t& h01, uint32_t& h23) {
  const uint32_t x = (u12 & 0x03Fu) | ((u12 & 0xFC0u) << 2);
  const uint32_t sel = (x & 0x0707u) | ((x & 0x3838u) << 1);
  const uint32_t e_lo = __byte_perm(fp16_lut.w0, fp16_lut.w1, sel);
  const uint32_t e_hi = __byte_perm(fp16_lut.w2, fp16_lut.w3, sel);
  const uint32_t mask = (((b3_4 & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
  const uint32_t exp4 = (e_lo & ~mask) | (e_hi & mask);
  const uint32_t sm01 = __byte_perm(sm4, 0u, 0x4140u);
  const uint32_t ex01 = __byte_perm(exp4, 0u, 0x4140u);
  h01 = ((sm01 & 0x00800080u) << 8) | (ex01 << 10) | ((sm01 & 0x007F007Fu) << 3);
  const uint32_t sm23 = __byte_perm(sm4, 0u, 0x4342u);
  const uint32_t ex23 = __byte_perm(exp4, 0u, 0x4342u);
  h23 = ((sm23 & 0x00800080u) << 8) | (ex23 << 10) | ((sm23 & 0x007F007Fu) << 3);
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

template <int M_BATCH, bool kAligned1024>
__device__ __noinline__ void p11b_gemv_f32_cold(
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ ex3_w,
    const uint2* __restrict__ tile_meta3,
    const uint16_t* __restrict__ b3_vals,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int r, int lane, int rows, int cols, int has_escapes, P11BLut4 lut) {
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
    uint32_t b3 = 0u;
    if (meta.x != 0u && ((meta.x >> lane) & 1u)) {
      b3 = static_cast<uint32_t>(__ldg(b3_vals + meta.y + __popc(meta.x & lane_mask_lt)));
    }
    float w0, w1, w2, w3, w4, w5, w6, w7;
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
      step16(q0, u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
             (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, __ldg(meta_row + t0));
    }
    if (kAligned1024 || t1 < n_tiles) {
      const int q1 = t1 * 32 + lane;
      if (kAligned1024 || q1 < n16) {
        step16(q1, (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
               (u2 >> 8) & 0xFFFu, u2 >> 20, __ldg(meta_row + t1));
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

template <int M_BATCH, bool kAligned1024, bool Paired = false>
__global__ void __launch_bounds__(128, M_BATCH <= 2 ? 8 : (M_BATCH <= 5 ? 6 : 4))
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

  if constexpr (M_BATCH >= 2 && !Paired) {
    if (__builtin_expect(p11b_lut_all_scaled6_fp16(lut), 1)) {
      const P11BLut4 lut_s6 = p11b_lut_to_scaled6_fp16(lut);
      auto step16_s6 = [&](int q, uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, uint2 meta) {
        const uint4 v4 = __ldcs(a16 + q);
        uint32_t b3 = 0u;
        if (meta.x != 0u && ((meta.x >> lane) & 1u)) {
          b3 = static_cast<uint32_t>(__ldg(b3_vals + meta.y + __popc(meta.x & lane_mask_lt)));
        }
        __half2 h0, h1, h2, h3;
        decode4_scaled6_fp16(v4.x, g0, b3 & 0xFu, lut_s6, h0, h1);
        decode4_scaled6_fp16(v4.y, g1, (b3 >> 4) & 0xFu, lut_s6, h2, h3);
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
          acc[m] = dot8_hfma2_s6_u4(h0, h1, h2, h3,
                                    __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1)), acc[m]);
        }
        decode4_scaled6_fp16(v4.z, g2, (b3 >> 8) & 0xFu, lut_s6, h0, h1);
        decode4_scaled6_fp16(v4.w, g3, b3 >> 12, lut_s6, h2, h3);
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
          acc[m] = dot8_hfma2_s6_u4(h0, h1, h2, h3,
                                    __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1) + 1), acc[m]);
        }
      };
      const int full_pairs = kAligned1024 ? n_pairs : (n16 >> 6);
      for (int p = 0; p < full_pairs; ++p) {
        const int t0 = p << 1;
        const int t1 = t0 + 1;
        const uint32_t u0 = __ldcs(e3_ptr);
        const uint32_t u1 = __ldcs(e3_ptr + 32);
        const uint32_t u2 = __ldcs(e3_ptr + 64);
        e3_ptr += 96;
        const int q0 = t0 * 32 + lane;
        step16_s6(q0, u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
                  (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, __ldg(meta_row + t0));
        step16_s6(q0 + 32, (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
                  (u2 >> 8) & 0xFFFu, u2 >> 20, __ldg(meta_row + t1));
      }
      if constexpr (!kAligned1024) {
        if (full_pairs < n_pairs) {
          const int t0 = full_pairs << 1;
          const int t1 = t0 + 1;
          const uint32_t u0 = __ldcs(e3_ptr);
          const uint32_t u1 = __ldcs(e3_ptr + 32);
          const uint32_t u2 = __ldcs(e3_ptr + 64);
          const int q0 = t0 * 32 + lane;
          if (q0 < n16) {
            step16_s6(q0, u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
                      (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, __ldg(meta_row + t0));
          }
          if (t1 < n_tiles && (q0 + 32) < n16) {
            step16_s6(q0 + 32, (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
                      (u2 >> 8) & 0xFFFu, u2 >> 20, __ldg(meta_row + t1));
          }
        }
      }
      bool s6_overflow = false;
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) s6_overflow |= !isfinite(acc[m]);
      if (__builtin_expect(!__any_sync(0xffffffffu, s6_overflow), 1)) {
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) acc[m] *= 0.015625f;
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
        return;
      }
      // Massive activation overflowed FP16 partial sum: invoke cold __noinline__ FP32 FMA retry.
      p11b_gemv_f32_cold<M_BATCH, kAligned1024>(
          sm, ex3_w, tile_meta3, b3_vals, rowptr, ecol, eval, bias, x, y, r, lane, rows, cols, has_escapes, lut);
      return;
    }
    p11b_gemv_f32_cold<M_BATCH, kAligned1024>(
        sm, ex3_w, tile_meta3, b3_vals, rowptr, ecol, eval, bias, x, y, r, lane, rows, cols, has_escapes, lut);
    return;
  }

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

  auto run_full_pair = [&](int p) {
    const int t0 = p << 1;
    const int t1 = t0 + 1;
    const uint32_t u0 = __ldcs(e3_ptr);
    const uint32_t u1 = __ldcs(e3_ptr + 32);
    const uint32_t u2 = __ldcs(e3_ptr + 64);
    e3_ptr += 96;
    const int q0 = t0 * 32 + lane;
    const int q1 = q0 + 32;
    if constexpr (Paired) {
      const uint2 m0 = __ldg(meta_row + t0);
      const uint2 m1 = __ldg(meta_row + t1);
      const uint4 v0 = __ldcs(a16 + q0);
      const uint4 v1 = __ldcs(a16 + q1);
      const uint32_t b0 = ((m0.x >> lane) & 1u)
          ? __ldg(b3_vals + m0.y + __popc(m0.x & lane_mask_lt)) : 0u;
      const uint32_t b1 = ((m1.x >> lane) & 1u)
          ? __ldg(b3_vals + m1.y + __popc(m1.x & lane_mask_lt)) : 0u;
      step16(q0, v0, u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
             (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, m0, b0);
      step16(q1, v1, (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
             (u2 >> 8) & 0xFFFu, u2 >> 20, m1, b1);
    } else {
      const uint2 m0 = __ldg(meta_row + t0);
      step16(q0, __ldcs(a16 + q0),
             u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
             (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu,
             m0, 0u);
      const uint2 m1 = __ldg(meta_row + t1);
      step16(q1, __ldcs(a16 + q1),
             (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
             (u2 >> 8) & 0xFFFu, u2 >> 20,
             m1, 0u);
    }
  };

  if constexpr (kAligned1024) {
    for (int p = 0; p < n_pairs; ++p) {
      run_full_pair(p);
    }
  } else {
    const int full_pairs = n16 >> 6;
    for (int p = 0; p < full_pairs; ++p) {
      run_full_pair(p);
    }
    if (full_pairs < n_pairs) {
      const int p = full_pairs;
      const int t0 = p << 1;
      const int t1 = t0 + 1;
      const uint32_t u0 = __ldcs(e3_ptr);
      const uint32_t u1 = __ldcs(e3_ptr + 32);
      const uint32_t u2 = __ldcs(e3_ptr + 64);
      e3_ptr += 96;
      const int q0 = t0 * 32 + lane;
      const int q1 = q0 + 32;
      const bool valid0 = q0 < n16;
      const bool valid1 = (t1 < n_tiles) && (q1 < n16);
      if constexpr (Paired) {
        const uint2 m0 = __ldg(meta_row + t0);
        const uint2 m1 = (t1 < n_tiles) ? __ldg(meta_row + t1) : uint2{};
        const uint4 v0 = valid0 ? __ldcs(a16 + q0) : uint4{};
        const uint4 v1 = valid1 ? __ldcs(a16 + q1) : uint4{};
        const uint32_t b0 = (valid0 && ((m0.x >> lane) & 1u))
            ? __ldg(b3_vals + m0.y + __popc(m0.x & lane_mask_lt)) : 0u;
        const uint32_t b1 = (valid1 && ((m1.x >> lane) & 1u))
            ? __ldg(b3_vals + m1.y + __popc(m1.x & lane_mask_lt)) : 0u;
        if (valid0)
          step16(q0, v0, u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
                 (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, m0, b0);
        if (valid1)
          step16(q1, v1, (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
                 (u2 >> 8) & 0xFFFu, u2 >> 20, m1, b1);
      } else {
        if (valid0) {
          const uint2 m0 = __ldg(meta_row + t0);
          step16(q0, __ldcs(a16 + q0),
                 u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
                 (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu,
                 m0, 0u);
        }
        if (valid1) {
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

template <bool kAligned1024 = false>
static __global__ void __launch_bounds__(128, 8)
k_unpack_p11b_h16_range(
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ ex3_w,
    const uint2* __restrict__ tile_meta3,
    const uint16_t* __restrict__ b3_vals,
    const uint8_t* __restrict__ exp_lut,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    __half* __restrict__ out_h16,
    int r0, int rn, int cols) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r_loc = (blockIdx.x << 2) + warp_in_blk;
  if (r_loc >= rn) return;
  const int r = r0 + r_loc;

  const P11BLut4 lut_raw = load_lut4(exp_lut);
  const bool all_fp16 = p11b_lut_all_normal_or_zero_fp16(lut_raw);
  const bool lo8_fp16 = !all_fp16 && p11b_lut_lo8_normal_fp16(lut_raw);
  const P11BLut4 lut_fp16 = all_fp16 ? p11b_lut_to_fp16_exp_safe(lut_raw) : p11b_lut_to_fp16_exp(lut_raw);
  const bool use_stcs = (static_cast<size_t>(rn) * static_cast<size_t>(cols) * 2u) > (4u << 20);
  const int n16 = cols >> 4;
  const int n_tiles = (n16 + 31) >> 5;
  const int n_pairs = (n_tiles + 1) >> 1;

  const uint4* a16 = reinterpret_cast<const uint4*>(sm + static_cast<size_t>(r) * cols);
  uint4* o8 = reinterpret_cast<uint4*>(out_h16 + static_cast<size_t>(r_loc) * cols);
  const uint32_t* e3_ptr = ex3_w + static_cast<size_t>(r) * n_pairs * 96 + lane;
  const uint2* meta_row = tile_meta3 + static_cast<size_t>(r) * n_tiles;
  const uint32_t lane_mask_lt = (1u << lane) - 1u;

  auto emit16 = [&](int q, uint4 v4, uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, uint32_t b3) {
    uint4 out0, out1;
    if (__builtin_expect(all_fp16, 1)) {
      decode4_direct_fp16(v4.x, g0, b3, lut_fp16, out0.x, out0.y);
      decode4_direct_fp16(v4.y, g1, b3 >> 4, lut_fp16, out0.z, out0.w);
      decode4_direct_fp16(v4.z, g2, b3 >> 8, lut_fp16, out1.x, out1.y);
      decode4_direct_fp16(v4.w, g3, b3 >> 12, lut_fp16, out1.z, out1.w);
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
    if (use_stcs) {
      __stcs(o8 + q * 2, out0);
      __stcs(o8 + q * 2 + 1, out1);
    } else {
      o8[q * 2] = out0;
      o8[q * 2 + 1] = out1;
    }
  };

  const int full_pairs = kAligned1024 ? n_pairs : (n16 >> 6);
  for (int p = 0; p < full_pairs; ++p) {
    const int t0 = p << 1;
    const int t1 = t0 + 1;
    const uint32_t u0 = __ldcs(e3_ptr);
    const uint32_t u1 = __ldcs(e3_ptr + 32);
    const uint32_t u2 = __ldcs(e3_ptr + 64);
    e3_ptr += 96;

    const int q0 = t0 * 32 + lane;
    const int q1 = t1 * 32 + lane;
    const uint4 v0 = __ldcs(a16 + q0);
    const uint2 m0 = __ldg(meta_row + t0);
    const uint4 v1 = __ldcs(a16 + q1);
    const uint2 m1 = __ldg(meta_row + t1);
    const uint32_t b3_0 = (m0.x != 0u && ((m0.x >> lane) & 1u))
        ? static_cast<uint32_t>(__ldg(b3_vals + m0.y + __popc(m0.x & lane_mask_lt))) : 0u;
    const uint32_t b3_1 = (m1.x != 0u && ((m1.x >> lane) & 1u))
        ? static_cast<uint32_t>(__ldg(b3_vals + m1.y + __popc(m1.x & lane_mask_lt))) : 0u;
    emit16(q0, v0, u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
           (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, b3_0);
    emit16(q1, v1, (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
           (u2 >> 8) & 0xFFFu, u2 >> 20, b3_1);
  }
  if constexpr (!kAligned1024) {
    if (full_pairs < n_pairs) {
      const int t0 = full_pairs << 1;
      const int t1 = t0 + 1;
      const uint32_t u0 = __ldcs(e3_ptr);
      const uint32_t u1 = __ldcs(e3_ptr + 32);
      const uint32_t u2 = __ldcs(e3_ptr + 64);
      const int q0 = t0 * 32 + lane;
      const int q1 = t1 * 32 + lane;
      const bool act0 = (q0 < n16);
      const bool act1 = (t1 < n_tiles) && (q1 < n16);
      if (act0) {
        const uint4 v0 = __ldcs(a16 + q0);
        const uint2 m0 = __ldg(meta_row + t0);
        const uint32_t b3_0 = (m0.x != 0u && ((m0.x >> lane) & 1u))
            ? static_cast<uint32_t>(__ldg(b3_vals + m0.y + __popc(m0.x & lane_mask_lt))) : 0u;
        emit16(q0, v0, u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
               (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, b3_0);
      }
      if (act1) {
        const uint4 v1 = __ldcs(a16 + q1);
        const uint2 m1 = __ldg(meta_row + t1);
        const uint32_t b3_1 = (m1.x != 0u && ((m1.x >> lane) & 1u))
            ? static_cast<uint32_t>(__ldg(b3_vals + m1.y + __popc(m1.x & lane_mask_lt))) : 0u;
        emit16(q1, v1, (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
               (u2 >> 8) & 0xFFFu, u2 >> 20, b3_1);
      }
    }
  }

  // Fused 32-lane warp-parallel CSR escape overwrite: eliminates separate k_esc_p12_h16_range
  // launch overhead and 1-thread serial tail stalls (up to 429 us -> ~13 us).
  if (rowptr != nullptr) {
    const int s0 = __ldg(rowptr + r);
    const int s1 = __ldg(rowptr + r + 1);
    if (s0 < s1) {
      __threadfence_block();
      __syncwarp();
      __half* out_row = out_h16 + static_cast<size_t>(r_loc) * cols;
      for (int i = s0 + lane; i < s1; i += 32) {
        out_row[__ldg(ecol + i)] = __float2half_rn(__ldg(eval + i));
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
    constexpr bool kPaired = Paired || (M == 1);
    if (aligned) {
      k_gemv_p11b_h16<M, true, kPaired><<<grid, block, 0, stream>>>(
          sm, ex3_w, tile_meta3, b3_vals, lut, rowptr, ecol, eval, bias, x, y, rows, cols, has_esc);
    } else {
      k_gemv_p11b_h16<M, false, kPaired><<<grid, block, 0, stream>>>(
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
__device__ __noinline__ void p11b_glu_f32_cold(
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ ex3_w,
    const uint2* __restrict__ tile_meta3,
    const uint16_t* __restrict__ b3_vals,
    const int32_t* __restrict__ rowptr,
    const int32_t* __restrict__ ecol,
    const float* __restrict__ eval,
    const __half* __restrict__ bias,
    const __half* __restrict__ x,
    __half* __restrict__ out_mid,
    int r, int lane, int inter_local, int cols, int has_escapes, P11BLut4 lut) {
  const int r_u = r + inter_local;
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

  float acc_g[M_BATCH], acc_u[M_BATCH];
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

  auto step16 = [&](int q,
                    uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, uint2 metag,
                    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, uint2 metau) {
    const uint4 vg = __ldcs(ag + q);
    const uint4 vu = __ldcs(au + q);
    uint32_t b3g = (metag.x != 0u && ((metag.x >> lane) & 1u))
        ? static_cast<uint32_t>(__ldg(b3_vals + metag.y + __popc(metag.x & lane_mask_lt))) : 0u;
    uint32_t b3u = (metau.x != 0u && ((metau.x >> lane) & 1u))
        ? static_cast<uint32_t>(__ldg(b3_vals + metau.y + __popc(metau.x & lane_mask_lt))) : 0u;
    float gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7;
    float uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7;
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
  };

  for (int p = 0; p < n_pairs; ++p) {
    const int t0 = p << 1;
    const int t1 = t0 + 1;
    const uint32_t gw0 = __ldcs(eg3), gw1 = __ldcs(eg3 + 32), gw2 = __ldcs(eg3 + 64);
    const uint32_t uw0 = __ldcs(eu3), uw1 = __ldcs(eu3 + 32), uw2 = __ldcs(eu3 + 64);
    eg3 += 96; eu3 += 96;
    const int q0 = t0 * 32 + lane;
    if (kAligned1024 || q0 < n16) {
      step16(q0,
             gw0 & 0xFFFu, (gw0 >> 12) & 0xFFFu, (gw0 >> 24) | ((gw1 & 0xFu) << 8), (gw1 >> 4) & 0xFFFu, __ldg(mg + t0),
             uw0 & 0xFFFu, (uw0 >> 12) & 0xFFFu, (uw0 >> 24) | ((uw1 & 0xFu) << 8), (uw1 >> 4) & 0xFFFu, __ldg(mu + t0));
    }
    if (kAligned1024 || t1 < n_tiles) {
      const int q1 = t1 * 32 + lane;
      if (kAligned1024 || q1 < n16) {
        step16(q1,
               (gw1 >> 16) & 0xFFFu, (gw1 >> 28) | ((gw2 & 0xFFu) << 4), (gw2 >> 8) & 0xFFFu, gw2 >> 20, __ldg(mg + t1),
               (uw1 >> 16) & 0xFFFu, (uw1 >> 28) | ((uw2 & 0xFFu) << 4), (uw2 >> 8) & 0xFFFu, uw2 >> 20, __ldg(mu + t1));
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

template <int M_BATCH, bool kAligned1024, bool kGeGlu>
__global__ void __launch_bounds__(128, M_BATCH <= 2 ? 8 : (M_BATCH <= 3 ? 6 : 4))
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

  if constexpr (M_BATCH >= 2) {
    if (__builtin_expect(p11b_lut_all_scaled6_fp16(lut), 1)) {
      const P11BLut4 lut_s6 = p11b_lut_to_scaled6_fp16(lut);
      auto step16_glu_s6 = [&](int q,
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
        __half2 gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3;
        decode4_scaled6_fp16(vg.x, g0, b3g & 0xFu, lut_s6, gh0, gh1);
        decode4_scaled6_fp16(vg.y, g1, (b3g >> 4) & 0xFu, lut_s6, gh2, gh3);
        decode4_scaled6_fp16(vu.x, u0, b3u & 0xFu, lut_s6, uh0, uh1);
        decode4_scaled6_fp16(vu.y, u1, (b3u >> 4) & 0xFu, lut_s6, uh2, uh3);
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
          const uint4 xv = __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1));
          acc_g[m] = dot8_hfma2_s6_u4(gh0, gh1, gh2, gh3, xv, acc_g[m]);
          acc_u[m] = dot8_hfma2_s6_u4(uh0, uh1, uh2, uh3, xv, acc_u[m]);
        }
        decode4_scaled6_fp16(vg.z, g2, (b3g >> 8) & 0xFu, lut_s6, gh0, gh1);
        decode4_scaled6_fp16(vg.w, g3, b3g >> 12, lut_s6, gh2, gh3);
        decode4_scaled6_fp16(vu.z, u2, (b3u >> 8) & 0xFu, lut_s6, uh0, uh1);
        decode4_scaled6_fp16(vu.w, u3, b3u >> 12, lut_s6, uh2, uh3);
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
          const uint4 xv = __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1) + 1);
          acc_g[m] = dot8_hfma2_s6_u4(gh0, gh1, gh2, gh3, xv, acc_g[m]);
          acc_u[m] = dot8_hfma2_s6_u4(uh0, uh1, uh2, uh3, xv, acc_u[m]);
        }
      };
      const int full_pairs = kAligned1024 ? n_pairs : (n16 >> 6);
      for (int p = 0; p < full_pairs; ++p) {
        const int t0 = p << 1;
        const int t1 = t0 + 1;
        const uint32_t gw0 = __ldcs(eg3), gw1 = __ldcs(eg3 + 32), gw2 = __ldcs(eg3 + 64);
        const uint32_t uw0 = __ldcs(eu3), uw1 = __ldcs(eu3 + 32), uw2 = __ldcs(eu3 + 64);
        eg3 += 96; eu3 += 96;
        const int q0 = t0 * 32 + lane;
        step16_glu_s6(q0,
                      gw0 & 0xFFFu, (gw0 >> 12) & 0xFFFu, (gw0 >> 24) | ((gw1 & 0xFu) << 8), (gw1 >> 4) & 0xFFFu, __ldg(mg + t0),
                      uw0 & 0xFFFu, (uw0 >> 12) & 0xFFFu, (uw0 >> 24) | ((uw1 & 0xFu) << 8), (uw1 >> 4) & 0xFFFu, __ldg(mu + t0));
        step16_glu_s6(q0 + 32,
                      (gw1 >> 16) & 0xFFFu, (gw1 >> 28) | ((gw2 & 0xFFu) << 4), (gw2 >> 8) & 0xFFFu, gw2 >> 20, __ldg(mg + t1),
                      (uw1 >> 16) & 0xFFFu, (uw1 >> 28) | ((uw2 & 0xFFu) << 4), (uw2 >> 8) & 0xFFFu, uw2 >> 20, __ldg(mu + t1));
      }
      if constexpr (!kAligned1024) {
        if (full_pairs < n_pairs) {
          const int t0 = full_pairs << 1;
          const int t1 = t0 + 1;
          const uint32_t gw0 = __ldcs(eg3), gw1 = __ldcs(eg3 + 32), gw2 = __ldcs(eg3 + 64);
          const uint32_t uw0 = __ldcs(eu3), uw1 = __ldcs(eu3 + 32), uw2 = __ldcs(eu3 + 64);
          const int q0 = t0 * 32 + lane;
          if (q0 < n16) {
            step16_glu_s6(q0,
                          gw0 & 0xFFFu, (gw0 >> 12) & 0xFFFu, (gw0 >> 24) | ((gw1 & 0xFu) << 8), (gw1 >> 4) & 0xFFFu, __ldg(mg + t0),
                          uw0 & 0xFFFu, (uw0 >> 12) & 0xFFFu, (uw0 >> 24) | ((uw1 & 0xFu) << 8), (uw1 >> 4) & 0xFFFu, __ldg(mu + t0));
          }
          if (t1 < n_tiles && (q0 + 32) < n16) {
            step16_glu_s6(q0 + 32,
                          (gw1 >> 16) & 0xFFFu, (gw1 >> 28) | ((gw2 & 0xFFu) << 4), (gw2 >> 8) & 0xFFFu, gw2 >> 20, __ldg(mg + t1),
                          (uw1 >> 16) & 0xFFFu, (uw1 >> 28) | ((uw2 & 0xFFu) << 4), (uw2 >> 8) & 0xFFFu, uw2 >> 20, __ldg(mu + t1));
          }
        }
      }
      bool s6_overflow = false;
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) s6_overflow |= (!isfinite(acc_g[m]) || !isfinite(acc_u[m]));
      if (__builtin_expect(!__any_sync(0xffffffffu, s6_overflow), 1)) {
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) { acc_g[m] *= 0.015625f; acc_u[m] *= 0.015625f; }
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
        return;
      }
      // Massive activation overflowed FP16 partial sum: invoke cold __noinline__ FP32 FMA retry.
      p11b_glu_f32_cold<M_BATCH, kAligned1024, kGeGlu>(
          sm, ex3_w, tile_meta3, b3_vals, rowptr, ecol, eval, bias, x, out_mid, r, lane, inter_local, cols, has_escapes, lut);
      return;
    }
    p11b_glu_f32_cold<M_BATCH, kAligned1024, kGeGlu>(
        sm, ex3_w, tile_meta3, b3_vals, rowptr, ecol, eval, bias, x, out_mid, r, lane, inter_local, cols, has_escapes, lut);
    return;
  }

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

  bool used_s6 = false;
  if constexpr (M_BATCH >= 2) {
    if (__builtin_expect(p11b_lut_all_scaled6_fp16(lut), 1)) {
      used_s6 = true;
      const P11BLut4 lut_s6 = p11b_lut_to_scaled6_fp16(lut);
      auto step16_s6 = [&](int q, uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, uint2 meta) {
        const uint4 v4 = __ldcs(a16 + q);
        uint32_t b3 = 0u;
        if (meta.x != 0u && ((meta.x >> lane) & 1u)) {
          b3 = static_cast<uint32_t>(__ldg(b3_vals + meta.y + __popc(meta.x & lane_mask_lt)));
        }
        __half2 h0, h1, h2, h3;
        decode4_scaled6_fp16(v4.x, g0, b3 & 0xFu, lut_s6, h0, h1);
        decode4_scaled6_fp16(v4.y, g1, (b3 >> 4) & 0xFu, lut_s6, h2, h3);
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
          acc[m] = dot8_hfma2_s6_u4(h0, h1, h2, h3,
                                    __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1)), acc[m]);
        }
        decode4_scaled6_fp16(v4.z, g2, (b3 >> 8) & 0xFu, lut_s6, h0, h1);
        decode4_scaled6_fp16(v4.w, g3, b3 >> 12, lut_s6, h2, h3);
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
          acc[m] = dot8_hfma2_s6_u4(h0, h1, h2, h3,
                                    __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1) + 1), acc[m]);
        }
      };
      const int full_pairs = kAligned1024 ? n_pairs : (n16 >> 6);
      for (int p = 0; p < full_pairs; ++p) {
        const int t0 = p << 1;
        const int t1 = t0 + 1;
        const uint32_t u0 = __ldcs(e3_ptr);
        const uint32_t u1 = __ldcs(e3_ptr + 32);
        const uint32_t u2 = __ldcs(e3_ptr + 64);
        e3_ptr += 96;
        const int q0 = t0 * 32 + lane;
        step16_s6(q0, u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
                  (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, __ldg(meta_row + t0));
        step16_s6(q0 + 32, (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
                  (u2 >> 8) & 0xFFFu, u2 >> 20, __ldg(meta_row + t1));
      }
      if constexpr (!kAligned1024) {
        if (full_pairs < n_pairs) {
          const int t0 = full_pairs << 1;
          const int t1 = t0 + 1;
          const uint32_t u0 = __ldcs(e3_ptr);
          const uint32_t u1 = __ldcs(e3_ptr + 32);
          const uint32_t u2 = __ldcs(e3_ptr + 64);
          const int q0 = t0 * 32 + lane;
          if (q0 < n16) {
            step16_s6(q0, u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
                      (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, __ldg(meta_row + t0));
          }
          if (t1 < n_tiles && (q0 + 32) < n16) {
            step16_s6(q0 + 32, (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
                      (u2 >> 8) & 0xFFFu, u2 >> 20, __ldg(meta_row + t1));
          }
        }
      }
      bool s6_overflow = false;
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) s6_overflow |= !isfinite(acc[m]);
      if (__builtin_expect(__any_sync(0xffffffffu, s6_overflow), 0)) {
        used_s6 = false;
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;
        e3_ptr = ex3_w + static_cast<size_t>(r) * n_pairs * 96 + lane;
      } else {
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) acc[m] *= 0.015625f;
      }
    }
  }

  if (!used_s6) {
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
__global__ void __launch_bounds__(128, M_BATCH <= 2 ? 8 : (M_BATCH <= 5 ? 6 : 4))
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
    __half* __restrict__ y2, __half* __restrict__ y3, __half* __restrict__ y4,
    int d0, int d1, int d2, int d3, int d4, int cols, int has_escapes) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = (blockIdx.x << 2) + warp_in_blk;
  const int rows = d0 + d1 + d2 + d3 + d4;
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

  bool used_s6 = false;
  if constexpr (M_BATCH >= 2) {
    if (__builtin_expect(p11b_lut_all_scaled6_fp16(lut), 1)) {
      used_s6 = true;
      const P11BLut4 lut_s6 = p11b_lut_to_scaled6_fp16(lut);
      auto step16_s6 = [&](int q, uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, uint2 meta) {
        const uint4 v4 = __ldcs(a16 + q);
        uint32_t b3 = 0u;
        if (meta.x != 0u && ((meta.x >> lane) & 1u)) {
          b3 = static_cast<uint32_t>(__ldg(b3_vals + meta.y + __popc(meta.x & lane_mask_lt)));
        }
        __half2 h0, h1, h2, h3;
        decode4_scaled6_fp16(v4.x, g0, b3 & 0xFu, lut_s6, h0, h1);
        decode4_scaled6_fp16(v4.y, g1, (b3 >> 4) & 0xFu, lut_s6, h2, h3);
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
          acc[m] = dot8_hfma2_s6_u4(h0, h1, h2, h3,
                                    __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1)), acc[m]);
        }
        decode4_scaled6_fp16(v4.z, g2, (b3 >> 8) & 0xFu, lut_s6, h0, h1);
        decode4_scaled6_fp16(v4.w, g3, b3 >> 12, lut_s6, h2, h3);
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
          acc[m] = dot8_hfma2_s6_u4(h0, h1, h2, h3,
                                    __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1) + 1), acc[m]);
        }
      };
      const int full_pairs = kAligned1024 ? n_pairs : (n16 >> 6);
      for (int p = 0; p < full_pairs; ++p) {
        const int t0 = p << 1;
        const int t1 = t0 + 1;
        const uint32_t u0 = __ldcs(e3_ptr);
        const uint32_t u1 = __ldcs(e3_ptr + 32);
        const uint32_t u2 = __ldcs(e3_ptr + 64);
        e3_ptr += 96;
        const int q0 = t0 * 32 + lane;
        step16_s6(q0, u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
                  (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, __ldg(meta_row + t0));
        step16_s6(q0 + 32, (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
                  (u2 >> 8) & 0xFFFu, u2 >> 20, __ldg(meta_row + t1));
      }
      if constexpr (!kAligned1024) {
        if (full_pairs < n_pairs) {
          const int t0 = full_pairs << 1;
          const int t1 = t0 + 1;
          const uint32_t u0 = __ldcs(e3_ptr);
          const uint32_t u1 = __ldcs(e3_ptr + 32);
          const uint32_t u2 = __ldcs(e3_ptr + 64);
          const int q0 = t0 * 32 + lane;
          if (q0 < n16) {
            step16_s6(q0, u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
                      (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, __ldg(meta_row + t0));
          }
          if (t1 < n_tiles && (q0 + 32) < n16) {
            step16_s6(q0 + 32, (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
                      (u2 >> 8) & 0xFFFu, u2 >> 20, __ldg(meta_row + t1));
          }
        }
      }
      bool s6_overflow = false;
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) s6_overflow |= !isfinite(acc[m]);
      if (__builtin_expect(__any_sync(0xffffffffu, s6_overflow), 0)) {
        used_s6 = false;
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;
        e3_ptr = ex3_w + static_cast<size_t>(r) * n_pairs * 96 + lane;
      } else {
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) acc[m] *= 0.015625f;
      }
    }
  }

  if (!used_s6) {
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
      const int d0123 = d012 + d3;
      if (r < d0) y0[static_cast<size_t>(m) * d0 + r] = out_h;
      else if (r < d01) y1[static_cast<size_t>(m) * d1 + (r - d0)] = out_h;
      else if (r < d012) y2[static_cast<size_t>(m) * d2 + (r - d01)] = out_h;
      else if (r < d0123) y3[static_cast<size_t>(m) * d3 + (r - d012)] = out_h;
      else y4[static_cast<size_t>(m) * d4 + (r - d0123)] = out_h;
    }
  }
}

inline void launch_p11b_gemv_split5(
    const uint8_t* sm, const uint32_t* ex3_w, const uint2* tile_meta3,
    const uint16_t* b3_vals, const uint8_t* lut,
    const int32_t* rowptr, const int32_t* ecol, const float* eval,
    const __half* bias, const __half* x,
    __half* y0, __half* y1, __half* y2, __half* y3, __half* y4,
    int total_m, int d0, int d1, int d2, int d3, int d4, int cols, int has_esc, cudaStream_t stream) {
  dim3 grid((d0 + d1 + d2 + d3 + d4 + 3) / 4);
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
    __half* y4m = y4 + static_cast<size_t>(m_off) * d4;
    auto run = [&](auto mb_tag) {
      constexpr int M = decltype(mb_tag)::value;
      if (aligned) {
        k_gemv_p11b_h16_split4<M, true><<<grid, block, 0, stream>>>(
            sm, ex3_w, tile_meta3, b3_vals, lut, rowptr, ecol, eval, bias, xm,
            y0m, y1m, y2m, y3m, y4m, d0, d1, d2, d3, d4, cols, has_esc);
      } else {
        k_gemv_p11b_h16_split4<M, false><<<grid, block, 0, stream>>>(
            sm, ex3_w, tile_meta3, b3_vals, lut, rowptr, ecol, eval, bias, xm,
            y0m, y1m, y2m, y3m, y4m, d0, d1, d2, d3, d4, cols, has_esc);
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

inline void launch_p11b_gemv_split4(
    const uint8_t* sm, const uint32_t* ex3_w, const uint2* tile_meta3,
    const uint16_t* b3_vals, const uint8_t* lut,
    const int32_t* rowptr, const int32_t* ecol, const float* eval,
    const __half* bias, const __half* x,
    __half* y0, __half* y1, __half* y2, __half* y3,
    int total_m, int d0, int d1, int d2, int d3, int cols, int has_esc, cudaStream_t stream) {
  launch_p11b_gemv_split5(
      sm, ex3_w, tile_meta3, b3_vals, lut, rowptr, ecol, eval, bias, x,
      y0, y1, y2, y3, nullptr, total_m, d0, d1, d2, d3, 0, cols, has_esc, stream);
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

  bool used_s6 = false;
  if constexpr (M_BATCH >= 2) {
    if (__builtin_expect(p11b_lut_all_scaled6_fp16(lut), 1)) {
      used_s6 = true;
      const P11BLut4 lut_s6 = p11b_lut_to_scaled6_fp16(lut);
      auto step16_s6 = [&](int q, uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, uint2 meta) {
        const uint4 v4 = __ldcs(a16 + q);
        uint32_t b3 = 0u;
        if (meta.x != 0u && ((meta.x >> lane) & 1u)) {
          b3 = static_cast<uint32_t>(__ldg(b3_vals + meta.y + __popc(meta.x & lane_mask_lt)));
        }
        __half2 h0, h1, h2, h3;
        decode4_scaled6_fp16(v4.x, g0, b3 & 0xFu, lut_s6, h0, h1);
        decode4_scaled6_fp16(v4.y, g1, (b3 >> 4) & 0xFu, lut_s6, h2, h3);
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
          acc[m] = dot8_hfma2_s6_u4(h0, h1, h2, h3, load_x8(m, q << 1), acc[m]);
        }
        decode4_scaled6_fp16(v4.z, g2, (b3 >> 8) & 0xFu, lut_s6, h0, h1);
        decode4_scaled6_fp16(v4.w, g3, b3 >> 12, lut_s6, h2, h3);
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
          acc[m] = dot8_hfma2_s6_u4(h0, h1, h2, h3, load_x8(m, (q << 1) + 1), acc[m]);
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
          step16_s6(q0, u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
                    (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, __ldg(meta_row + t0));
        }
        if (kAligned1024 || t1 < n_tiles) {
          const int q1 = t1 * 32 + lane;
          if (kAligned1024 || q1 < n16) {
            step16_s6(q1, (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
                      (u2 >> 8) & 0xFFFu, u2 >> 20, __ldg(meta_row + t1));
          }
        }
      }
      bool s6_overflow = false;
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) s6_overflow |= !isfinite(acc[m]);
      if (__builtin_expect(__any_sync(0xffffffffu, s6_overflow), 0)) {
        used_s6 = false;
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;
        e3_ptr = ex3_w + static_cast<size_t>(r) * n_pairs * 96 + lane;
      } else {
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) acc[m] *= 0.015625f;
      }
    }
  }

  if (!used_s6) {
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

template <int M_BATCH>
__device__ __noinline__ void p11b_fp16_tail_gemv(
    const __half* __restrict__ tail_w,
    const __half* __restrict__ x,
    __half* __restrict__ tail_y,
    int tr, int lane, int tail_n, int cols) {
  if (tr >= tail_n) return;
  const int n8 = cols >> 3;
  const uint4* w8 = reinterpret_cast<const uint4*>(tail_w + static_cast<size_t>(tr) * cols);
  const uint4* x8_base = reinterpret_cast<const uint4*>(x);
  float acc[M_BATCH];
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;
  for (int q = lane; q < n8; q += 32) {
    const uint4 wv = __ldcs(w8 + q);
    const __half2* wh = reinterpret_cast<const __half2*>(&wv);
    const float2 w0 = __half22float2(wh[0]);
    const float2 w1 = __half22float2(wh[1]);
    const float2 w2 = __half22float2(wh[2]);
    const float2 w3 = __half22float2(wh[3]);
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
      acc[m] = dot8_f32_u4(w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y,
                           __ldg(x8_base + static_cast<size_t>(m) * n8 + q), acc[m]);
    }
  }
#pragma unroll
  for (int m = 0; m < M_BATCH; ++m) {
    float a = acc[m];
    for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
    if (lane == 0) {
      tail_y[static_cast<size_t>(m) * tail_n + tr] = __float2half_rn(a);
    }
  }
}

template <int M_BATCH, bool kAligned1024>
__global__ void __launch_bounds__(128, M_BATCH <= 2 ? 8 : (M_BATCH <= 5 ? 6 : 4))
k_gemv_p11b_h16_fp16_tail(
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
    const __half* __restrict__ tail_w,
    __half* __restrict__ tail_y,
    int rows, int tail_n, int cols, int has_escapes) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int p11b_blocks = (rows + 3) >> 2;
  if (static_cast<int>(blockIdx.x) >= p11b_blocks) {
    const int tr = ((static_cast<int>(blockIdx.x) - p11b_blocks) << 2) + warp_in_blk;
    p11b_fp16_tail_gemv<M_BATCH>(tail_w, x, tail_y, tr, lane, tail_n, cols);
    return;
  }
  const int r = (static_cast<int>(blockIdx.x) << 2) + warp_in_blk;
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

  if constexpr (M_BATCH >= 2) {
    if (__builtin_expect(p11b_lut_all_scaled6_fp16(lut), 1)) {
      const P11BLut4 lut_s6 = p11b_lut_to_scaled6_fp16(lut);
      auto step16_s6 = [&](int q, uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3, uint2 meta) {
        const uint4 v4 = __ldcs(a16 + q);
        uint32_t b3 = 0u;
        if (meta.x != 0u && ((meta.x >> lane) & 1u)) {
          b3 = static_cast<uint32_t>(__ldg(b3_vals + meta.y + __popc(meta.x & lane_mask_lt)));
        }
        __half2 h0, h1, h2, h3;
        decode4_scaled6_fp16(v4.x, g0, b3 & 0xFu, lut_s6, h0, h1);
        decode4_scaled6_fp16(v4.y, g1, (b3 >> 4) & 0xFu, lut_s6, h2, h3);
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
          acc[m] = dot8_hfma2_s6_u4(h0, h1, h2, h3,
                                    __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1)), acc[m]);
        }
        decode4_scaled6_fp16(v4.z, g2, (b3 >> 8) & 0xFu, lut_s6, h0, h1);
        decode4_scaled6_fp16(v4.w, g3, b3 >> 12, lut_s6, h2, h3);
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
          acc[m] = dot8_hfma2_s6_u4(h0, h1, h2, h3,
                                    __ldg(x8_base + static_cast<size_t>(m) * n8 + (q << 1) + 1), acc[m]);
        }
      };
      const int full_pairs = kAligned1024 ? n_pairs : (n16 >> 6);
      for (int p = 0; p < full_pairs; ++p) {
        const int t0 = p << 1;
        const int t1 = t0 + 1;
        const uint32_t u0 = __ldcs(e3_ptr);
        const uint32_t u1 = __ldcs(e3_ptr + 32);
        const uint32_t u2 = __ldcs(e3_ptr + 64);
        e3_ptr += 96;
        const int q0 = t0 * 32 + lane;
        step16_s6(q0, u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
                  (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, __ldg(meta_row + t0));
        step16_s6(q0 + 32, (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
                  (u2 >> 8) & 0xFFFu, u2 >> 20, __ldg(meta_row + t1));
      }
      if constexpr (!kAligned1024) {
        if (full_pairs < n_pairs) {
          const int t0 = full_pairs << 1;
          const int t1 = t0 + 1;
          const uint32_t u0 = __ldcs(e3_ptr);
          const uint32_t u1 = __ldcs(e3_ptr + 32);
          const uint32_t u2 = __ldcs(e3_ptr + 64);
          const int q0 = t0 * 32 + lane;
          if (q0 < n16) {
            step16_s6(q0, u0 & 0xFFFu, (u0 >> 12) & 0xFFFu,
                      (u0 >> 24) | ((u1 & 0xFu) << 8), (u1 >> 4) & 0xFFFu, __ldg(meta_row + t0));
          }
          if (t1 < n_tiles && (q0 + 32) < n16) {
            step16_s6(q0 + 32, (u1 >> 16) & 0xFFFu, (u1 >> 28) | ((u2 & 0xFFu) << 4),
                      (u2 >> 8) & 0xFFFu, u2 >> 20, __ldg(meta_row + t1));
          }
        }
      }
      bool s6_overflow = false;
#pragma unroll
      for (int m = 0; m < M_BATCH; ++m) s6_overflow |= !isfinite(acc[m]);
      if (__builtin_expect(!__any_sync(0xffffffffu, s6_overflow), 1)) {
#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) acc[m] *= 0.015625f;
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
        return;
      }
      p11b_gemv_f32_cold<M_BATCH, kAligned1024>(
          sm, ex3_w, tile_meta3, b3_vals, rowptr, ecol, eval, bias, x, y, r, lane, rows, cols, has_escapes, lut);
      return;
    }
    p11b_gemv_f32_cold<M_BATCH, kAligned1024>(
        sm, ex3_w, tile_meta3, b3_vals, rowptr, ecol, eval, bias, x, y, r, lane, rows, cols, has_escapes, lut);
    return;
  }

  // M_BATCH == 1: pipelined paired FP32 path
  p11b_gemv_f32_cold<M_BATCH, kAligned1024>(
      sm, ex3_w, tile_meta3, b3_vals, rowptr, ecol, eval, bias, x, y, r, lane, rows, cols, has_escapes, lut);
}

inline void launch_p11b_gemv_fp16_tail(
    const uint8_t* sm, const uint32_t* ex3_w, const uint2* tile_meta3,
    const uint16_t* b3_vals, const uint8_t* lut,
    const int32_t* rowptr, const int32_t* ecol, const float* eval,
    const __half* bias, const __half* x, __half* y,
    const __half* tail_w, __half* tail_y,
    int m_batch, int rows, int tail_n, int cols, int has_esc, cudaStream_t stream) {
  dim3 grid(((rows + 3) / 4) + ((tail_n + 3) / 4));
  dim3 block(128);
  const bool aligned = ((cols & 1023) == 0);
  auto run = [&](auto mb_tag) {
    constexpr int M = decltype(mb_tag)::value;
    if (aligned) {
      k_gemv_p11b_h16_fp16_tail<M, true><<<grid, block, 0, stream>>>(
          sm, ex3_w, tile_meta3, b3_vals, lut, rowptr, ecol, eval, bias, x, y,
          tail_w, tail_y, rows, tail_n, cols, has_esc);
    } else {
      k_gemv_p11b_h16_fp16_tail<M, false><<<grid, block, 0, stream>>>(
          sm, ex3_w, tile_meta3, b3_vals, lut, rowptr, ecol, eval, bias, x, y,
          tail_w, tail_y, rows, tail_n, cols, has_esc);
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
