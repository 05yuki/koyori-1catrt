// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

// Branchless 32-bit expander: 12-bit (4x 3-bit) + 4-bit high -> 16-bit (4x 4-bit) PRMT selector.
__device__ __forceinline__ uint32_t split_sel16_u32(uint32_t v12, uint32_t h4) {
  const uint32_t x = (v12 & 0x03Fu) | ((v12 & 0xFC0u) << 2);
  const uint32_t lo = (x & 0x0707u) | ((x & 0x3838u) << 1);
  const uint32_t hi = (((h4 & 0x5u) * 0x0208u) & 0x0808u)
                    | (((h4 & 0xAu) * 0x1040u) & 0x8080u);
  return lo | hi;
}

static __host__ __device__ inline uint64_t split_lane(const uint8_t* __restrict__ data, uint64_t idx) {
  const uint64_t pair = idx >> 10;
  const uint32_t t = static_cast<uint32_t>((idx >> 9) & 1ull);
  const uint32_t lane = static_cast<uint32_t>((idx >> 4) & 31ull);
  const uint32_t* p = reinterpret_cast<const uint32_t*>(data + 8) + pair * 100ull;
#ifdef __CUDA_ARCH__
  const uint2 meta = __ldg(reinterpret_cast<const uint2*>(p + 96 + (t << 1)));
  const uint32_t flags = meta.x;
  const uint32_t base = meta.y;
  const uint32_t bit = 1u << lane;
  uint64_t hi = 0ull;
  if (flags & bit) {
    const uint64_t mask_off = __ldg(reinterpret_cast<const uint64_t*>(data));
    const uint16_t* masks = reinterpret_cast<const uint16_t*>(data + mask_off);
    const uint32_t rank = static_cast<uint32_t>(__popc(flags & (bit - 1u)));
    hi = static_cast<uint64_t>(__ldg(masks + base + rank));
  }
  const uint32_t mid = __ldcs(p + 32 + lane);
  const uint64_t low = t
      ? (static_cast<uint64_t>(mid >> 16) | (static_cast<uint64_t>(__ldcs(p + 64 + lane)) << 16))
      : (static_cast<uint64_t>(__ldcs(p + lane)) | (static_cast<uint64_t>(mid & 0xFFFFu) << 32));
#else
  const uint32_t flags = p[96 + 2 * t];
  const uint32_t bit = 1u << lane;
  uint64_t hi = 0ull;
  if (flags & bit) {
    const uint16_t* masks = reinterpret_cast<const uint16_t*>(data + *reinterpret_cast<const uint64_t*>(data));
    const uint32_t rank = static_cast<uint32_t>(__builtin_popcount(flags & (bit - 1u)));
    hi = static_cast<uint64_t>(masks[p[97 + 2 * t] + rank]);
  }
  const uint64_t mid = p[32 + lane];
  const uint64_t low = t ? ((mid >> 16) | (static_cast<uint64_t>(p[64 + lane]) << 16))
                         : (p[lane] | ((mid & 65535ull) << 32));
#endif
  return low | (hi << 48);
}

static __host__ __device__ inline unsigned split_code(uint64_t bits, unsigned i) {
  return ((bits >> (3 * i)) & 7) | (((bits >> (48 + i)) & 1) << 3);
}

// Pure 32-bit branchless device fast path:
//   - Streaming __ldcs for 1-use ex3 weights (preserves L1 for activations & meta!)
//   - L1-cached __ldg for shared uint2(flags, base), mask_off, and sparse b3 masks
__device__ __forceinline__ uint2 split_load16(const uint8_t* __restrict__ data, size_t q) {
  const size_t pair = q >> 6;
  const uint32_t t = static_cast<uint32_t>((q >> 5) & 1u);
  const uint32_t lane = static_cast<uint32_t>(q & 31u);
  const uint32_t* p = reinterpret_cast<const uint32_t*>(data + 8) + pair * 100u;

  const uint32_t mid = __ldcs(p + 32u + lane);
  const uint32_t side = __ldcs(p + (t ? 64u : 0u) + lane);
  const uint2 meta = __ldg(reinterpret_cast<const uint2*>(p + 96u + (t << 1)));

  const uint32_t bit = 1u << lane;
  uint32_t hi = 0u;
  if ((meta.x & bit) != 0u) {
    const uint64_t mask_off = __ldg(reinterpret_cast<const uint64_t*>(data));
    const uint16_t* masks = reinterpret_cast<const uint16_t*>(data + mask_off);
    const uint32_t rank = static_cast<uint32_t>(__popc(meta.x & (bit - 1u)));
    hi = static_cast<uint32_t>(__ldg(masks + meta.y + rank));
  }

  const uint32_t lo32 = t ? ((mid >> 16) | (side << 16)) : side;
  const uint32_t hi16 = t ? (side >> 16) : (mid & 0xFFFFu);

  const uint32_t v0 = lo32 & 0xFFFu;
  const uint32_t v1 = (lo32 >> 12) & 0xFFFu;
  const uint32_t v2 = (lo32 >> 24) | ((hi16 & 0xFu) << 8);
  const uint32_t v3 = (hi16 >> 4) & 0xFFFu;

  const uint32_t s0 = split_sel16_u32(v0, hi & 0xFu);
  const uint32_t s1 = split_sel16_u32(v1, (hi >> 4) & 0xFu);
  const uint32_t s2 = split_sel16_u32(v2, (hi >> 8) & 0xFu);
  const uint32_t s3 = split_sel16_u32(v3, hi >> 12);
  return make_uint2(s0 | (s1 << 16), s2 | (s3 << 16));
}

__device__ __forceinline__ uint32_t split_load4(const uint8_t* __restrict__ data, size_t q4) {
  const size_t q = q4 >> 2;
  const uint32_t sub = static_cast<uint32_t>(q4 & 3u);
  const size_t pair = q >> 6;
  const uint32_t t = static_cast<uint32_t>((q >> 5) & 1u);
  const uint32_t lane = static_cast<uint32_t>(q & 31u);
  const uint32_t* p = reinterpret_cast<const uint32_t*>(data + 8) + pair * 100u;

  const uint32_t mid = __ldcs(p + 32u + lane);
  const uint32_t side = __ldcs(p + (t ? 64u : 0u) + lane);
  const uint2 meta = __ldg(reinterpret_cast<const uint2*>(p + 96u + (t << 1)));

  const uint32_t bit = 1u << lane;
  uint32_t hi4 = 0u;
  if ((meta.x & bit) != 0u) {
    const uint64_t mask_off = __ldg(reinterpret_cast<const uint64_t*>(data));
    const uint16_t* masks = reinterpret_cast<const uint16_t*>(data + mask_off);
    const uint32_t rank = static_cast<uint32_t>(__popc(meta.x & (bit - 1u)));
    const uint32_t hi16_m = static_cast<uint32_t>(__ldg(masks + meta.y + rank));
    hi4 = (hi16_m >> (sub << 2)) & 0xFu;
  }

  const uint32_t lo32 = t ? ((mid >> 16) | (side << 16)) : side;
  const uint32_t hi16 = t ? (side >> 16) : (mid & 0xFFFFu);
  uint32_t v12;
  if (sub == 0u)      v12 = lo32 & 0xFFFu;
  else if (sub == 1u) v12 = (lo32 >> 12) & 0xFFFu;
  else if (sub == 2u) v12 = (lo32 >> 24) | ((hi16 & 0xFu) << 8);
  else                v12 = (hi16 >> 4) & 0xFFFu;
  return split_sel16_u32(v12, hi4);
}

__device__ __forceinline__ const uint16_t* split_masks_ptr(const uint8_t* __restrict__ data) {
  return reinterpret_cast<const uint16_t*>(data + __ldg(reinterpret_cast<const uint64_t*>(data)));
}

__device__ __forceinline__ uint2 split_finish16_u32(uint32_t mid, uint32_t side, uint32_t t, uint32_t hi) {
  const uint32_t lo32 = t ? ((mid >> 16) | (side << 16)) : side;
  const uint32_t hi16 = t ? (side >> 16) : (mid & 0xFFFFu);
  const uint32_t s0 = split_sel16_u32(lo32 & 0xFFFu, hi & 0xFu);
  const uint32_t s1 = split_sel16_u32((lo32 >> 12) & 0xFFFu, (hi >> 4) & 0xFu);
  const uint32_t s2 = split_sel16_u32((lo32 >> 24) | ((hi16 & 0xFu) << 8), (hi >> 8) & 0xFu);
  const uint32_t s3 = split_sel16_u32((hi16 >> 4) & 0xFFFu, hi >> 12);
  return make_uint2(s0 | (s1 << 16), s2 | (s3 << 16));
}

__device__ __forceinline__ uint2 split_load16_m(
    const uint8_t* __restrict__ data,
    const uint16_t* __restrict__ masks,
    size_t q) {
  const size_t pair = q >> 6;
  const uint32_t t = static_cast<uint32_t>((q >> 5) & 1u);
  const uint32_t lane = static_cast<uint32_t>(q & 31u);
  const uint32_t* p = reinterpret_cast<const uint32_t*>(data + 8) + pair * 100u;
  const uint32_t mid = __ldg(p + 32u + lane);
  const uint32_t side = __ldg(p + (t ? 64u : 0u) + lane);
  const uint2 meta = __ldg(reinterpret_cast<const uint2*>(p + 96u + (t << 1)));
  const uint32_t bit = 1u << lane;
  uint32_t hi = 0u;
  if ((meta.x & bit) != 0u) {
    hi = static_cast<uint32_t>(__ldg(masks + meta.y + static_cast<uint32_t>(__popc(meta.x & (bit - 1u)))));
  }
  return split_finish16_u32(mid, side, t, hi);
}

// Overlapped gate+up pair load: issues both meta/ex3 loads and both mask loads in parallel!
__device__ __forceinline__ void split_load16_pair_m(
    const uint8_t* __restrict__ data,
    const uint16_t* __restrict__ masks,
    size_t qg,
    size_t qu,
    uint2& cg,
    uint2& cu) {
  const size_t pg = qg >> 6, pu = qu >> 6;
  const uint32_t tg = static_cast<uint32_t>((qg >> 5) & 1u), tu = static_cast<uint32_t>((qu >> 5) & 1u);
  const uint32_t lg = static_cast<uint32_t>(qg & 31u), lu = static_cast<uint32_t>(qu & 31u);
  const uint32_t* p0 = reinterpret_cast<const uint32_t*>(data + 8) + pg * 100u;
  const uint32_t* p1 = reinterpret_cast<const uint32_t*>(data + 8) + pu * 100u;

  const uint2 mg = __ldg(reinterpret_cast<const uint2*>(p0 + 96u + (tg << 1)));
  const uint2 mu = __ldg(reinterpret_cast<const uint2*>(p1 + 96u + (tu << 1)));
  const uint32_t mid_g = __ldg(p0 + 32u + lg);
  const uint32_t side_g = __ldg(p0 + (tg ? 64u : 0u) + lg);
  const uint32_t mid_u = __ldg(p1 + 32u + lu);
  const uint32_t side_u = __ldg(p1 + (tu ? 64u : 0u) + lu);

  const uint32_t bit_g = 1u << lg, bit_u = 1u << lu;
  uint32_t hi_g = 0u, hi_u = 0u;
  if ((mg.x & bit_g) != 0u) {
    hi_g = static_cast<uint32_t>(__ldg(masks + mg.y + static_cast<uint32_t>(__popc(mg.x & (bit_g - 1u)))));
  }
  if ((mu.x & bit_u) != 0u) {
    hi_u = static_cast<uint32_t>(__ldg(masks + mu.y + static_cast<uint32_t>(__popc(mu.x & (bit_u - 1u)))));
  }
  cg = split_finish16_u32(mid_g, side_g, tg, hi_g);
  cu = split_finish16_u32(mid_u, side_u, tu, hi_u);
}

// Fast zero-repack split-plane loader: keeps 12-bit ex3 and 4-bit b3 separate
// so LUT decode avoids packing h4 into 16-bit nibbles and unpacking it back.
struct SplitRaw16 {
  uint32_t lo32;
  uint32_t hi16;
  uint32_t hi;
};

__device__ __forceinline__ uint32_t split_u12_to_sel(uint32_t v12) {
  const uint32_t x = (v12 & 0x03Fu) | ((v12 & 0xFC0u) << 2);
  return (x & 0x0707u) | ((x & 0x3838u) << 1);
}

__device__ __forceinline__ uint32_t split_b3_to_mask(uint32_t h4) {
  return (((h4 & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
}

__device__ __forceinline__ SplitRaw16 split_load16_raw_m(
    const uint8_t* __restrict__ data,
    const uint16_t* __restrict__ masks,
    size_t q) {
  const size_t pair = q >> 6;
  const uint32_t t = static_cast<uint32_t>((q >> 5) & 1u);
  const uint32_t lane = static_cast<uint32_t>(q & 31u);
  const uint32_t* p = reinterpret_cast<const uint32_t*>(data + 8) + pair * 100u;
  const uint32_t mid = __ldcs(p + 32u + lane);
  const uint32_t side = __ldcs(p + (t ? 64u : 0u) + lane);
  const uint2 meta = __ldg(reinterpret_cast<const uint2*>(p + 96u + (t << 1)));
  const uint32_t bit = 1u << lane;
  uint32_t hi = 0u;
  if ((meta.x & bit) != 0u) {
    hi = static_cast<uint32_t>(__ldg(masks + meta.y + static_cast<uint32_t>(__popc(meta.x & (bit - 1u)))));
  }
  SplitRaw16 r;
  r.lo32 = t ? ((mid >> 16) | (side << 16)) : side;
  r.hi16 = t ? (side >> 16) : (mid & 0xFFFFu);
  r.hi = hi;
  return r;
}

// L2-cached variant for prefill WMMA where multiple CTAs/N-tiles reuse ex3 cache lines.
__device__ __forceinline__ SplitRaw16 split_load16_raw_ca_m(
    const uint8_t* __restrict__ data,
    const uint16_t* __restrict__ masks,
    size_t q) {
  const size_t pair = q >> 6;
  const uint32_t t = static_cast<uint32_t>((q >> 5) & 1u);
  const uint32_t lane = static_cast<uint32_t>(q & 31u);
  const uint32_t* p = reinterpret_cast<const uint32_t*>(data + 8) + pair * 100u;
  const uint32_t mid = __ldg(p + 32u + lane);
  const uint32_t side = __ldg(p + (t ? 64u : 0u) + lane);
  const uint2 meta = __ldg(reinterpret_cast<const uint2*>(p + 96u + (t << 1)));
  const uint32_t bit = 1u << lane;
  uint32_t hi = 0u;
  if ((meta.x & bit) != 0u) {
    hi = static_cast<uint32_t>(__ldg(masks + meta.y + static_cast<uint32_t>(__popc(meta.x & (bit - 1u)))));
  }
  SplitRaw16 r;
  r.lo32 = t ? ((mid >> 16) | (side << 16)) : side;
  r.hi16 = t ? (side >> 16) : (mid & 0xFFFFu);
  r.hi = hi;
  return r;
}

__device__ __forceinline__ void split_load16_raw_pair_m(
    const uint8_t* __restrict__ data,
    const uint16_t* __restrict__ masks,
    size_t qg,
    size_t qu,
    SplitRaw16& rg,
    SplitRaw16& ru) {
  const size_t pg = qg >> 6, pu = qu >> 6;
  const uint32_t tg = static_cast<uint32_t>((qg >> 5) & 1u), tu = static_cast<uint32_t>((qu >> 5) & 1u);
  const uint32_t lg = static_cast<uint32_t>(qg & 31u), lu = static_cast<uint32_t>(qu & 31u);
  const uint32_t* p0 = reinterpret_cast<const uint32_t*>(data + 8) + pg * 100u;
  const uint32_t* p1 = reinterpret_cast<const uint32_t*>(data + 8) + pu * 100u;

  const uint2 mg = __ldg(reinterpret_cast<const uint2*>(p0 + 96u + (tg << 1)));
  const uint2 mu = __ldg(reinterpret_cast<const uint2*>(p1 + 96u + (tu << 1)));
  const uint32_t mid_g = __ldcs(p0 + 32u + lg);
  const uint32_t side_g = __ldcs(p0 + (tg ? 64u : 0u) + lg);
  const uint32_t mid_u = __ldcs(p1 + 32u + lu);
  const uint32_t side_u = __ldcs(p1 + (tu ? 64u : 0u) + lu);

  const uint32_t bit_g = 1u << lg, bit_u = 1u << lu;
  uint32_t hi_g = 0u, hi_u = 0u;
  if ((mg.x & bit_g) != 0u) {
    hi_g = static_cast<uint32_t>(__ldg(masks + mg.y + static_cast<uint32_t>(__popc(mg.x & (bit_g - 1u)))));
  }
  if ((mu.x & bit_u) != 0u) {
    hi_u = static_cast<uint32_t>(__ldg(masks + mu.y + static_cast<uint32_t>(__popc(mu.x & (bit_u - 1u)))));
  }
  rg.lo32 = tg ? ((mid_g >> 16) | (side_g << 16)) : side_g;
  rg.hi16 = tg ? (side_g >> 16) : (mid_g & 0xFFFFu);
  rg.hi = hi_g;
  ru.lo32 = tu ? ((mid_u >> 16) | (side_u << 16)) : side_u;
  ru.hi16 = tu ? (side_u >> 16) : (mid_u & 0xFFFFu);
  ru.hi = hi_u;
}
