// SPDX-License-Identifier: Apache-2.0
// nvcc -std=c++17 -arch=native -O3 tests/test_p11b_pair.cu -o /tmp/test_pair
#include <cuda_runtime.h>
#include "../1catrt_mod/overlay/csrc/sm70/kernels/gemm/p11b_gemv.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(cudaError_t err) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
    std::exit(1);
  }
}

template<class T> T* upload(const std::vector<T>& v) {
  T* ptr;
  check(cudaMalloc(&ptr, v.size() * sizeof(T)));
  check(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return ptr;
}

int main() {
  using onecat::sm70::p11b_detail::launch_p11b_gemv;
  std::mt19937 rng(42);
  constexpr int n = 37;
  for (int k : {16, 496, 512, 528, 1008, 1024, 1040, 1552, 2048}) {
    const int tiles = (k + 511) / 512;
    std::vector<uint8_t> sm(n * k);
    std::vector<uint32_t> ex(n * ((tiles + 1) / 2) * 96);
    std::vector<uint2> meta(n * tiles);
    std::vector<uint16_t> b3;
    std::vector<__half> x(8 * k);
    for (auto& v : sm) v = rng();
    for (auto& v : ex) v = rng();
    for (auto& v : x) v = __float2half(float(int(rng() % 1024) - 512) / 512);
    for (int i = 0; i < n * tiles; ++i) {
      unsigned mask = i % 3 == 0 ? 0 : i % 3 == 1 ? ~0u : rng() & rng();
      if (i % tiles == tiles - 1 && k % 512)
        mask &= (1u << ((k % 512) / 16)) - 1;
      meta[i] = make_uint2(mask, unsigned(b3.size()));
      for (int j = 0; j < __builtin_popcount(mask); ++j) b3.push_back(rng());
    }
    auto s = upload(sm);
    auto e = upload(ex);
    auto mt = upload(meta);
    auto b = upload(b3);
    auto lut = upload(std::vector<uint8_t>{119,120,121,122,115,116,117,118,126,125,124,123,114,113,112,0});
    auto in = upload(x);
    auto y = upload(std::vector<__half>(16 * n));
    std::vector<int> rows(n + 1);
    for (int i = 0; i <= n; ++i) rows[i] = i;
    auto rp = upload(rows);
    auto col = upload(std::vector<int>(n, k - 1));
    auto val = upload(std::vector<float>(n, 0.25f));
    for (int m = 1; m <= 8; ++m) {
      for (int esc : {0, 1}) {
        launch_p11b_gemv<false>(s,e,mt,b,lut,rp,col,val,nullptr,in,y,m,n,k,esc,0);
        launch_p11b_gemv<true>(s,e,mt,b,lut,rp,col,val,nullptr,in,y+m*n,m,n,k,esc,0);
        check(cudaGetLastError());
        std::vector<__half> out(2 * m * n);
        check(cudaMemcpy(out.data(), y, out.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        if (std::memcmp(out.data(), out.data()+m*n, m*n*sizeof(__half))) {
          std::fprintf(stderr, "Mismatch M=%d K=%d escapes=%d\n", m, k, esc);
          return 1;
        }
      }
    }
    for (void* p : std::vector<void*>{s,e,mt,b,lut,in,y,rp,col,val}) check(cudaFree(p));
  }
  std::puts("Paired GEMV matches original GEMV");
}
