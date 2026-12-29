// SPDX-License-Identifier: Apache-2.0
// Manual GB10 capture. Only raw single-precision inputs come from inputs.h.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "inputs.h"

namespace {
struct Tile {
  U a[16][32], b[8][32];
};
struct Result {
  U lane[32][10];  // A0..3, B0..1, D0..3
};

__device__ U pair_bits(U lo, U hi, bool via) {
  unsigned short q;
  if (via) {
    U h;
    asm volatile("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(h)
                 : "f"(__uint_as_float(hi)), "f"(__uint_as_float(lo)));
    asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0,%1;" : "=h"(q) : "r"(h));
  } else {
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(q)
                 : "f"(__uint_as_float(hi)), "f"(__uint_as_float(lo)));
  }
  return q;
}

template <bool High>
__global__ void compose(const Tile* tiles, Result* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1210
#error GB10 capture requires sm_121a
#endif
  const U l = threadIdx.x, g = l / 4, t = l % 4;
  // Low grid adds two dense controls after the primary tiles.
  const Tile& matrix = tiles[blockIdx.x == 1];
  const bool via = !High && blockIdx.x == 2;
  const U flip = !High && blockIdx.x == 3 ? 1 : 0;
  U x[6];
#pragma unroll
  for (int r = 0; r < 6; ++r) {
    const U* row = r < 4 ? matrix.a[g + 8 * (r & 1)] : matrix.b[g];
    const U k = 4 * t + 16 * (r < 4 ? r / 2 : r - 4);
    const U lo = pair_bits(row[k + flip], row[k + (flip ^ 1)], via);
    const U hi = pair_bits(row[k + 2 + flip], row[k + 2 + (flip ^ 1)], via);
    x[r] = lo | (hi << 16);
  }

  constexpr U byte = High ? 3 : 0, ta = High ? 1 : 0, tb = High ? 3 : 0;
  const U sa = t / 2 == ta ? ~((129u - (g + 8 * (t & 1)) % 3) << (8 * byte)) : ~0u;
  const U sb = t == tb ? ~((129u - g % 3) << (8 * byte)) : ~0u;
  const float c = float(8 * g + 2 * t + 1);
  float d[4];
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, "
      "%14, {%15,%16}, %17, {%18,%19};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(x[4]), "r"(x[5]),
        "f"(c), "f"(c + 1), "f"(c + 64), "f"(c + 65),
        "r"(sa), "n"(byte), "n"(ta), "r"(sb), "n"(byte), "n"(tb));
  U* dst = out[blockIdx.x < 2 ? 2 * blockIdx.x + High : blockIdx.x + 2].lane[l];
  for (int i = 0; i < 6; ++i) dst[i] = x[i];
  for (int i = 0; i < 4; ++i) dst[6 + i] = __float_as_uint(d[i]);
}

void require(cudaError_t status) {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
  std::exit(1);
}
}  // namespace

int main() {
  int count, driver, runtime;
  require(cudaGetDeviceCount(&count));
  if (count != 1) return 2;
  cudaDeviceProp p{};
  require(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 3;
  require(cudaSetDevice(0));
  require(cudaDriverGetVersion(&driver));
  require(cudaRuntimeGetVersion(&runtime));
  std::fprintf(stderr, "%s cc=%d.%d driver_api=%d runtime=%d\n", p.name, p.major, p.minor, driver, runtime);

  Tile in[2]{};
  for (U s = 0; s < 2; ++s)
    for (U k = 0; k < 32; ++k) {
      for (U i = 0; i < 16; ++i) in[s].a[i][k] = element(true, i, k, false, s).raw;
      for (U i = 0; i < 8; ++i) in[s].b[i][k] = element(false, i, k, false, s).raw;
    }
  Result host[6]{};
  Tile* src = nullptr;
  Result* dst = nullptr;
  require(cudaMalloc(&src, sizeof in));
  require(cudaMalloc(&dst, sizeof host));
  require(cudaMemcpy(src, in, sizeof in, cudaMemcpyHostToDevice));
  require(cudaMemset(dst, 0xa5, sizeof host));
  compose<false><<<4, 32>>>(src, dst);
  require(cudaGetLastError());
  compose<true><<<2, 32>>>(src, dst);
  require(cudaGetLastError());
  require(cudaDeviceSynchronize());
  require(cudaMemcpy(host, dst, sizeof host, cudaMemcpyDeviceToHost));
  require(cudaFree(dst));
  require(cudaFree(src));

  for (const Result& tile : host)
    for (const auto& lane : tile.lane) {
      for (int i = 0; i < 10; ++i) std::printf("%s%08x", i ? " " : "", lane[i]);
      std::puts("");
    }
  return std::fflush(stdout) || std::ferror(stdout);
}
