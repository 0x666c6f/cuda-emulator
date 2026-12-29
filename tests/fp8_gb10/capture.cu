// SPDX-License-Identifier: Apache-2.0
// Manual capture only. No emulator headers or software fallback.
#include <cuda_runtime.h>
#include <cstring>
#include <cstdlib>
#include "packet.h"

static void require(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA failure %s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}

__global__ void convert(const Pair* in, Pair* out, U singles, U n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1210
#error This capture requires a GB10 target.
#endif
  const U i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const U a = in[i].x, b = in[i].y;
  unsigned short x, y;
  if (i < singles) {
    const float hi = __uint_as_float(a), lo = __uint_as_float(b);
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(x) : "f"(hi), "f"(lo));
    asm volatile("cvt.rn.satfinite.e5m2x2.f32 %0,%1,%2;" : "=h"(y) : "f"(hi), "f"(lo));
    out[i] = {x, y};
    U tmp;
    asm volatile("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(tmp) : "f"(hi), "f"(lo));
    asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0,%1;" : "=h"(x) : "r"(tmp));
    asm volatile("cvt.rn.satfinite.e5m2x2.f16x2 %0,%1;" : "=h"(y) : "r"(tmp));
    out[n + i] = {x, y};
  } else if (i < singles + halves) {
    asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0,%1;" : "=h"(x) : "r"(a));
    asm volatile("cvt.rn.satfinite.e5m2x2.f16x2 %0,%1;" : "=h"(y) : "r"(a));
    out[i] = {x, y};
  } else {
    U u, v;
    const unsigned short p = static_cast<unsigned short>(a);
    asm volatile("cvt.rn.f16x2.e4m3x2 %0,%1;" : "=r"(u) : "h"(p));
    asm volatile("cvt.rn.f16x2.e5m2x2 %0,%1;" : "=r"(v) : "h"(p));
    out[i] = {u, v};
  }
}

int main() {
  U singles;
  std::vector<Pair> in;
  if (!read_inputs(singles, in)) return 2;
  int count, driver, runtime;
  require(cudaGetDeviceCount(&count));
  if (count != 1) return 3;
  cudaDeviceProp p{};
  require(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  require(cudaSetDevice(0));
  require(cudaDriverGetVersion(&driver));
  require(cudaRuntimeGetVersion(&runtime));
  std::fprintf(stderr, "GB10 cc=%d.%d driver_api=%d runtime=%d F=%u H=%u W=%u\n",
               p.major, p.minor, driver, runtime, singles, halves, packed);
  const U n = U(in.size());
  std::vector<Pair> out(n + singles);
  Pair *src = nullptr, *dst = nullptr;
  const size_t ins = in.size() * sizeof(Pair), outs = out.size() * sizeof(Pair);
  require(cudaMalloc(reinterpret_cast<void**>(&src), ins));
  require(cudaMalloc(reinterpret_cast<void**>(&dst), outs));
  require(cudaMemcpy(src, in.data(), ins, cudaMemcpyHostToDevice));
  require(cudaMemset(dst, 0xa5, outs));
  convert<<<(n + 127) / 128, 128>>>(src, dst, singles, n);
  require(cudaGetLastError());
  require(cudaDeviceSynchronize());
  require(cudaMemcpy(out.data(), dst, outs, cudaMemcpyDeviceToHost));
  require(cudaFree(dst));
  require(cudaFree(src));
  return write_outputs(out);
}
