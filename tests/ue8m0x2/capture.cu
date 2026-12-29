// SPDX-License-Identifier: Apache-2.0
// Manual GB10 capture. No emulator code.
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>
#include "vectors.h"
using namespace scales;

__global__ void convert(const Input* in, Output* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1210
#error This capture requires a GB10 target.
#endif
  const U i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= floats + halves + pairs) return;
  const U a = in[i].a, b = in[i].b;
  unsigned short z, p, zs, ps;
  if (i < floats) {
    const float h = __uint_as_float(a), l = __uint_as_float(b);
    asm volatile("cvt.rz.ue8m0x2.f32 %0,%1,%2;" : "=h"(z) : "f"(h), "f"(l));
    asm volatile("cvt.rp.ue8m0x2.f32 %0,%1,%2;" : "=h"(p) : "f"(h), "f"(l));
    asm volatile("cvt.rz.satfinite.ue8m0x2.f32 %0,%1,%2;" : "=h"(zs) : "f"(h), "f"(l));
    asm volatile("cvt.rp.satfinite.ue8m0x2.f32 %0,%1,%2;" : "=h"(ps) : "f"(h), "f"(l));
  } else if (i < floats + halves) {
    const U x = (a & 0xffff0000u) | (b >> 16);
    asm volatile("cvt.rz.ue8m0x2.bf16x2 %0,%1;" : "=h"(z) : "r"(x));
    asm volatile("cvt.rp.ue8m0x2.bf16x2 %0,%1;" : "=h"(p) : "r"(x));
    asm volatile("cvt.rz.satfinite.ue8m0x2.bf16x2 %0,%1;" : "=h"(zs) : "r"(x));
    asm volatile("cvt.rp.satfinite.ue8m0x2.bf16x2 %0,%1;" : "=h"(ps) : "r"(x));
  } else {
    U x;
    asm volatile("cvt.rn.bf16x2.ue8m0x2 %0,%1;" : "=r"(x) : "h"(uint16_t(a)));
    out[i] = {x, 0, 0, 0};
    return;
  }
  out[i] = {z, p, zs, ps};
}

static void require(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA failure %s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}

int main() {
  auto in = inputs();
  if (in.size() != floats + halves + pairs) return 2;
  int count;
  require(cudaGetDeviceCount(&count));
  if (count != 1) return 3;
  cudaDeviceProp p{};
  require(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  std::fprintf(stderr, "GB10 cc=%d.%d runtime=%d\n", p.major, p.minor, CUDART_VERSION);
  std::vector<Output> out(in.size());
  Input* src = nullptr;
  Output* dst = nullptr;
  const size_t n = in.size();
  require(cudaMalloc(&src, n * sizeof(Input)));
  require(cudaMalloc(&dst, n * sizeof(Output)));
  require(cudaMemcpy(src, in.data(), n * sizeof(Input), cudaMemcpyHostToDevice));
  require(cudaMemset(dst, 0xa5, n * sizeof(Output)));
  convert<<<(n + 127) / 128, 128>>>(src, dst);
  require(cudaGetLastError());
  require(cudaDeviceSynchronize());
  require(cudaMemcpy(out.data(), dst, n * sizeof(Output), cudaMemcpyDeviceToHost));
  require(cudaFree(dst));
  require(cudaFree(src));
  return emit(out);
}
