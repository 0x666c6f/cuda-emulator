// SPDX-License-Identifier: Apache-2.0
// Every 16-bit value at all effective shift counts. Exercise in-place updates.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif

namespace {
using H = uint16_t;
using U = uint32_t;
struct Record {
  H both, either, unequal, flipped, zero, left, logical, pos, arithmetic;
};
static_assert(sizeof(Record) == 18);
constexpr U span = 65536, panels = 20, rows = panels * span, width = 64;
__host__ __device__ U count(U p) {
  return p < 17 ? p : p == 17 ? 31 : p == 18 ? 0x80000000u : 0xffffffffu;
}
__global__ void shorts(Record* target) {
  for (U i = blockIdx.x * width + threadIdx.x; i < rows; i += gridDim.x * width) {
    const U panel = i / span;
    const H a = H(i), b = H(40503u * i + 257u * panel);
    const U n = count(panel);
    Record r{a, a, a, a, a, a, a, a, a};
    asm volatile("and.b16 %0,%0,%1;" : "+h"(r.both) : "h"(b));
    asm volatile("or.b16 %0,%0,%1;" : "+h"(r.either) : "h"(b));
    asm volatile("xor.b16 %0,%0,%1;" : "+h"(r.unequal) : "h"(b));
    asm volatile("not.b16 %0,%0;" : "+h"(r.flipped));
    asm volatile("cnot.b16 %0,%0;" : "+h"(r.zero));
    asm volatile("shl.b16 %0,%0,%1;" : "+h"(r.left) : "r"(n));
    asm volatile("shr.b16 %0,%0,%1;" : "+h"(r.logical) : "r"(n));
    asm volatile("shr.u16 %0,%0,%1;" : "+h"(r.pos) : "r"(n));
    asm volatile("shr.s16 %0,%0,%1;" : "+h"(r.arithmetic) : "r"(n));
    target[i] = r;
  }
}
#ifdef __CUDACC__
void check(cudaError_t v) {
  if (v != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(v));
    std::exit(2);
  }
}
#endif
}  // namespace

int main() {
  std::vector<Record> host(rows);
  const size_t bytes = rows * sizeof(Record);
  std::memset(host.data(), 0xa5, bytes);
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  Record* dev;
  check(cudaMalloc(&dev, bytes));
  check(cudaMemset(dev, 0xa5, bytes));
  shorts<<<rows / width, width>>>(dev);
  check(cudaGetLastError());
  check(cudaMemcpy(host.data(), dev, bytes, cudaMemcpyDeviceToHost));
  check(cudaFree(dev));
#else
  alignas(128) static thread_local U storage[4096];
  emu::shared_region(storage, sizeof(storage));
  emu::run_grid(dim3(1), dim3(width), 0, [&] { shorts(host.data()); });
#endif
  FILE* f = std::fopen("shorts.out", "wb");
  if (!f || std::fwrite(host.data(), bytes, 1, f) != 1 || std::fclose(f)) return 3;
  U wrong = 0, positive_only = 0;
  for (U i = 0; i < rows; ++i) {
    const U p = i / span, a = i % span, b = (40503u * a + 257u * p) % span;
    const U divisor = 1u << (p < 16 ? p : 16);
    const H ar = a < span / 2 ? H(a / divisor) : H(-int((span - a + divisor - 1) / divisor));
    const Record r{H(a & b), H(a | b), H(a ^ b), H(65535 - a), H(!a), H(a * divisor),
                   H(a / divisor), H(a / divisor), ar};
    if (std::memcmp(&host[i], &r, sizeof(Record))) {
      if (!wrong) std::fprintf(stderr, "first incorrect short at %u, count %u\n", a, count(p));
      ++wrong;
    }
    positive_only += host[i].arithmetic != H(a / divisor);
  }
  std::printf("short words %u rows %u errors %u logical for signed %u\n", span, rows, wrong, positive_only);
  return wrong || positive_only != (panels - 1) * (span / 2);
}
