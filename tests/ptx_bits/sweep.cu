// SPDX-License-Identifier: Apache-2.0
// Optional exhaustive hardware check, two signed offsets x every base x every mask.
// Combine by bitwise OR of XORs against the expected values. Two errors cannot cancel.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

using U = uint32_t;
using L = uint64_t;
struct Record {
  U bad_min, bad_next, seen, first;
  L sum;
};
static_assert(sizeof(Record) == 24);
constexpr U threads = 128, lines = 1u << 17, steps = 1u << 15;

__device__ U position(U mask, U base, U rank) {
#ifdef MEASURE_NATIVE
  return __fns(mask, base, int(rank));
#else
  U answer;
  asm volatile("fns.b32 %0,%1,%2,%3;" : "=r"(answer) : "r"(mask), "r"(base), "r"(rank));
  return answer;
#endif
}

__global__ void sweep(Record* out, U base, U offset) {
  const U low = blockIdx.x * threads + threadIdx.x;
  Record r{0, 0, 0, 0xffffffffu, 0};
#pragma unroll 1
  for (U i = 0; i < steps; ++i) {
    const U mask = low + i * lines;
    const U x = position(mask, base, offset);
    const U y = position(mask, base, offset + 1);
    r.bad_min |= x;
    r.bad_next |= ~y;
    if ((x | ~y) && r.first == 0xffffffffu) r.first = mask;
    ++r.seen;
    r.sum += mask;
  }
  out[low] = r;
}
void check(cudaError_t v) {
  if (v != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(v));
    std::exit(2);
  }
}
int main() {
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  std::vector<Record> host(lines);
  Record* dev;
  const size_t bytes = lines * sizeof(Record);
  check(cudaMalloc(&dev, bytes));
  FILE* f = std::fopen("sweep.out", "wb");
  if (!f) return 3;
  for (U b = 0; b < 32; ++b) {
    check(cudaMemset(dev, 0xa5, bytes));
    sweep<<<lines / threads, threads>>>(dev, b, 0x80000000u);
    check(cudaGetLastError());
    check(cudaMemcpy(host.data(), dev, bytes, cudaMemcpyDeviceToHost));
    L sum = 0, visits = 0;
    U bad = 0;
    for (U i = 0; i < lines; ++i) {
      const auto& r = host[i];
      const L want = L(steps) * i + L(steps - 1) * steps / 2 * lines;
      bad |= r.bad_min | r.bad_next | ~r.first | (r.seen != steps) | (r.sum != want);
      sum += r.sum;
      visits += r.seen;
      if (bad) {
        std::fprintf(stderr, "base %u low %u first %08x min %08x next %08x\n", b, i, r.first, r.bad_min, r.bad_next);
        return 6;
      }
    }
    if (visits != (L(1) << 32) || sum != 0x7fffffff80000000ULL) return 7;
    std::printf("base %u visits %llu min_or 0 next_and ffffffff\n", b, (unsigned long long)visits);
    if (std::fwrite(host.data(), 1, bytes, f) != bytes) return 8;
    std::fflush(stdout);
  }
  check(cudaFree(dev));
  return std::fclose(f) != 0;
}
