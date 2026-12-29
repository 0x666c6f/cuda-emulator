// SPDX-License-Identifier: Apache-2.0
// Test every pair of 16-bit words. A plane is independently reproducible.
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
#include "reference.h"

using U = uint32_t;
using H = uint16_t;
constexpr U threads = 128, rows = 65536;
struct Check {
  U old_bits, written, guard, count;
  U inputs, returned, results, altered;
};
static_assert(sizeof(Check) == 32);

template<bool BF> __device__ __forceinline__ U sum(U x, U y) {
  return BF ? reference::add<7, 8>(x, y) : reference::add<10, 5>(x, y);
}

template<bool BF>
__global__ void panel(U* slots, Check* records, U plane, U steps) {
  extern __shared__ __align__(16) U sm[];
  const U thread = threadIdx.x, i = blockIdx.x * threads + thread;
  U* global = slots + i;
  U* shared = sm + thread;
  const U address = U(__cvta_generic_to_shared(shared));
  Check check{};
  const U a = i, upper = a ^ 0x55aau;
  const U initial = a | (upper << 16);
  for (U j = 0; j < steps; ++j) {
    const U b = H((4096u * plane + j) * 40503u + 173u * a + 7);
    const U hi = b ^ 0x89abu;
    const U arg = b | (hi << 16);
    const U lo_result = sum<BF>(a, b);
    const U expected = lo_result | (sum<BF>(upper, hi) << 16);
    U g, s;
    H lo_g, lo_s;
    *global = initial;
    *shared = initial;
#define PACKED(t) do {                                                                                           \
      asm volatile("atom.global.add.noftz." t "x2 %0,[%1],%2;" : "=r"(g) : "l"(global), "r"(arg) : "memory");      \
      asm volatile("atom.shared.add.noftz." t "x2 %0,[%1],%2;" : "=r"(s) : "r"(address), "r"(arg) : "memory");     \
    } while (0)
    if constexpr (BF) PACKED("bf16"); else PACKED("f16");
#undef PACKED
    const U v = *global, w = *shared;
    check.old_bits |= (g ^ initial) | (s ^ initial);
    check.written |= (v ^ expected) | (w ^ expected);
    *global = initial;
    *shared = initial;
#define SCALAR(t) do {                                                                                          \
      asm volatile("atom.global.add.noftz." t " %0,[%1],%2;" : "=h"(lo_g) : "l"(global), "h"(H(b)) : "memory");   \
      asm volatile("atom.shared.add.noftz." t " %0,[%1],%2;" : "=h"(lo_s) : "r"(address), "h"(H(b)) : "memory");  \
    } while (0)
    if constexpr (BF) SCALAR("bf16"); else SCALAR("f16");
#undef SCALAR
    const U u = *global, z = *shared;
    check.old_bits |= (U(lo_g) ^ a) | (U(lo_s) ^ a);
    check.written |= (H(u) ^ lo_result) | (H(z) ^ lo_result);
    check.guard |= ((u >> 16) ^ upper) | ((z >> 16) ^ upper);
    check.count++;
    check.inputs += arg;
    check.returned += g + 3u * s + U(lo_g) + 7u * U(lo_s);
    check.results += v + 3u * w + 5u * u + 7u * z;
    check.altered += H(v) != b;
  }
  records[i] = check;
}

#ifdef __CUDACC__
static void check(cudaError_t v) {
  if (v == cudaSuccess) return;
  fprintf(stderr, "%s\n", cudaGetErrorString(v));
  std::exit(2);
}
#else
alignas(16) thread_local U sm[threads + 1024];
#endif

int main(int argc, char** argv) {
  if (argc != 3 || (strcmp(argv[1], "f16") && strcmp(argv[1], "bf16"))) return 2;
  const bool bf = !strcmp(argv[1], "bf16"), sample = !strcmp(argv[2], "sample");
  const U plane = sample ? 0u : unsigned(strtoul(argv[2], nullptr, 10)), steps = sample ? 4u : 4096u;
  if (plane >= 16) return 2;
  std::vector<Check> answer(rows);
  constexpr size_t bytes = threads * sizeof(U);
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  U* input;
  Check* output;
  check(cudaMalloc(&input, rows * sizeof(U)));
  check(cudaMalloc(&output, rows * sizeof(Check)));
  check(cudaMemset(output, 0xaa, rows * sizeof(Check)));
  if (bf) panel<true><<<rows / threads, threads, bytes>>>(input, output, plane, steps);
  else panel<false><<<rows / threads, threads, bytes>>>(input, output, plane, steps);
  check(cudaGetLastError());
  check(cudaMemcpy(answer.data(), output, rows * sizeof(Check), cudaMemcpyDeviceToHost));
  check(cudaFree(input));
  check(cudaFree(output));
#else
  std::vector<U> input(rows);
  emu::shared_region(sm, sizeof(sm));
  emu::run_grid(rows / threads, threads, bytes, [&] {
    if (bf) panel<true>(input.data(), answer.data(), plane, steps);
    else panel<false>(input.data(), answer.data(), plane, steps);
  });
#endif
  unsigned long long changed = 0;
  U miss = 0;
  for (U i = 0; i < rows; ++i) {
    const Check& c = answer[i];
    if (c.old_bits || c.written || c.guard || c.count != steps) {
      if (miss++ < 3) printf("row %u old %x written %x neighbor %x count %u\n", i, c.old_bits, c.written, c.guard, c.count);
    }
    changed += c.altered;
  }
  char path[80];
  std::snprintf(path, sizeof(path), "%s-%s.out", argv[1], argv[2]);
  FILE* f = fopen(path, "wb");
  if (!f || fwrite(answer.data(), sizeof(Check), rows, f) != rows || fclose(f)) return 3;
  printf("%s %llu ordered pairs, %u bad rows, %llu results distinct from addend\n",
         path, static_cast<unsigned long long>(rows) * steps, miss, changed);
  return miss || !changed;
}
