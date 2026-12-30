// SPDX-License-Identifier: Apache-2.0
// Cross an asm boundary with an opaque CUDA state. Only the documented
// observations are exported, never the register representation.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif

namespace {
using U = uint32_t;
using L = uint64_t;
struct Record { U count, kept, before, last, pending, almost, done, next; };
static_assert(sizeof(Record) == 32);
constexpr U threads = 32, rows = 65536;

__global__ void separate(Record* out) {
#ifdef __CUDACC__
  extern __shared__ __align__(128) L storage[];
#else
  auto* storage = reinterpret_cast<L*>(emu::B.sm);
#endif
  const U i = blockIdx.x * threads + threadIdx.x;
  const U base = (U)__cvta_generic_to_shared(storage + 2 * threadIdx.x);
  const U word = base + 8;
  const U n = i == rows - 1 ? 1048575 : 2 + (i * 331715u) % 1048574;
  const U keep = i & 1 ? n - 1 : 1;
  U before, last, pending, almost, done, next;
  L state;
  asm volatile("mbarrier.init.shared.b64 [%0], %1; mbarrier.expect_tx.shared.b64 [%0], 16;"
               :: "r"(word), "r"(n) : "memory");
  asm volatile("mbarrier.arrive_drop.noComplete.release.cta.shared::cta.b64 %0, [%1+8], %2;"
               : "=l"(state) : "l"(L(base)), "r"(n - keep) : "memory");
  asm volatile("mbarrier.pending_count.b64 %0, %1;" : "=r"(before) : "l"(state));
  if (i & 1) {
    asm volatile("mbarrier.arrive.noComplete.shared.b64 %0, [%1], %2;"
                 : "=l"(state) : "r"(word), "r"(keep) : "memory");
  } else {
    asm volatile("mbarrier.arrive.noComplete.shared.b64 %0, [%1], 1;"
                 : "=l"(state) : "r"(word) : "memory");
  }
  asm volatile("mbarrier.pending_count.b64 %0, %1;" : "=r"(last) : "l"(state));
#define OBSERVE(v) \
  asm volatile("{ .reg .pred p; mbarrier.test_wait.shared.b64 p, [%1], %2; selp.b32 %0, 1, 0, p; }" \
               : "=r"(v) : "r"(word), "l"(state) : "memory")
  OBSERVE(pending);
  asm volatile("mbarrier.complete_tx.shared.b64 [%0], 15;" :: "r"(word) : "memory");
  OBSERVE(almost);
  asm volatile("mbarrier.complete_tx.shared.b64 [%0], 1;" :: "r"(word) : "memory");
  OBSERVE(done);
#undef OBSERVE
  asm volatile("mbarrier.arrive.shared.b64 _, [%0], %1;" :: "r"(word), "r"(keep) : "memory");
  asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], 1;"
               "selp.b32 %0, 1, 0, p; }" : "=r"(next) : "r"(word) : "memory");
  asm volatile("mbarrier.inval.shared.b64 [%0];" :: "r"(word) : "memory");
  out[i] = {n, keep, before, last, pending, almost, done, next};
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
  std::vector<Record> result(rows);
  const size_t bytes = sizeof(Record) * rows;
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  Record* dev;
  check(cudaMalloc(&dev, bytes));
  check(cudaMemset(dev, 0x96, bytes));
  separate<<<rows / threads, threads, threads * 16>>>(dev);
  check(cudaGetLastError());
  check(cudaMemcpy(result.data(), dev, bytes, cudaMemcpyDeviceToHost));
  check(cudaFree(dev));
#else
  alignas(128) static L scratch[1024];
  emu::shared_region(scratch, sizeof(scratch));
  emu::run_grid(dim3(rows / threads), dim3(threads), threads * 16, [&] { separate(result.data()); });
#endif
  FILE* f = std::fopen("external.out", "wb");
  if (!f || std::fwrite(result.data(), 1, bytes, f) != bytes || std::fclose(f)) return 5;
  U bad = 0;
  for (U i = 0; i < rows; ++i) {
    const U count = i == rows - 1 ? 1048575 : 2 + (i * 331715u) % 1048574;
    const U left = i & 1 ? count - 1 : 1;
    const Record expected{count, left, count, left, 0, 0, 1, 1};
    bad += std::memcmp(&result[i], &expected, sizeof(Record)) != 0;
  }
  std::printf("%u external arrival rows, %u wrong\n", rows, bad);
  return bad ? 9 : 0;
}
