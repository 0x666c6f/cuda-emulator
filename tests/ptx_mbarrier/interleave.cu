// SPDX-License-Identifier: Apache-2.0
// An outstanding byte count keeps a phase open after the last arrival.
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
struct Input {
  U count, bytes, take;
};
struct Output {
  U before, remaining, still_open, observed, next, second;
};
constexpr U width = 32, rows = 1u << 20;
static_assert(sizeof(Input) == 12 && sizeof(Output) == 24);

__global__ void interleave(const Input* in, Output* out) {
#ifdef __CUDACC__
  extern __shared__ __align__(128) L storage[];
#else
  auto* storage = reinterpret_cast<L*>(emu::B.sm);
#endif
  const U i = blockIdx.x * width + threadIdx.x;
  U addr = (U)__cvta_generic_to_shared(storage + threadIdx.x);
  const Input a = in[i];
  const U rest = a.count - a.take;
  U before, remaining, still_open, observed, next, second;
  asm volatile("mbarrier.init.shared.b64 [%0], %1;"
               "mbarrier.expect_tx.shared.b64 [%0], %2;"
               :: "r"(addr), "r"(a.count), "r"(a.bytes) : "memory");
  asm volatile("{ .reg .b64 s;"
               "mbarrier.arrive_drop.noComplete.shared.b64 s, [%1], %2;"
               "mbarrier.pending_count.b64 %0, s; }"
               : "=r"(before) : "r"(addr), "r"(a.take) : "memory");
  asm volatile("{ .reg .b64 s; .reg .pred p;"
               "mbarrier.arrive.noComplete.shared.b64 s, [%2], %3;"
               "mbarrier.pending_count.b64 %0, s;"
               "mbarrier.test_wait.shared.b64 p, [%2], s;"
               "selp.b32 %1, 0, 1, p; }"
               : "=r"(remaining), "=r"(still_open) : "r"(addr), "r"(rest) : "memory");
  asm volatile("{ .reg .pred p;"
               "mbarrier.complete_tx.shared.b64 [%1], %2;"
               "mbarrier.test_wait.parity.shared.b64 p, [%1], 0;"
               "selp.b32 %0, 7, 0, p; }"
               : "=r"(observed) : "r"(addr), "r"(a.bytes) : "memory");
  asm volatile("{ .reg .b64 s;"
               "mbarrier.arrive.noComplete.shared.b64 s, [%1], 1;"
               "mbarrier.pending_count.b64 %0, s; }"
               : "=r"(next) : "r"(addr) : "memory");
  asm volatile("{ .reg .pred p; .reg .b64 s;"
               "mbarrier.arrive.shared.b64 s, [%1], %2;"
               "mbarrier.test_wait.shared.b64 p, [%1], s;"
               "selp.b32 %0, 9, 0, p; }"
               : "=r"(second) : "r"(addr), "r"(rest - 1) : "memory");
  asm volatile("mbarrier.inval.shared.b64 [%0];" :: "r"(addr) : "memory");
  out[i] = {before, remaining, still_open, observed, next, second};
}

#ifdef __CUDACC__
void check(cudaError_t v) {
  if (v != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(v));
    std::exit(2);
  }
}
#endif
template<class T>
void write_all(const char* path, const std::vector<T>& data) {
  auto* f = std::fopen(path, "wb");
  if (!f || std::fwrite(data.data(), sizeof(T), data.size(), f) != data.size() || std::fclose(f)) std::exit(5);
}
}  // namespace

int main() {
  std::vector<Input> in(rows);
  std::vector<Output> out(rows);
  for (U i = 0; i < rows; ++i) {
    U n = i > 2 ? i : 3, bytes = (i * 331715u + 951u) & (rows - 1);
    U k = i % 4 == 0 ? 1u : (i % 4 == 1 ? n - 2 : 1u + (i * 0x879127a1u) % (n - 2));
    in[i] = {n, bytes ? bytes : 1, k};
  }
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  Input* src;
  Output* dst;
  check(cudaMalloc(&src, sizeof(Input) * rows));
  check(cudaMalloc(&dst, sizeof(Output) * rows));
  check(cudaMemcpy(src, in.data(), sizeof(Input) * rows, cudaMemcpyHostToDevice));
  check(cudaMemset(dst, 0xa5, sizeof(Output) * rows));
  interleave<<<rows / width, width, width * sizeof(L)>>>(src, dst);
  check(cudaGetLastError());
  check(cudaMemcpy(out.data(), dst, sizeof(Output) * rows, cudaMemcpyDeviceToHost));
  check(cudaFree(src));
  check(cudaFree(dst));
#else
  alignas(128) L storage[width + 512];
  emu::shared_region(storage, sizeof(storage));
  std::memset(out.data(), 0xa5, out.size() * sizeof(Output));
  emu::run_grid(dim3(rows / width), dim3(width), width * sizeof(L), [&] { interleave(in.data(), out.data()); });
#endif
  write_all("interleave.in", in);
  write_all("interleave.out", out);
  U errors = 0;
  for (U i = 0; i < rows; ++i) {
    U n = in[i].count, rest = n - in[i].take;
    const Output expected{n, rest, 1, 7, rest, 9};
    if (std::memcmp(&out[i], &expected, sizeof(Output)) && ++errors == 1) std::fprintf(stderr, "first row %u\n", i);
  }
  std::printf("%u mixed arrival and transaction rows, %u wrong\n", rows, errors);
  return errors ? 9 : 0;
}
