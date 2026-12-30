// SPDX-License-Identifier: Apache-2.0
// Legal neighbours of the excess-arrival rejection. The state transition
// is observable even when the instruction discards its returned token.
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
using U = uint32_t;
using L = uint64_t;
struct Sample { U count, bytes; };
struct Result { U before, after, phase, complete; };
constexpr U rows = 1u << 20, lanes = 32;
static_assert(sizeof(Sample) == 8 && sizeof(Result) == 16);

__global__ void counted(const Sample* samples, Result* answers) {
#ifdef __CUDACC__
  extern __shared__ __align__(128) L storage[];
#else
  auto* storage = reinterpret_cast<L*>(emu::B.sm);
#endif
  const U i = blockIdx.x * lanes + threadIdx.x;
  const Sample in = samples[i];
  const U at = U(__cvta_generic_to_shared(storage + threadIdx.x));
  U before, after, phase, complete;
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(at), "r"(in.count) : "memory");
  asm volatile("{ .reg .pred p;"
               "mbarrier.test_wait.parity.shared::cta.b64 p, [%1], 0;"
               "selp.b32 %0, 7, 3, p; }" : "=r"(before) : "r"(at) : "memory");
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" :: "r"(at), "r"(in.count) : "memory");
  asm volatile("{ .reg .pred p;"
               "mbarrier.test_wait.parity.shared::cta.b64 p, [%1], 0;"
               "selp.b32 %0, 7, 3, p; }" : "=r"(after) : "r"(at) : "memory");
  asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;" :: "r"(at), "r"(in.bytes) : "memory");
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" :: "r"(at), "r"(in.count) : "memory");
  asm volatile("{ .reg .pred p;"
               "mbarrier.test_wait.parity.shared::cta.b64 p, [%1], 1;"
               "selp.b32 %0, 13, 5, p; }" : "=r"(phase) : "r"(at) : "memory");
  asm volatile("mbarrier.complete_tx.shared::cta.b64 [%0], %1;" :: "r"(at), "r"(in.bytes) : "memory");
  asm volatile("{ .reg .pred p;"
               "mbarrier.test_wait.parity.shared::cta.b64 p, [%1], 1;"
               "selp.b32 %0, 13, 5, p; }" : "=r"(complete) : "r"(at) : "memory");
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(at) : "memory");
  answers[i] = {before, after, phase, complete};
}

#ifdef __CUDACC__
void check(cudaError_t v) {
  if (v == cudaSuccess) return;
  std::fprintf(stderr, "%s\n", cudaGetErrorString(v));
  std::exit(5);
}
#endif
template<class T>
void save(const char* name, const std::vector<T>& data) {
  auto* f = std::fopen(name, "wb");
  if (!f || std::fwrite(data.data(), sizeof(T), data.size(), f) != data.size() || std::fclose(f)) std::exit(6);
}
}  // namespace

int main() {
  std::vector<Sample> samples(rows);
  std::vector<Result> result(rows);
  for (U i = 0; i != rows; ++i) {
    U count = i ? i : 1;
    U bytes = (331715u * i + 951u) & (rows - 1);
    samples[i] = {count, bytes ? bytes : 1u};
  }
  save("boundary.in", samples);
  constexpr U size = lanes * sizeof(L);
#ifdef __CUDACC__
  cudaDeviceProp property{};
  check(cudaGetDeviceProperties(&property, 0));
  if (!std::strstr(property.name, "GB10") || property.major != 12 || property.minor != 1) return 4;
  Sample* in;
  Result* out;
  check(cudaMalloc(&in, rows * sizeof(Sample)));
  check(cudaMalloc(&out, rows * sizeof(Result)));
  check(cudaMemcpy(in, samples.data(), rows * sizeof(Sample), cudaMemcpyHostToDevice));
  check(cudaMemset(out, 0xa5, rows * sizeof(Result)));
  counted<<<rows / lanes, lanes, size>>>(in, out);
  check(cudaGetLastError());
  check(cudaMemcpy(result.data(), out, rows * sizeof(Result), cudaMemcpyDeviceToHost));
  check(cudaFree(in));
  check(cudaFree(out));
#else
  alignas(128) L storage[lanes + 512];
  emu::shared_region(storage, sizeof(storage));
  std::memset(result.data(), 0x5a, rows * sizeof(Result));
  emu::run_grid(dim3(rows / lanes), dim3(lanes), size, [&] { counted(samples.data(), result.data()); });
#endif
  save("boundary.out", result);
  U errors = 0;
  for (auto v : result) errors += v.before != 3 || v.after != 7 || v.phase != 5 || v.complete != 13;
  std::printf("%u discarded-token arrival pairs, %u wrong\n", rows, errors);
  return errors ? 8 : 0;
}
