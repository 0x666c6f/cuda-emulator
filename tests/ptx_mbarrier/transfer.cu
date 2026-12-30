// SPDX-License-Identifier: Apache-2.0
// Hold the phase open with one missing arrival. Completion of a byte
// transfer cannot change the prior pending count saved in the local state.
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
__device__ inline U at(const void* ptr) { return U(__cvta_generic_to_shared(ptr)); }
#ifdef __CUDACC__
void ok(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(5);
  }
}
#endif
constexpr U rows = 65536, width = 32;
struct Input { U bits[4]; };
struct Output { U pending, seen, received[4]; };
static_assert(sizeof(Input) == 16 && sizeof(Output) == 24);
constexpr U guard = 0xc07fb852u;

__global__ void transfer(const Input* src, Output* dst, U kind) {
#ifdef __CUDACC__
  extern __shared__ __align__(128) unsigned char smem[];
#else
  unsigned char* const smem = emu::B.sm;
#endif
  const U slot = threadIdx.x * 32;
  const U i = blockIdx.x * width + threadIdx.x, n = i + 1;
  const U base = at(smem + slot), bar = at(smem + slot + 8), data = at(smem + slot + 16);
  volatile U* words = reinterpret_cast<U*>(smem + slot + 16);
  for (U j = 0; j < 4; ++j) words[j] = guard + j;
  asm volatile("mbarrier.init.shared.b64 [%0+8], %1;" :: "r"(base), "r"(n + 1) : "memory");
  asm volatile("mbarrier.expect_tx.shared.b64 [%0], %1;" :: "r"(bar), "r"(kind ? 4u : 16u) : "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  U pending, seen;
#define ISSUE(operation, srcarg) \
  asm volatile("{ .reg .b64 state; .reg .pred p;" \
               "mbarrier.arrive.noComplete.shared.b64 state, [%2], %3;" \
               operation \
               "mbarrier.test_wait.shared.b64 p, [%2], state;" \
               "mbarrier.pending_count.b64 %0, state;" \
               "selp.b32 %1, 13, 5, p; }" \
               : "=r"(pending), "=r"(seen) : "r"(bar), "r"(n), "r"(data), srcarg : "memory")
  if (kind == 0) {
    ISSUE("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%4], [%5], 16, [%2];",
          "l"(src + i));
  } else if (kind == 1) {
    ISSUE("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32 [%4], %5, [%2];",
          "r"(src[i].bits[0]));
  } else {
    ISSUE("red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.add.u32 [%4], %5, [%2];",
          "r"(src[i].bits[0]));
  }
#undef ISSUE
  asm volatile("mbarrier.arrive.shared.b64 _, [%0+8];" :: "r"(base) : "memory");
  U done = 0;
  for (U tries = 0; !done && tries < 65536; ++tries) {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1+8], 0;"
                 "selp.b32 %0, 1, 0, p; }" : "=r"(done) : "r"(base) : "memory");
  }
  if (!done) return;
  asm volatile("mbarrier.inval.shared.b64 [%0];" :: "l"(L(bar)) : "memory");
  dst[i].pending = pending;
  dst[i].seen = seen;
  for (U j = 0; j < 4; ++j) dst[i].received[j] = words[j];
}
}  // namespace

int main() {
#ifdef __CUDACC__
  cudaDeviceProp p{};
  ok(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
#endif
  std::vector<Input> input(rows);
  U state = 0x2d20bc51;
  for (auto& row : input) for (U& word : row.bits) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    word = state;
  }
#ifdef __CUDACC__
  Input* src;
  Output* dst;
  ok(cudaMalloc(&src, sizeof(Input) * rows));
  ok(cudaMalloc(&dst, sizeof(Output) * rows));
  ok(cudaMemcpy(src, input.data(), sizeof(Input) * rows, cudaMemcpyHostToDevice));
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeClusterDimension;
  attribute.val.clusterDim.x = attribute.val.clusterDim.y = attribute.val.clusterDim.z = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = rows / width;
  cfg.blockDim = width;
  cfg.dynamicSmemBytes = width * 32;
  cfg.attrs = &attribute;
  cfg.numAttrs = 1;
#else
  alignas(128) static thread_local unsigned char region[16384];
  emu::shared_region(region, sizeof(region));
#endif
  FILE* f = std::fopen("transfer.in", "wb");
  if (!f) return 2;
  if (std::fwrite(input.data(), sizeof(Input), rows, f) != rows) return 3;
  if (std::fclose(f)) return 3;
  f = std::fopen("transfer.out", "wb");
  if (!f) return 2;
  U wrong = 0;
  for (U kind = 0; kind < 3; ++kind) {
    std::vector<Output> got(rows);
#ifdef __CUDACC__
    ok(cudaMemset(dst, 0x56, sizeof(Output) * rows));
    ok(cudaLaunchKernelEx(&cfg, transfer, static_cast<const Input*>(src), dst, kind));
    ok(cudaMemcpy(got.data(), dst, sizeof(Output) * rows, cudaMemcpyDeviceToHost));
#else
    std::memset(got.data(), 0x84, sizeof(Output) * rows);
    emu::run_grid(dim3(rows / width), dim3(width), dim3(1), width * 32, [&] {
      transfer(input.data(), got.data(), kind);
    });
#endif
    U bad_state = 0, bad_word = 0;
    for (U i = 0; i < rows; ++i) {
      bad_state += got[i].pending != i + 2 || got[i].seen != 5;
      for (U j = 0; j < 4; ++j) {
        const U sent = input[i].bits[j];
        const U expected = kind && j ? guard + j : kind == 2 ? guard + sent : sent;
        bad_word += got[i].received[j] != expected;
      }
    }
    std::printf("transfer %u rows %u bad state %u bad data %u\n", kind, rows, bad_state, bad_word);
    wrong += bad_state + bad_word;
    if (std::fwrite(got.data(), sizeof(Output), rows, f) != rows) return 3;
  }
#ifdef __CUDACC__
  ok(cudaFree(dst));
  ok(cudaFree(src));
#endif
  if (std::fclose(f)) return 3;
  return wrong ? 9 : 0;
}
