// SPDX-License-Identifier: Apache-2.0
// One block, two warps per trial. Each address has only one access width.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "words.h"
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#define CUDA_EMU_ATOMICS
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif

namespace {
constexpr U groups = 2048;
struct Block {
  U128 exch, cas, payload;
  U total, reduction;
  L guard;
};
struct Row {
  U128 exch, cas, observed;
  U prior, lane;
  L guard;
};
struct History { Block final_word; Row events[threads]; };
static_assert(threads == 64 && sizeof(Block) == 64 && sizeof(Row) == 64 && sizeof(History) == 4160);

#define ACCESS(scope) \
  asm volatile("atom.add.relaxed." scope ".u32 %0,[%1],%2;" \
               : "=r"(r.prior) : "l"(&s->total), "r"(1u) : "memory"); \
  asm volatile("atom.exch.relaxed." scope ".b128 %0,[%1],%2;" \
               : "=q"(r.exch) : "l"(&s->exch), "q"(token) : "memory"); \
  asm volatile("atom.cas.relaxed." scope ".b128 %0,[%1],%2,%3;" \
               : "=q"(r.cas) : "l"(&s->cas), "q"(empty), "q"(token) : "memory"); \
  asm volatile("st.relaxed." scope ".b128 [%0],%1;" :: "l"(&s->payload), "q"(token) : "memory"); \
  asm volatile("ld.relaxed." scope ".b128 %0,[%1];" \
               : "=q"(r.observed) : "l"(&s->payload) : "memory")

__device__ static U128 stamp(U group, U id) {
  L word = (L(0x9de1869d) << 32) ^ (L(group) << 16) ^ id;
  return (U128(~word) << 64) | word;
}

__device__ static Row update(Block* s, U group, U lane) {
  const U128 token = stamp(group, lane);
  const U128 empty = stamp(group, threads);
  Row r;
  r.lane = lane;
  r.guard = L(token) ^ 0xa57dc272b7461003ull;
  switch (group & 3) {
    case 0: ACCESS("cta"); break;
    case 1: ACCESS("cluster"); break;
    case 2: ACCESS("gpu"); break;
    default: ACCESS("sys"); break;
  }
  U clear = ~(1u << (lane % 32));
  asm volatile("red.and.relaxed.cta.b32 [%0],%1;" :: "l"(&s->reduction), "r"(clear) : "memory");
  return r;
}
#undef ACCESS

__global__ void histories(Block* work, History* out, U mode) {
#ifdef __CUDACC__
  extern __shared__ __align__(16) Block shared[];
#else
  auto* shared = reinterpret_cast<Block*>(emu::B.sm);
#endif
  const U group = blockIdx.x, lane = threadIdx.x;
  Block* s = (group & 4) ? shared : work + group;
  const U128 empty = stamp(group, threads);
  if (!lane) *s = Block{empty, empty, empty, 0xffffffe0u + (group % 31), ~0u, L(empty)};
  __syncthreads();
  Row record{};
  if (!mode) {
    record = update(s, group, lane);
  } else {
    for (U j = 0; j != threads; ++j) {
      const U selected = mode == 1 ? j : ((group * 37 + 29 * j) % threads);
      if (lane == selected) record = update(s, group, lane);
      __syncthreads();
    }
  }
  out[group].events[lane] = record;
  __syncthreads();
  if (!lane) out[group].final_word = *s;
}

#ifdef __CUDACC__
void check(cudaError_t v) {
  if (v == cudaSuccess) return;
  std::fprintf(stderr, "%s\n", cudaGetErrorString(v));
  std::exit(2);
}
#endif
}  // namespace

int main() {
  std::vector<History> answers(groups);
  const size_t size = sizeof(History) * groups;
#ifdef __CUDACC__
  cudaDeviceProp property{};
  check(cudaGetDeviceProperties(&property, 0));
  if (property.major != 12 || property.minor != 1 || !std::strstr(property.name, "GB10")) return 2;
  Block* work;
  History* result;
  check(cudaMalloc(&work, groups * sizeof(Block)));
  check(cudaMalloc(&result, size));
#else
  alignas(128) static unsigned char backing[8192];
  emu::shared_region(backing, sizeof(backing));
  std::vector<Block> work(groups);
#endif
  const char* names[] = {"concurrent.out", "turns.out", "permuted.out"};
  for (U mode = 0; mode < 3; ++mode) {
#ifdef __CUDACC__
    histories<<<groups, threads, sizeof(Block)>>>(work, result, mode);
    check(cudaGetLastError());
    check(cudaMemcpy(answers.data(), result, size, cudaMemcpyDeviceToHost));
#else
    std::memset(answers.data(), 0xab, size);
    emu::run_grid(dim3(groups), dim3(threads), sizeof(Block), [&] { histories(work.data(), answers.data(), mode); });
#endif
    FILE* f = std::fopen(names[mode], "wb");
    if (!f || std::fwrite(answers.data(), 1, size, f) != size || std::fclose(f)) return 3;
    std::printf("%s: %zu bytes\n", names[mode], size);
  }
#ifdef __CUDACC__
  check(cudaFree(work));
  check(cudaFree(result));
#endif
}
