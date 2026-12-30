// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define NOINLINE __noinline__
#else
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "ptx_traps.h"
#define NOINLINE __attribute__((noinline))
#endif

using U = uint32_t;
using L = unsigned long long;
constexpr U width = 64, lanes = 128, groups = 128;
struct alignas(16) Page { U word[width]; };
struct Record { U flags[8]; L delta[2]; U same[2], loaded[2]; };
struct Trace { L ptr, base, specific, alias; };
static_assert(sizeof(Record) == 64 && sizeof(Trace) == 32);
#ifdef __CUDACC__
__constant__ Page symbol;
#else
Page symbol;
#endif

__device__ static NOINLINE void classify(const U* ptr, U* out) {
#ifdef NATIVE
  out[0] = __isGlobal(ptr);
  out[1] = __isShared(ptr);
  out[2] = __isLocal(ptr);
  out[3] = __isConstant(ptr);
  out[4] = __isGridConstant(ptr);
  out[5] = __isCtaShared(ptr);
  out[6] = __isClusterShared(ptr);
  out[7] = __isGridConstant(ptr);
#else
#define ASK(index, space) \
  asm volatile("{ .reg .pred p; isspacep." space " p,%1; selp.u32 %0,1,0,p; }" : "=r"(out[index]) : "l"(ptr))
  ASK(0, "global");
  ASK(1, "shared");
  ASK(2, "local");
  ASK(3, "const");
  ASK(4, "param");
  ASK(5, "shared::cta");
  ASK(6, "shared::cluster");
  ASK(7, "param::entry");
#undef ASK
#endif
}

__device__ static NOINLINE void convert(unsigned kind, const U* ptr, const U* start, Record* r, Trace* trace) {
  L first, address, back, first2, address2, back2;
#ifdef NATIVE
#define SPACE(keyword, name, alternate) \
  first = __cvta_generic_to_##keyword(start); \
  address = __cvta_generic_to_##keyword(ptr); \
  back = reinterpret_cast<L>(__cvta_##keyword##_to_generic(address)); \
  first2 = first; address2 = address; back2 = back
#else
#define SPACE(keyword, name, alternate) \
  asm volatile("cvta.to." name ".u64 %0,%1;" : "=l"(first) : "l"(start)); \
  asm volatile("cvta.to." name ".u64 %0,%1;" : "=l"(address) : "l"(ptr)); \
  asm volatile("cvta." name ".u64 %0,%1;" : "=l"(back) : "l"(address)); \
  asm volatile("cvta.to." alternate ".u64 %0,%1;" : "=l"(first2) : "l"(start)); \
  asm volatile("cvta.to." alternate ".u64 %0,%1;" : "=l"(address2) : "l"(ptr)); \
  asm volatile("cvta." alternate ".u64 %0,%1;" : "=l"(back2) : "l"(address2))
#endif
  switch (kind) {
    case 0: SPACE(global, "global", "global"); break;
    case 1: SPACE(shared, "shared", "shared::cta"); break;
    case 2: SPACE(local, "local", "local"); break;
    case 3: SPACE(constant, "const", "const"); break;
    case 4: SPACE(grid_constant, "param", "param::entry"); break;
    default: SPACE(shared, "shared", "shared::cluster"); break;
  }
#undef SPACE
  r->delta[0] = address - first;
  r->delta[1] = address2 - first2;
  r->same[0] = back == reinterpret_cast<L>(ptr);
  r->same[1] = back2 == reinterpret_cast<L>(ptr);
  r->loaded[0] = *reinterpret_cast<const U*>(back);
  r->loaded[1] = *reinterpret_cast<const U*>(back2);
  *trace = {reinterpret_cast<L>(ptr), first, address, address2};
}

__global__ void sweep(const Page* source, Record* out, Trace* trace,
#ifdef __CUDACC__
                      const __grid_constant__ Page param
#else
                      const Page& param
#endif
                      ) {
  extern __shared__ __align__(128) U storage[];
  const U thread = threadIdx.x, id = blockIdx.x * blockDim.x + thread;
  Page local;
#ifndef __CUDACC__
  // The host compiler does not emit ptxas's kernel argument or stack layout.
  // Describe the four objects independently of the instructions below.
  using emu::ptx::Region;
  using emu::ptx::Space;
  Region global(Space::global, source, 3 * sizeof(Page));
  Region entry(Space::parameter, &param, sizeof(Page), 32);
  Region constants(Space::constant, &symbol, sizeof(Page));
  Region frame(Space::local, &local, sizeof(Page), 0xfffdc0 - sizeof(Page));
#endif
  for (U j = 0; j < width; ++j) local.word[j] = source[1].word[j] ^ id;
  if (thread < width) storage[thread] = source[2].word[thread] ^ blockIdx.x;
  __syncthreads();
  for (U k = 0; k < 6; ++k) {
    const U choice = (id * 5 + k) % 6;
    const U* begin = choice == 0 ? source[0].word : choice == 2 ? local.word :
                     choice == 3 ? symbol.word : choice == 4 ? param.word : storage;
    const U offset = (id * 37 + choice * 5) & (width - 1);
    const U* ptr = begin + offset;
    const U row = id * 6 + choice;
    classify(ptr, out[row].flags);
    convert(choice, ptr, begin, &out[row], &trace[row]);
  }
}
#ifndef __CUDACC__
alignas(128) thread_local U storage[32768];
#endif
template<class T> void save(const char* name, const std::vector<T>& data) {
  FILE* f = fopen(name, "wb");
  if (!f || fwrite(data.data(), sizeof(T), data.size(), f) != data.size() || fclose(f)) std::exit(2);
}
#ifdef __CUDACC__
static void check(cudaError_t v) {
  if (v == cudaSuccess) return;
  fprintf(stderr, "%s\n", cudaGetErrorString(v));
  std::exit(3);
}
#endif
int main() {
  std::vector<Page> table(5);
  std::vector<Record> answers(groups * lanes * 6);
  std::vector<Trace> details(answers.size());
  U seed = 0x7f10001;
  for (auto& page : table) for (U& v : page.word) {
    seed ^= seed >> 13;
    seed ^= seed << 17;
    seed ^= seed >> 5;
    v = seed;
  }
  save("probe.in", table);
  const Page& param = table[4];
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
  Page* in;
  Record* result;
  Trace* raw;
  check(cudaMalloc(&in, 3 * sizeof(Page)));
  check(cudaMalloc(&result, answers.size() * sizeof(Record)));
  check(cudaMalloc(&raw, details.size() * sizeof(Trace)));
  check(cudaMemcpyToSymbol(symbol, &table[3], sizeof(Page)));
  check(cudaMemcpy(in, table.data(), 3 * sizeof(Page), cudaMemcpyHostToDevice));
  sweep<<<groups,lanes,sizeof(Page)>>>(in, result, raw, param);
  check(cudaGetLastError());
  check(cudaMemcpy(answers.data(), result, answers.size() * sizeof(Record), cudaMemcpyDeviceToHost));
  check(cudaMemcpy(details.data(), raw, details.size() * sizeof(Trace), cudaMemcpyDeviceToHost));
  check(cudaFree(in));
  check(cudaFree(result));
  check(cudaFree(raw));
#else
  symbol = table[3];
  emu::shared_region(storage, sizeof(storage));
  emu::run_grid(groups, lanes, sizeof(Page), [&] { sweep(table.data(), answers.data(), details.data(), param); });
#endif
  save("probe.out", answers);
  save("probe.trace", details);
}
