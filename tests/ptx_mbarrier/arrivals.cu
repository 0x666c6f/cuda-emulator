// SPDX-License-Identifier: Apache-2.0
// Observe only wait predicates, legal pending counts and copied values.
// Barrier objects and tokens are opaque. No integer alias of a live object.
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
  U count, drop, small, take;
};
struct Output {
  U pre, current, complete, initial, after, phase0, parity0, phase1, parity1, phase2, parity2;
};
static_assert(sizeof(Input) == 16 && sizeof(Output) == 44);
constexpr U width = 128, rows = 1u << 20, smallRows = 1u << 16;
constexpr U tiles = 64, words = width * tiles * 4, generations = 3;
constexpr U bytes = (width + 1) * 2 * sizeof(L);

#define SLOT(P) "r"((uint32_t)__cvta_generic_to_shared(P))
__device__ void setup(L* p, U n) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: SLOT(p), "r"(n) : "memory");
}
__device__ void done(L* p) {
  asm volatile("mbarrier.inval.shared.b64 [%0];" :: SLOT(p) : "memory");
}

__global__ void counts(const Input* in, Output* out) {
  extern __shared__ __align__(128) L storage[];
  const U slot = threadIdx.x, id = blockIdx.x * width + slot;
  L* p = storage + slot;
  const Input a = in[id];
  Output r{};
  setup(p, a.count);
  if (a.count > 1) {
    if (a.drop) {
      asm volatile("{ .reg .b64 s; .reg .pred %%p;"
                   "mbarrier.arrive_drop.noComplete.shared.b64 s, [%2], %3;"
                   "mbarrier.pending_count.b64 %0, s;"
                   "mbarrier.test_wait.shared.b64 %%p, [%2], s;"
                   "selp.b32 %1, 1, 0, %%p; }"
                   : "=r"(r.pre), "=r"(r.current) : SLOT(p), "r"(1u) : "memory");
    } else {
      asm volatile("{ .reg .b64 s; .reg .pred ready;"
                   "mbarrier.arrive.noComplete.shared.b64 s, [%2], %3;"
                   "mbarrier.pending_count.b64 %0, s;"
                   "mbarrier.test_wait.shared.b64 ready, [%2], s;"
                   "selp.b32 %1, 1, 0, ready; }"
                   : "=r"(r.pre), "=r"(r.current) : SLOT(p), "r"(1u) : "memory");
    }
  }
  asm volatile("{ .reg .b64 s; .reg .pred ready;"
               "mbarrier.arrive.shared.b64 s, [%1];"
               "mbarrier.test_wait.shared.b64 ready, [%1], s;"
               "selp.b32 %0, 1, 0, ready; }"
               : "=r"(r.complete) : SLOT(p) : "memory");
  done(p);
  out[id] = r;
}

// Three generations, with both a counted drop and a unit drop.
__global__ void phases(const Input* in, Output* out) {
  extern __shared__ __align__(128) L storage[];
  const U slot = threadIdx.x, id = blockIdx.x * width + slot;
  L* p = storage + slot;
  Input a = in[id];
  Output r = out[id];
  const U left = a.small - a.take;
  setup(p, a.small);
  asm volatile("{ .reg .b64 s;"
               "mbarrier.arrive_drop.noComplete.shared.b64 s, [%1], %2;"
               "mbarrier.pending_count.b64 %0, s; }"
               : "=r"(r.initial) : SLOT(p), "r"(a.take) : "memory");
  asm volatile("{ .reg .b64 s;"
               "mbarrier.arrive.noComplete.shared.b64 s, [%1], %2;"
               "mbarrier.pending_count.b64 %0, s; }"
               : "=r"(r.after) : SLOT(p), "r"(left - 1) : "memory");
  asm volatile("{ .reg .b64 s; .reg .pred ready;"
               "mbarrier.arrive.shared.b64 s, [%1];"
               "mbarrier.try_wait.shared.b64 ready, [%1], s, %2;"
               "selp.b32 %0, 9, 3, ready; }"
               : "=r"(r.phase0) : SLOT(p), "r"(id % 1000) : "memory");
  asm volatile("{ .reg .pred %%p;"
               "mbarrier.test_wait.parity.shared.b64 %%p, [%1], %2;"
               "selp.b32 %0, 8, 2, %%p; }"
               : "=r"(r.parity0) : SLOT(p), "r"(0u) : "memory");
  asm volatile("{ .reg .b64 s; .reg .pred ready;"
               "mbarrier.arrive_drop.shared.b64 s, [%1];"
               "mbarrier.test_wait.shared.b64 ready, [%1], s;"
               "selp.b32 %0, 7, 1, ready; }"
               : "=r"(r.phase1) : SLOT(p) : "memory");
  asm volatile("mbarrier.arrive.shared.b64 _, [%0], %1;" :: SLOT(p), "r"(left - 1) : "memory");
  asm volatile("{ .reg .pred ready;"
               "mbarrier.try_wait.parity.shared.b64 ready, [%1], 1, %2;"
               "selp.b32 %0, 6, 0, ready; }"
               : "=r"(r.parity1) : SLOT(p), "r"(1024u) : "memory");
  asm volatile("{ .reg .b64 s; .reg .pred ready;"
               "mbarrier.arrive.shared.b64 s, [%1], %2;"
               "mbarrier.try_wait.shared.b64 ready, [%1], s;"
               "selp.b32 %0, 5, 0, ready; }"
               : "=r"(r.phase2) : SLOT(p), "r"(left - 1) : "memory");
  asm volatile("{ .reg .pred ready;"
               "mbarrier.try_wait.parity.shared.b64 ready, [%1], 0;"
               "selp.b32 %0, 4, 0, ready; }"
               : "=r"(r.parity2) : SLOT(p) : "memory");
  done(p);
  out[id] = r;
}

__global__ void tracked(const U* in, U* out) {
  extern __shared__ __align__(128) L storage[];
  L* p = storage;
  U* tile = reinterpret_cast<U*>(storage + 2);
  const U tid = threadIdx.x;
  if (!tid) setup(p, width);
  __syncthreads();
  for (U j = 0; j < generations; ++j) {
    const U base = j * words + blockIdx.x * width * 4;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: SLOT(tile + tid * 4), "l"(in + base + tid * 4) : "memory");
    asm volatile("cp.async.mbarrier.arrive.shared.b64 [%0];" :: SLOT(p) : "memory");
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: SLOT(p) : "memory");
    U ready;
    do {
      asm volatile("{ .reg .pred finished;"
                   "mbarrier.try_wait.parity.shared.b64 finished, [%1], %2, %3;"
                   "selp.b32 %0, 1, 0, finished; }"
                   : "=r"(ready) : SLOT(p), "r"(j & 1u), "r"(1024u) : "memory");
    } while (!ready);
    for (U i = 0; i < 4; ++i)
      out[base + tid * 4 + i] = tile[(tid ^ 96u) * 4 + i];
    __syncthreads();
  }
  if (!tid) done(p);
}
#undef SLOT

#ifndef __CUDACC__
alignas(128) thread_local L storage[width * 2 + 2 + 512];
#else
void check(cudaError_t v) {
  if (v == cudaSuccess) return;
  std::fprintf(stderr, "%s\n", cudaGetErrorString(v));
  std::exit(2);
}
#endif
template<class T>
void emit(const char* path, const std::vector<T>& data) {
  auto* f = std::fopen(path, "wb");
  if (!f || std::fwrite(data.data(), sizeof(T), data.size(), f) != data.size() || std::fclose(f)) std::exit(5);
}
}  // namespace

int main(int argc, char**) {
  const bool other = argc == 2;
  std::vector<Input> in(rows);
  std::vector<Output> out(rows);
  std::vector<U> x(words * generations), y(words * generations);
  U seed = other ? 0x6723cdbau : 0x4654a329u;
  auto step = [&]() {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
  };
  for (U i = 0; i < rows; ++i) {
    const U count = other ? (533017u * i + 7919u) & (rows - 1u) : i;
    const U n = 3 + step() % 63;
    in[i] = {count ? count : 1, (count & 1) ^ U(other), n, 1 + step() % (n - 2)};
  }
  for (auto& value : x) value = step();
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  Input* src;
  Output* dst;
  U *from, *to;
  check(cudaMalloc(&src, sizeof(Input) * rows));
  check(cudaMalloc(&dst, sizeof(Output) * rows));
  check(cudaMalloc(&from, x.size() * sizeof(U)));
  check(cudaMalloc(&to, y.size() * sizeof(U)));
  check(cudaMemcpy(src, in.data(), sizeof(Input) * rows, cudaMemcpyHostToDevice));
  check(cudaMemcpy(from, x.data(), x.size() * sizeof(U), cudaMemcpyHostToDevice));
  check(cudaMemset(dst, 0xa5, sizeof(Output) * rows));
  check(cudaMemset(to, 0xa5, y.size() * sizeof(U)));
  counts<<<rows / width, width, bytes>>>(src, dst);
  check(cudaGetLastError());
  phases<<<smallRows / width, width, bytes>>>(src, dst);
  check(cudaGetLastError());
  tracked<<<tiles, width, bytes>>>(from, to);
  check(cudaGetLastError());
  check(cudaMemcpy(out.data(), dst, sizeof(Output) * rows, cudaMemcpyDeviceToHost));
  check(cudaMemcpy(y.data(), to, y.size() * sizeof(U), cudaMemcpyDeviceToHost));
  check(cudaFree(src));
  check(cudaFree(dst));
  check(cudaFree(from));
  check(cudaFree(to));
#else
  emu::shared_region(storage, sizeof(storage));
  std::memset(out.data(), 0xa5, out.size() * sizeof(Output));
  std::memset(y.data(), 0xa5, y.size() * sizeof(U));
  emu::run_grid(dim3(rows / width), dim3(width), bytes, [&] { counts(in.data(), out.data()); });
  emu::run_grid(dim3(smallRows / width), dim3(width), bytes, [&] { phases(in.data(), out.data()); });
  emu::run_grid(dim3(tiles), dim3(width), bytes, [&] { tracked(x.data(), y.data()); });
#endif
  emit("arrivals.in", in);
  emit("arrivals.out", out);
  emit("tiles.in", x);
  emit("tiles.out", y);
  U bad = 0;
  for (U i = 0; i < rows; ++i) {
    const auto& a = in[i];
    Output want{};
    want.pre = a.count > 1 ? a.count : 0;
    want.complete = a.count <= 2;
    if (i < smallRows) {
      want.initial = a.small;
      want.after = a.small - a.take;
      want.phase0 = 9;
      want.parity0 = 8;
      want.phase1 = 1;
      want.parity1 = 6;
      want.phase2 = 5;
      want.parity2 = 4;
    }
    bad += std::memcmp(&want, &out[i], sizeof(want)) != 0;
  }
  for (U i = 0; i < y.size(); ++i) bad += y[i] != x[i ^ (96u * 4)];
  std::printf("counts %u phases %u copied %zu wrong %u\n", rows, smallRows * generations, y.size(), bad);
  return bad ? 9 : 0;
}
