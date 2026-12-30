// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "records.cuh"
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#include "integer.h"
#include "ptx_traps.h"
#endif

namespace {
template <class T, class V>
__device__ T raw(V v) {
  static_assert(sizeof(T) == sizeof(V));
  T result;
  memcpy(&result, &v, sizeof(v));
  return result;
}

__global__ void choose(const Input* in, U* out) {
  for (U i = blockIdx.x * block + threadIdx.x; i < total; i += gridDim.x * block) {
    const U a = U(in[i].x), b = U(in[i].y), c = in[i].z;
    U* z = out + choices_count * i;
#include "choices.inc"
  }
}

#ifndef PICK_NATIVE
#include "moves.cuh"

__global__ void unpack(const Input* in, L* out) {
  for (U i = blockIdx.x * block + threadIdx.x; i < total; i += gridDim.x * block)
    moves(in[i], out + moves_count * i);
}

__global__ void packed(const Input* in, L* out) {
  for (U i = blockIdx.x * block + threadIdx.x; i < total; i += gridDim.x * block) {
    const L x = in[i].x, y = in[i].y;
    const U a = U(x), b = U(y);
    const H u = H(a), v = H(b);
    L* z = out + lanes_count * i;
#include "lanes.inc"
  }
}

// Encode only the five specified binary outcomes. Any other bit pattern
// sets the error bit. A different signed zero is still a fault.
__device__ B encode(U s, U t, U f, U p, U q) {
  if ((s && s != ~0u) || (t && t != ~0u) || (f && f != 0x3f800000u) || p > 1 || q > 1) return 128;
  return B((s != 0) | ((t != 0) << 1) | ((f != 0) << 2) | (p << 3) | (q << 4));
}
__global__ void compare(const Input* in, B* out) {
  for (U i = blockIdx.x * block + threadIdx.x; i < total; i += gridDim.x * block) {
    const L x = in[i].x, y = in[i].y;
    const U a = U(x), b = U(y), control = in[i].z & 1;
    const H u = H(a), v = H(b);
    B* z = out + predicates_count * i;
#include "predicates.inc"
  }
}
#endif

__global__ void exchange(const Input* in, L* out) {
  for (U i = blockIdx.x * block + threadIdx.x; i < total; i += gridDim.x * block) {
    const L word = in[i].x;
    const U mask = (i / 32) & 31;
#ifdef PICK_NATIVE
    const auto v = static_cast<unsigned long long>(word);
    out[2 * i] = L(__shfl_xor_sync(0xffffffffu, v, mask));
    out[2 * i + 1] = raw<L>(__shfl_xor_sync(0xffffffffu, raw<double>(word), mask));
#else
    U a, b;
    asm volatile("mov.b64 {%0,%1},%2;" : "=r"(a), "=r"(b) : "l"(word));
    asm volatile("shfl.sync.bfly.b32 %0,%0,%1,31,0xffffffff;" : "+r"(a) : "r"(mask));
    asm volatile("shfl.sync.bfly.b32 %0,%0,%1,31,0xffffffff;" : "+r"(b) : "r"(mask));
    L answer;
    asm volatile("mov.b64 %0,{%1,%2};" : "=l"(answer) : "r"(a), "r"(b));
    out[2 * i] = answer;
    double d = raw<double>(word);
    asm volatile("{ .reg .b32 l, h; mov.b64 {l,h},%0; "
                 "shfl.sync.bfly.b32 l,l,%1,31,0xffffffff; "
                 "shfl.sync.bfly.b32 h,h,%1,31,0xffffffff; mov.b64 %0,{l,h}; }"
                 : "+d"(d) : "r"(mask));
    out[2 * i + 1] = raw<L>(d);
#endif
  }
}

void input(std::vector<Input>& rows) {
  constexpr L limits[] = {0, 1, 0xffff, 0x7fff, 0x8000, 0x7fffffff, 0x80000000,
      0xffffffff, 0x0000000080000001, 0x7f800000, 0xff800000, 0x7f800001,
      0x7fc015e1, 0xff81a002, 0x7fffffffffffffff, 0x8000000000000000,
      0x7ff0000000000000, 0xfff0000000000000, 0x7ff0000000000001,
      0xfff815e29d385001, 0x000fffffffffffff, 0x8000000000000001, ~L(0)};
  constexpr U n = sizeof(limits) / sizeof(L);
  U seed = 0xa53c6eb7;
  auto random = [&] {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
  };
  for (U i = 0; i < total; ++i) {
    U a = random(), b = random(), c = random(), hi = random(), other = random();
    const U k = i % panel;
    if (i < panel) {
      // Both short lanes see every short word and neither lane has a fixed order.
      a = k | ((k * 17 + 3) << 16);
      b = ((k + 1) & 65535) | ((k * 17 + 2) << 16);
      c = 0x80007fffu + k * 0x10001u;
    } else if (i < 2 * panel) {
      a = (k & 255) * 0x01010101u;
      b = (k >> 8) * 0x01010101u;
    } else if (i < 3 * panel) {
      b = a;
      other = hi;
    } else if (k < 2 * n * n) {
      const L x = limits[k / 2 % n], y = limits[k / 2 / n];
      a = U(x); b = U(y); hi = U(x >> 32); other = U(y >> 32);
      c = (c & ~1u) | (k & 1);
    }
    rows[i] = {(L(hi) << 32) | a, (L(other) << 32) | b, c, 0x4837429bu};
  }
}
template <class T>
void save(const char* name, const std::vector<T>& data) {
  FILE* f = std::fopen(name, "wb");
  if (!f || std::fwrite(data.data(), sizeof(T), data.size(), f) != data.size() || std::fclose(f)) std::exit(5);
  std::printf("%s %zu bytes\n", name, sizeof(T) * data.size());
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
  std::vector<Input> rows(total);
  input(rows);
  save("pick.in", rows);
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  Input* src;
  check(cudaMalloc(&src, total * sizeof(Input)));
  check(cudaMemcpy(src, rows.data(), total * sizeof(Input), cudaMemcpyHostToDevice));
#define LAUNCH(name, T, cols) do { \
  std::vector<T> host(total * (cols)); T* dst; const size_t bytes = sizeof(T) * host.size(); \
  check(cudaMalloc(&dst, bytes)); check(cudaMemset(dst, 0xa5, bytes)); \
  name<<<total / block, block>>>(src, dst); check(cudaGetLastError()); \
  check(cudaMemcpy(host.data(), dst, bytes, cudaMemcpyDeviceToHost)); check(cudaFree(dst)); \
  save(#name ".out", host); \
} while (false)
#else
  alignas(128) static thread_local U shared[4096];
  emu::shared_region(shared, sizeof(shared));
#define LAUNCH(name, T, cols) do { \
  std::vector<T> host(total * (cols)); std::memset(host.data(), 0x5a, host.size() * sizeof(T)); \
  emu::run_grid(dim3(1), dim3(block), 0, [&] { name(rows.data(), host.data()); }); \
  save(#name ".out", host); \
} while (false)
#endif
  LAUNCH(choose, U, choices_count);
  LAUNCH(exchange, L, 2);
#ifndef PICK_NATIVE
  LAUNCH(unpack, L, moves_count);
  LAUNCH(packed, L, lanes_count);
  LAUNCH(compare, B, predicates_count);
#endif
#undef LAUNCH
#ifdef __CUDACC__
  check(cudaFree(src));
#endif
}
