// SPDX-License-Identifier: Apache-2.0
// Check all exponents of every significand against an independently executed
// device reference at a fixed exponent. OR of XORs detects every bit error.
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
alignas(128) static thread_local uint32_t scratch[2048];
#endif

using U = uint32_t;
using L = uint64_t;
struct Summary {
  U fields[8];
};

#ifndef __CUDACC__
static bool sample;
#endif
// The quick CPU replay selects an odd-stride subset of the full capture.
__device__ U fraction(U i, U mask) {
#ifndef __CUDACC__
  if (sample) return (i * 40503u) & mask;
#endif
  return i;
}

__device__ U root(U bits, bool ftz) {
  const float x = __uint_as_float(bits);
  float r;
  if (ftz) asm volatile("sqrt.approx.ftz.f32 %0,%1;" : "=f"(r) : "f"(x));
  else asm volatile("sqrt.approx.f32 %0,%1;" : "=f"(r) : "f"(x));
  return __float_as_uint(r);
}

__device__ U high(U word, U low, bool rsq, U& tail) {
  const L raw = L(word) << 32 | low;
  L result;
  double x, y;
  memcpy(&x, &raw, 8);
  if (rsq) asm volatile("rsqrt.approx.ftz.f64 %0,%1;" : "=d"(y) : "d"(x));
  else asm volatile("rcp.approx.ftz.f64 %0,%1;" : "=d"(y) : "d"(x));
  memcpy(&result, &y, 8);
  tail |= U(result);
  return U(result >> 32);
}

__global__ void root_periods(Summary* out) {
  const U idx = blockIdx.x * blockDim.x + threadIdx.x;
  const U f = fraction(idx, 0x7fffffu);
  const U even = root(0x3f800000u + f, false);
  const U odd = root(0x40000000u + f, false);
  U keep = 0, ftz = 0, minus = 0, minus_ftz = 0;
#ifdef __CUDACC__
#pragma unroll 1
#endif
  for (U e = 1; e <= 255; ++e) {
    const U x = e << 23 | f;
    const U scaled = (e & 1 ? even : odd) + (((e - 127) >> 1) << 23);
    const U pos = e == 255 ? (f ? 0x7fffffffu : 0x7f800000u) : scaled;
    keep |= root(x, false) ^ pos;
    ftz |= root(x, true) ^ pos;
    minus |= root(x | 0x80000000u, false) ^ 0x7fffffffu;
    minus_ftz |= root(x | 0x80000000u, true) ^ 0x7fffffffu;
  }
  // The earlier sweep captures all exponent-zero values separately.
  U sub = root(f, false);
  U neg = root(f | 0x80000000u, false);
  U sub_ftz = root(f, true) | (root(f | 0x80000000u, true) ^ 0x80000000u);
  out[idx] = {even, odd, sub, neg, keep | ftz, minus, minus_ftz, sub_ftz};
}

__global__ void high_periods(Summary* out) {
  const U idx = blockIdx.x * blockDim.x + threadIdx.x;
  const U f = fraction(idx, 0xfffffu);
  U tail = 0;
  const U rcp = high(0x3ff00000u + f, 0, false, tail);
  const U even = high(0x3ff00000u + f, 0, true, tail);
  const U odd = high(0x40000000u + f, 0, true, tail);
  U pos = 0, neg = 0, r = 0, s = 0;
#ifdef __CUDACC__
#pragma unroll 1
#endif
  for (U e = 0; e < 2048; ++e) {
    const U x = e << 20 | f, low = (x ^ 0x290cdc31u) * 0x27d4eb2du;
    const U scaled = (e & 1 ? even : odd) - (((e - 1023) >> 1) << 20);
    const U inv = rcp - ((e - 1023) << 20);
    const U normal = inv < 0x100000u || inv >= 0x80000000u ? 0u : inv;
    const U special = f ? 0x7fffffffu : 0u;
    const U pr = !e ? 0x7ff00000u : e == 2047 ? special : normal;
    const U nr = (e == 2047 && f) ? special : pr | 0x80000000u;
    const U ps = !e ? 0x7ff00000u : e == 2047 ? special : scaled;
    const U ns = e ? 0x7fffffffu : 0xfff00000u;
    pos |= high(x, low, false, tail) ^ pr;
    neg |= high(x | 0x80000000u, ~low, false, tail) ^ nr;
    r |= high(x, ~low, true, tail) ^ ps;
    s |= high(x | 0x80000000u, low, true, tail) ^ ns;
  }
  out[idx] = {rcp, even, odd, tail, pos, neg, r, s};
}

#ifdef __CUDACC__
static void check(cudaError_t v) {
  if (v != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(v));
    std::exit(1);
  }
}

#endif

int main(int argc, char** argv) {
#ifdef __CUDACC__
  if (argc != 1) return 2;
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 3;
  Summary* y;
  check(cudaMalloc(&y, (1 << 23) * sizeof(Summary)));
#else
  const bool short_run = argc == 2 && !strcmp(argv[1], "--sample");
  if (argc != 1 && !short_run) return 2;
  emu::shared_region(scratch, sizeof(scratch));
#endif
  U wrong = 0;
  for (bool wide : {false, true}) {
    U n = wide ? 1u << 20 : 1u << 23;
#ifndef __CUDACC__
    sample = short_run;
    if (sample) n >>= 10;
#endif
    std::vector<Summary> v(n);
#ifdef __CUDACC__
    check(cudaMemset(y, 0xca, sizeof(Summary) * n));
    if (wide) high_periods<<<n / 256, 256>>>(y);
    else root_periods<<<n / 256, 256>>>(y);
    check(cudaGetLastError());
    check(cudaMemcpy(v.data(), y, sizeof(Summary) * n, cudaMemcpyDeviceToHost));
#else
    memset(v.data(), 0xca, sizeof(Summary) * n);
    emu::run_grid(n / 256, 256, 0, [&] {
      if (wide) high_periods(v.data());
      else root_periods(v.data());
    });
#endif
    const char* file = wide ? "high.out" : "periods.out";
    FILE* f = fopen(file, "wb");
    if (!f || fwrite(v.data(), sizeof(Summary), n, f) != n || fclose(f)) return 4;
    for (U j = wide ? 3 : 4; j < 8; ++j) {
      U hits = 0, diff = 0;
      for (U i = 0; i < n; ++i) {
        hits += v[i].fields[j] != 0;
        diff |= v[i].fields[j];
      }
      printf("%s field %u failed significands %u OR %08x\n", file, j, hits, diff);
      wrong |= diff;
    }
  }
#ifdef __CUDACC__
  check(cudaFree(y));
#endif
  return wrong != 0;
}
