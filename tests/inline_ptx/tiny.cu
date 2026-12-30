// SPDX-License-Identifier: Apache-2.0
// Holdout for the smallest FP32 answers from scaled E4M3 and BF16 mma.sync.
// Compile the same file with nvcc and with the inline PTX pass. No FP comparisons.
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

using U = uint32_t;
using Buffer = std::vector<U>;
constexpr U cases = 16384, width = 24;
#define INPUT(T) "r"(T[0]), "r"(T[1]), "r"(T[2]), "r"(T[3]), "r"(T[4]), "r"(T[5])
#define ACCUM "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
__global__ void products(const U* in, U* out) {
  const U tid = 32 * blockIdx.x + threadIdx.x;
  const U* x = in + tid * width;
  float c[4];
  for (int j = 0; j < 4; ++j) c[j] = __uint_as_float(x[6 + j]);
  asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
               : ACCUM : INPUT(x), "r"(x[10]), "r"(x[11]));
  for (int j = 0; j < 4; ++j) out[tid * 8 + j] = __float_as_uint(c[j]);
  const U* y = x + 12;
  for (int j = 0; j < 4; ++j) c[j] = __uint_as_float(y[6 + j]);
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : ACCUM : INPUT(y));
  for (int j = 0; j < 4; ++j) out[tid * 8 + 4 + j] = __float_as_uint(c[j]);
}
#undef INPUT
#undef ACCUM

static U state = 0x85e9359b;
static U next() {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}
static U power_e4(int p) { return p < -6 ? U(1) << (p + 9) : U(p + 7) << 3; }
static U power_bf(int p) { return U(p + 127) << 7; }
static U accum(U mode) {
  switch (mode % 8) {
    case 0:
    case 1:
    case 2: return 0;
    case 3: return 0x80000000u;
    case 4: return (next() & 0x80000000u) | 1;
    case 5: return next() & 0x807fffffu;
    case 6: return next() & 0x81ffffffu;
    default: return next();
  }
}

static void generate(U* x, U n, U lane) {
  U* y = x + 12;
  const U t = lane % 4;
  if (n < 4096) {
    // One product ±2^p, alone or with ±2^-147. A negative term at the
    // alignment boundary can thus change the magnitude of the final result.
    const int p = int(n % 64) - 192;
    const U mode = n / 64;
    const bool anchor = mode & 2;
    const int sc = anchor ? -153 : p;
    x[10] = U(127 + sc / 2);
    x[11] = U(127 + sc - sc / 2);
    const U neg = (mode & 1) ? 128 : 0;
    if (!t) {
      // Products outside E4M3's range at this scale are zero in this panel.
      const int q = p - sc;
      if (q >= -18 && q <= 16) {
        x[0] = power_e4(q / 2) | neg;
        x[4] = power_e4(q - q / 2);
      }
      y[0] = power_bf(p / 2) | (neg << 8);
      y[4] = power_bf(p - p / 2);
      if (anchor) {
        x[0] |= (power_e4(3) | ((mode & 4) ? 128 : 0)) << 8;
        x[4] |= power_e4(3) << 8;
        y[0] |= (power_bf(-74) | ((mode & 4) ? 0x8000 : 0)) << 16;
        y[4] |= power_bf(-73) << 16;
      }
      x[1] = x[0];
      y[1] = y[0];
    }
    for (U j = 0; j < 4; ++j) x[6 + j] = y[6 + j] = accum(mode / 8);
    return;
  }
  if (n < 8192) {
    // All 509 finite scale sums. Each tile has one scale sum and
    // the split varies between tiles within the legal range.
    const int sc = int((n - 4096) % 509) - 254;
    const U bound = U(254 - (sc < 0 ? -sc : sc));
    const int sa = (sc < 0 ? 0 : sc) + int(n % (bound + 1));
    x[10] = U(sa);
    x[11] = U(sc + 254 - sa);
  } else {
    x[10] = next() % 48;
    x[11] = 29 + next() % 128;
  }
  for (U j = 0; j < 6; ++j) {
    for (U k = 0; k < 4; ++k) {
      U v = next() & 255;
      if ((v & 127) == 127 && n % 11) v ^= 1;
      if (n % 7 == 0 && t) v = 0;
      x[j] |= v << (8 * k);
    }
    for (U k = 0; k < 2; ++k) {
      U v = next() & 0x807fu;
      if (n % 3 == 0) v |= (j < 4 ? 0u : 60u + next() % 80) << 7;
      else v |= (26 + next() % 52) << 7;
      if (n % 7 == 0 && t) v = 0;
      if (n % 13 == 0) v = next() & 65535;
      y[j] |= v << (16 * k);
    }
  }
  for (U j = 0; j < 4; ++j) x[6 + j] = y[6 + j] = accum(n < 8192 ? (n - 4096) / 509 : n);
}

static void save(const char* name, const Buffer& a) {
  FILE* f = fopen(name, "wb");
  if (!f || fwrite(a.data(), 4, a.size(), f) != a.size() || fclose(f)) std::exit(2);
}
#ifdef __CUDACC__
static void check(cudaError_t v) {
  if (v != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(v));
    std::exit(3);
  }
}
#endif
int main() {
  Buffer in(cases * 32 * width), out(cases * 32 * 8, 0xdeadbeef);
  for (U i = 0; i < cases * 32; ++i) generate(in.data() + i * width, i / 32, i % 32);
  save("tiny.in", in);
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  U *x, *y;
  check(cudaMalloc(&x, 4 * in.size()));
  check(cudaMalloc(&y, 4 * out.size()));
  check(cudaMemcpy(x, in.data(), 4 * in.size(), cudaMemcpyHostToDevice));
  check(cudaMemset(y, 0xee, 4 * out.size()));
  products<<<cases, 32>>>(x, y);
  check(cudaGetLastError());
  check(cudaMemcpy(out.data(), y, 4 * out.size(), cudaMemcpyDeviceToHost));
  check(cudaFree(x));
  check(cudaFree(y));
#else
  alignas(128) static thread_local U storage[4096];
  emu::shared_region(storage, sizeof storage);
  emu::run_grid(cases, 32, 0, [&] { products(in.data(), out.data()); });
#endif
  save("tiny.out", out);
}
