// SPDX-License-Identifier: Apache-2.0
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
using H = uint16_t;
using L = uint64_t;
using Words = std::vector<U>;
constexpr U rows = 1u << 20;
#ifdef NATIVE
constexpr U cols = 11;
#else
constexpr U cols = 37;
#endif

__global__ void approximate(const U* input, U* output) {
  const U i = blockIdx.x * blockDim.x + threadIdx.x;
  const U* p = input + 4 * i;
  const float x = __uint_as_float(p[0]), y = __uint_as_float(p[1]);
  U* out = output + cols * i;
#ifdef NATIVE
  out[0] = __float_as_uint(__sinf(x));
  out[1] = __float_as_uint(__cosf(x));
  out[2] = __float_as_uint(__sin2pif(x));
  out[3] = __float_as_uint(__cos2pif(x));
  float s, c;
  __sincos2pif(x, &s, &c);
  out[4] = __float_as_uint(s);
  out[5] = __float_as_uint(c);
  out[6] = __float_as_uint(__fdividef(x, y));
  out[7] = __float_as_uint(fdividef(x, y));
  out[8] = __float_as_uint(__log2f(x));
  out[9] = __float_as_uint(__tanhf(x));
  out[10] = __float_as_uint(rsqrtf(x));
#else
  float a;
#define UNARY(K, OP) \
  asm volatile(OP " %0,%1;" : "=f"(a) : "f"(x)); \
  out[K] = __float_as_uint(a)
  UNARY(0, "sin.approx.f32");
  UNARY(1, "sin.approx.ftz.f32");
  UNARY(2, "sin.approx.2pi.ftz.f32");
  UNARY(3, "cos.approx.f32");
  UNARY(4, "cos.approx.ftz.f32");
  UNARY(5, "cos.approx.2pi.ftz.f32");
  UNARY(6, "ex2.approx.f32");
  UNARY(7, "ex2.approx.ftz.f32");
  UNARY(8, "lg2.approx.f32");
  UNARY(9, "lg2.approx.ftz.f32");
  UNARY(10, "tanh.approx.f32");
  UNARY(11, "rcp.approx.f32");
  UNARY(12, "rcp.approx.ftz.f32");
  UNARY(13, "rsqrt.approx.f32");
  UNARY(14, "rsqrt.approx.ftz.f32");
  UNARY(15, "sqrt.approx.f32");
  UNARY(16, "sqrt.approx.ftz.f32");
#undef UNARY
#define DIV(K, OP) \
  asm volatile(OP " %0,%1,%2;" : "=f"(a) : "f"(x), "f"(y)); \
  out[K] = __float_as_uint(a)
  DIV(17, "div.approx.f32");
  DIV(18, "div.approx.ftz.f32");
  DIV(19, "div.full.f32");
  DIV(20, "div.full.ftz.f32");
  // Native fdividef remains a rounded divide in both of the compiler
  // modes in this test. Use these two forms as the native controls.
  DIV(35, "div.rn.f32");
  DIV(36, "div.rn.ftz.f32");
#undef DIV
  L raw = L(p[2]) << 32 | p[3];
  double arg, d;
  memcpy(&arg, &raw, 8);
#define DOUBLE_OP(K, OP) \
  asm volatile(OP " %0,%1;" : "=d"(d) : "d"(arg)); \
  memcpy(&raw, &d, 8); \
  out[K] = U(raw >> 32); \
  out[K + 1] = U(raw)
  DOUBLE_OP(21, "rcp.approx.ftz.f64");
  DOUBLE_OP(23, "rsqrt.approx.ftz.f64");
  DOUBLE_OP(25, "rsqrt.approx.f64");
#undef DOUBLE_OP
  const H left = H(i), right = H((i * 40503u + 0x97e3u) ^ (i >> 16));
  const U packed = U(left) | (U(right) << 16);
  H l, r;
  U pair;
#define LOW(K, OP) \
  asm volatile(OP " %0,%1;" : "=h"(l) : "h"(left)); \
  asm volatile(OP " %0,%1;" : "=h"(r) : "h"(right)); \
  asm volatile(OP "x2 %0,%1;" : "=r"(pair) : "r"(packed)); \
  out[K] = U(l) | (U(r) << 16); \
  out[K + 1] = pair
  LOW(27, "tanh.approx.f16");
  LOW(29, "tanh.approx.bf16");
  LOW(31, "ex2.approx.f16");
  LOW(33, "ex2.approx.ftz.bf16");
#undef LOW
#endif
}

static U step(U& state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

static Words inputs(bool hold) {
  U seed = hold ? 0xc2467931u : 0x0329b574u;
  constexpr U edge[] = {
    0, 1, 2, 0x003fffff, 0x00400000, 0x00400001, 0x007ffffe, 0x007fffff,
    0x00800000, 0x00800001, 0x00800002, 0x00ffffff, 0x0c800000, 0x32000000, 0x337fffff, 0x35000000,
    0x3e800000, 0x3f000000, 0x3f7fffff, 0x3f800000, 0x3f800001, 0x40000000, 0x43000000, 0x7e7fffff,
    0x7e800000, 0x7e800001, 0x7effffff, 0x7f000000, 0x7f7fffff, 0x7f800000, 0x7f800001, 0x7fc12345
  };
  Words in(4 * rows);
  for (U i = 0; i < rows; ++i) {
    U* p = in.data() + 4 * i;
    for (U j = 0; j < 4; ++j) p[j] = step(seed);
    const U group = i >> 16, sign = (i >> 15 & 1u) << 31;
    if (hold) {
      // Disjoint random stream. Bias towards separately rounded scale
      // factors, edge exponents in the double refinement and angle reduction.
      if (group < 2) {
        p[0] = (p[0] & 0x80000000u) | (0x3f800000u + (i & 65535u) - 32768);
        p[1] = (p[1] & 0x80000000u) | (0x7e800000u + (i & 65535u) - 32768 + group);
      } else if (group < 4) {
        p[0] = (p[0] & 0x807fffffu) | (group == 2 ? 0x00800000u : 0u);
        p[1] = (p[1] & 0x807fffffu) | (i % 3 == 0 ? 0x00800000u : 0u);
      } else if (group < 6) {
        p[1] = (p[1] & 0x807fffffu) | 0x7e800000u;
        p[0] = (p[0] & 0x807fffffu) | 0x3f800000u;
      } else if (group == 6) {
        p[0] = (p[0] & 0x807fffffu) | ((i % 32 + 120) << 23);
      } else if (group == 7) {
        p[0] = (p[0] & 0x80000000u) | (0x42c00000u + (p[0] & 0x7fffffu));
      }
      if (group < 8) {
        constexpr U heads[] = {0, 1, 2, 1022, 1023, 1024, 2045, 2046};
        p[2] = (p[2] & 0xfffffu) | (heads[group] << 20);
      } else if (group == 8) {
        p[2] = (p[2] & 0x80000000u) | 0x7ff00000u;
      } else if (group == 9) {
        p[2] = p[2] & 0x80000000u;
      }
    } else if (group < 3) {
      p[0] = (i << 16) + group - 1;
      p[1] = edge[(i >> 4) % 32] | (i & 1) << 31;
      p[2] = i << 16;
      p[3] = group == 0 ? 0u : group == 1 ? 1u : ~0u;
    } else if (group == 3) {
      p[0] = edge[i % 32] | ((i >> 5) & 1u) << 31;
      p[1] = edge[(i >> 6) % 32] | ((i >> 11) & 1u) << 31;
      p[2] = (p[2] & 0x800fffffu) | (i % 8 == 0 ? 0x7ff00000u : 0u);
    } else if (group < 6) {
      p[1] = sign | ((group == 4 ? 0x00800000u : 0x7e800000u) + (i & 32767u) - 16384);
      p[0] = (p[0] & 0x807fffffu) | (i % 2 ? 0x00800000u : 0x7e800000u);
    } else if (group == 6) {
      p[0] &= 0x807fffffu;
      p[1] &= 0x807fffffu;
    } else if (group == 7) {
      p[0] = sign | (0x42fc0000u + (i & 32767u) - 16384);
      p[1] |= 0x7f000000u;
    } else if (group == 8) {
      p[0] = sign | (0x3f800000u + (i & 32767u) - 16384);
      p[2] = (p[2] & 0x000fffffu) | ((i % 2 ? 1023u : 1024u) << 20);
    }
  }
  return in;
}

static void save(const char* path, const Words& data) {
  FILE* f = fopen(path, "wb");
  if (!f || fwrite(data.data(), sizeof(U), data.size(), f) != data.size() || fclose(f)) std::exit(2);
}
#ifdef __CUDACC__
static void check(cudaError_t v) {
  if (v != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(v));
    std::exit(3);
  }
}
#else
alignas(128) static thread_local U scratch[2048];
#endif

int main(int argc, char** argv) {
  const bool hold = argc == 2 && !strcmp(argv[1], "--holdout");
  if (argc != 1 && !hold) return 4;
  Words in = inputs(hold), out(rows * cols, 0xcacacaca);
  save(hold ? "b.in" : "a.in", in);
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 5;
  U *x, *y;
  check(cudaMalloc(&x, in.size() * 4));
  check(cudaMalloc(&y, out.size() * 4));
  check(cudaMemcpy(x, in.data(), in.size() * 4, cudaMemcpyHostToDevice));
  check(cudaMemset(y, 0xca, out.size() * 4));
  approximate<<<rows / 256, 256>>>(x, y);
  check(cudaGetLastError());
  check(cudaMemcpy(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost));
  check(cudaFree(x));
  check(cudaFree(y));
#else
  emu::shared_region(scratch, sizeof(scratch));
  emu::run_grid(rows / 256, 256, 0, [&] { approximate(in.data(), out.data()); });
#endif
#ifdef NATIVE
  save(hold ? "native-b.out" : "native-a.out", out);
#else
  save(hold ? "b.out" : "a.out", out);
#endif
}
