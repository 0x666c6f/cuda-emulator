// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#define CUDA_EMU_ENABLE_CLZ
#include "cuda_builtins.h"
#include "integer.h"
#include "ptx_traps.h"
#endif
#include "count.h"

namespace {
using U = uint32_t;
using L = uint64_t;
using H = uint16_t;
constexpr U panel = 65536, total = 3 * panel, width = 64;
constexpr U native = 20, combinations = 512;
#ifdef PROBE_INVALID
constexpr U extra = 0;
#else
constexpr U extra = 12;
#endif
struct Input {
  L x, y;
  U c, p, n, j, e, guard;
};
struct Logic {
  U plain, both, and_bit, or_bit;
};
static_assert(sizeof(Input) == 40 && sizeof(Logic) == 16);
__global__ void fields(const Input* src, L* dst) {
  for (U id = blockIdx.x * width + threadIdx.x; id < total; id += gridDim.x * width) {
    const Input t = src[id];
    const L x = t.x, y = t.y;
    const U a = U(x), b = U(y), c = t.c, p = t.p, n = t.n, j = t.j, e = t.e;
    const H u = H(a), v = H(b);
    // PTX limits bfe/bfi positions and lengths to 0..255. Preserve the full
    // controls for shifts and masks. The separate device-only probe deliberately
    // violates this limit to check what high control bits actually do.
#ifdef PROBE_INVALID
    const U r = p, s = n;
#else
    const U r = p & 255, s = n & 255;
#endif
    L* z = dst + id * (cases + native + extra);
#include "ops.inc"
    // The CUDA permute intrinsic discards each sign control, unlike raw prmt.
    z += cases;
    z[0] = __brev(a);
    z[1] = __brevll(x);
    z[2] = __popc(a);
    z[3] = __popcll(x);
    z[4] = __clz(a);
    z[5] = __clzll(x);
#ifdef PROBE_INVALID
    z[6] = __fns(a, j, int(e));
#else
    // Ordinary CUDA ranks here. offset.cu compares the extremes with
    // native GB10 independently, without using host __fns as an oracle.
    z[6] = __fns(a, j, int(c % 71) - 35);
#endif
    z[7] = __byte_perm(a, b, c);
    z[8] = __funnelshift_l(a, b, n);
    z[9] = __funnelshift_lc(a, b, n);
    z[10] = __funnelshift_r(a, b, n);
    z[11] = __funnelshift_rc(a, b, n);
    z[12] = U(__dp4a(int(a), int(b), int(c)));
    z[13] = __dp4a(a, b, c);
    z[14] = U(__dp2a_lo(int(a), int(b), int(c)));
    z[15] = __dp2a_lo(a, b, c);
    z[16] = U(__dp2a_hi(int(a), int(b), int(c)));
    z[17] = __dp2a_hi(a, b, c);
    z[18] = __ffs(int(a));
    z[19] = __ffsll(static_cast<long long>(x));
#ifndef PROBE_INVALID
    z += native;
    U both, either, unequal, negated;
    asm volatile("{ .reg .pred p; .reg .pred q; .reg .pred r;"
                 "setp.ne.u32 p, %4, 0; setp.ne.u32 q, %5, 0;"
                 "and.pred r, p, q; selp.b32 %0, 1, 0, r;"
                 "or.pred r, p, q; selp.b32 %1, 1, 0, r;"
                 "xor.pred r, p, q; selp.b32 %2, 1, 0, r;"
                 "not.pred p, p; selp.b32 %3, 1, 0, p; }"
                 : "=r"(both), "=r"(either), "=r"(unequal), "=r"(negated) : "r"(a & 1), "r"(b & 1));
    z[0] = both; z[1] = either; z[2] = unequal; z[3] = negated;
    U value, predicate;
    asm volatile("fns.b32 %0, %1, %2, -1;" : "=r"(value) : "r"(a), "r"(j));
    z[4] = value;
    asm volatile("fns.b32 %0, %1, %2, %3;" : "=r"(value) : "r"(a), "r"(j), "n"(-2));
    z[5] = value;
    asm volatile("fns.b32 %0, %1, %2, -2147483648;" : "=r"(value) : "r"(a), "r"(j));
    z[6] = value;
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0;"
                 "lop3.or.b32 %0|p, %2, %3, 0xffffffff, 0x96, p;"
                 "selp.b32 %1, 1, 0, p; }"
                 : "=r"(value), "=r"(predicate) : "r"(a), "r"(b), "r"(c & 1));
    z[7] = value; z[8] = predicate;
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %3, 0;"
                 "lop3.and.b32 _|p, %1, %2, 0, 192, p;"
                 "selp.u32 %0, 1, 0, p; }"
                 : "=r"(predicate) : "r"(a), "r"(b), "r"(c & 1));
    z[9] = predicate;
    asm volatile("bfi.b32 %0, %1, %2, 7, 9;" : "=r"(value) : "r"(a), "r"(b));
    z[10] = value;
    asm volatile("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(value) : "r"(a), "r"(b), "r"(c));
    z[11] = value;
#endif
  }
}

template <int Lut>
__device__ void table(const Input& t, Logic* dst) {
  const U a = U(t.x), b = U(t.y), c = t.c, q = t.j & 1u;
  U y = a;
  asm volatile("lop3.b32 %0, %0, %1, %2, %3;" : "+r"(y) : "r"(b), "r"(c), "n"(Lut));
  // Deliberately alias predicate input and output. All sources are sampled first.
  U both, and_bit, or_bit;
  asm volatile("{ .reg .pred p; setp.ne.u32 p, %5, 0;"
               "lop3.and.b32 %0|p, %2, %3, %4, %6, p;"
               "selp.b32 %1, 1, 0, p; }"
               : "=r"(both), "=r"(and_bit) : "r"(a), "r"(b), "r"(c), "r"(q), "n"(Lut));
  asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0;"
               "lop3.or.b32 _|p, %1, %2, %3, %5, p;"
               "selp.b32 %0, 1, 0, p; }"
               : "=r"(or_bit) : "r"(a), "r"(b), "r"(c), "r"(q), "n"(Lut));
  *dst = {y, both, and_bit, or_bit};
}

__global__ void truths(const Input* src, Logic* dst) {
  for (U id = blockIdx.x * width + threadIdx.x; id < combinations; id += gridDim.x * width) {
    const Input& arg = src[id];
    Logic* line = dst + id;
#include "tables.inc"
  }
}

void fill(std::vector<Input>& rows) {
  U state = 0x4ab67c31u;
  auto step = [&]() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
  };
  constexpr U steps[] = {0, 1, ~0u, 32, -32u, 33, -33u, 0x80000000u, 0x7fffffffu, 255, -255u, 31, -31u};
  for (U i = 0; i < total; ++i) {
    const U k = i % panel, hi = k >> 8, lo = k & 255;
    U a = step(), b = step(), c = step(), h = step(), d = step();
    U p = lo, n = hi, j = k & 31, e = (k >> 5) % 69 - 34u;
    if (i < panel) {
      // One full 8-by-8 operand grid in each byte position.
      a = lo * 0x01010101u;
      b = hi * 0x01010101u;
      c = k;
    } else if (i < panel * 2) {
      p |= (step() | 0x80000000u) & ~255u;
      n |= (step() | 0x80000000u) & ~255u;
      c = (c & ~65535u) | k;
      e = steps[(k >> 5) % (sizeof(steps) / sizeof(U))];
    } else {
      p = step();
      n = (k & 1) ? step() : (k >> 1) % 129;
      if (k < 256) {
        const L z = k < 64 ? L(1) << k : k < 128 ? ~(L(1) << (k - 64)) : k & 1 ? ~L(0) : 0;
        a = U(z);
        h = U(z >> 32);
      }
      if (k < 1024) c = (k & 2) ? ~0u : (k & 1) ? 0x7fffffffu : 0x80000000u;
    }
    rows[i] = {(L(h) << 32) | a, (L(d) << 32) | b, c, p, n, j, e, 0x13ae99d7u};
  }
}
template <class T>
void emit(const char* name, const std::vector<T>& data) {
  FILE* f = std::fopen(name, "wb");
  if (!f || std::fwrite(data.data(), sizeof(T), data.size(), f) != data.size() || std::fclose(f)) std::exit(5);
}
#ifdef __CUDACC__
void check(cudaError_t code) {
  if (code != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(code));
    std::exit(3);
  }
}
#endif
}  // namespace

int main() {
  std::vector<Input> in(total), args(combinations);
  std::vector<L> out(total * (cases + native + extra));
  std::vector<Logic> lut(256 * combinations);
  fill(in);
  for (U i = 0; i < combinations; ++i) {
    args[i] = in[panel + i / 2];
    args[i].j = i & 1;
    if (i < 16) {
      args[i].x = 0u - ((i >> 3) & 1);
      args[i].y = 0u - ((i >> 2) & 1);
      args[i].c = 0u - ((i >> 1) & 1);
    }
  }
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  Input* src;
  L* dst;
  Logic* result;
  check(cudaMalloc(&src, in.size() * sizeof(Input)));
  check(cudaMalloc(&dst, out.size() * sizeof(L)));
  check(cudaMalloc(&result, lut.size() * sizeof(Logic)));
  check(cudaMemcpy(src, in.data(), in.size() * sizeof(Input), cudaMemcpyHostToDevice));
  check(cudaMemset(dst, 0xa5, out.size() * sizeof(L)));
  fields<<<total / width, width>>>(src, dst);
  check(cudaGetLastError());
  check(cudaMemcpy(out.data(), dst, out.size() * sizeof(L), cudaMemcpyDeviceToHost));
  check(cudaMemcpy(src, args.data(), args.size() * sizeof(Input), cudaMemcpyHostToDevice));
  check(cudaMemset(result, 0xa5, lut.size() * sizeof(Logic)));
  truths<<<combinations / width, width>>>(src, result);
  check(cudaGetLastError());
  check(cudaMemcpy(lut.data(), result, lut.size() * sizeof(Logic), cudaMemcpyDeviceToHost));
  check(cudaFree(src));
  check(cudaFree(dst));
  check(cudaFree(result));
#else
  alignas(128) static thread_local U storage[4096];
  emu::shared_region(storage, sizeof(storage));
  emu::run_grid(dim3(1), dim3(width), 0, [&] { fields(in.data(), out.data()); });
  emu::run_grid(dim3(1), dim3(width), 0, [&] { truths(args.data(), lut.data()); });
#endif
  emit("fields.in", in);
  emit("fields.out", out);
  emit("truths.in", args);
  emit("truths.out", lut);
  std::printf("rows %u fields %u native %u truth rows %zu\n", total, cases, native, lut.size());
}
