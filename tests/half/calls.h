// SPDX-License-Identifier: Apache-2.0
// Every function of emu/half.h, or with TEST_BF16 defined of emu/include/cuda_bf16.h, called once. The same text is compiled against the emulator and, in device.cu, by nvcc for the GPU.
// a, b, c are FP16 or BF16; A, B, C pairs of them with a, b, c in the low half; s, t FP32; d FP64; p a word of 64 bits. An answer is its bytes in one 64-bit number.
#pragma once
#include <stdint.h>

struct Input {
  uint16_t h[8];  // a, the high half of A, b, that of B, c, that of C, and two that are not used
  uint32_t s[2];
  uint64_t d, p;
};
inline uint64_t mixed(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
// Zero, the ends of subnormal and normal numbers, 1/2 and 1 with their neighbors, 3/2, 5/2, the first number without a fraction, 32768, the largest, infinity and NaNs. With both signs.
#ifdef TEST_BF16
enum { M = 7, E = 8 };
#else
enum { M = 10, E = 5 };
#endif
enum { ONE = ((1 << (E - 1)) - 1) << M, END = ((1 << E) - 1) << M };
inline uint16_t edge(uint32_t i) {
  const uint16_t e[16] = {0, 1, (1 << M) - 1, 1 << M, ONE - (1 << M) - 1, ONE - (1 << M), ONE - (1 << M) + 1, ONE - 1, ONE, ONE + (1 << (M - 1)), ONE + (5 << (M - 2)), ONE + (M << M), ONE + (15 << M), END - 1, END, END + (1 << (M - 1)) + 1};
  return uint16_t(e[i % 16] | (i / 16 % 2) << 15);
}
// a takes every word in 65,536 inputs, so a function of one number is there whole.
inline Input input(uint64_t i) {
  Input in;
  uint64_t r[6];
  for (int k = 0; k < 6; ++k) r[k] = mixed(6 * i + k + 1);
  for (int k = 0; k < 8; ++k) in.h[k] = uint16_t(r[k / 4] >> 16 * (k % 4));
  in.h[0] = uint16_t(i);
  in.s[0] = uint32_t(r[2]), in.s[1] = uint32_t(r[2] >> 32), in.d = r[3], in.p = r[4];
  for (int k = 1; k < 6; ++k)
    if (r[5] >> 2 * k & 1) in.h[k] = edge(uint32_t(r[5] >> (12 + 5 * k)));
  const uint32_t x = uint32_t(r[5] >> 40);
  if (i % 4 == 1) {  // b beside a, so that sums cancel and comparisons are close
    in.h[2] = uint16_t((in.h[0] ^ (x & 0x8000)) + x % 5 - 2);
  } else if (i % 4 == 2) {  // c beside the product, with the other sign half of the time
    const int top = (1 << E) - 2, e = (in.h[0] >> M & (top + 1)) + (in.h[2] >> M & (top + 1)) - top / 2;
    in.h[4] = uint16_t(((in.h[0] ^ in.h[2] ^ x) & 0x8000) | (e < 0 ? 0 : e > top ? top : e) << M | (x & ((1 << M) - 1)));
  }
  if (i % 8 != 7) {  // FP32 and FP64 of the size of the type, most of them at or beside the middle of two
    const int cut = 23 - M, first = E == 5 ? 100 : 0, sizes = E == 5 ? 46 : 255;
    const uint32_t half = uint32_t(1) << (cut - 1), end[4] = {0, half - 1, half, half + 1};
    for (int k = 0; k < 2; ++k)
      in.s[k] = (in.s[k] & 0x80000000) | (first + (in.s[k] >> 23 & 255) % sizes) << 23 | (in.s[k] & 0x007FFFFF & ~(2 * half - 1)) | (x >> k & 1 ? end[x >> (4 + 2 * k) & 3] : in.s[k] & (2 * half - 1));
    const uint64_t middle = uint64_t(1) << (51 - M), from = E == 5 ? 996 : 880, wide = E == 5 ? 46 : 280;
    in.d = (in.d & 0x8000000000000000) | (from + (in.d >> 52 & 2047) % wide) << 52 | (in.d & 0x000FFFFFFFFFFFFF & ~(2 * middle - 1)) |
           (x & 4 ? middle + (x >> 8 & 3) - 1 : x & 8 ? middle + (uint64_t((x >> 8 & 3) + 1) << 12) - (uint64_t(2) << 12) : in.d & (2 * middle - 1));
  }
  if (i % 3) in.p = (in.p >> (E == 5 ? 44 + x % 20 : x % 64)) * (x & 16 ? 1 : ~uint64_t(0)) + (x >> 5 & 1);  // integers that the type has, or nearly
  return in;
}

#ifdef TEST_BF16
#define NAME(before, after) before##bfloat16##after
#define NAMES(before, after) before##bfloat162##after
#define WIDE X(__bfloat162bfloat162, (a)) X(__bfloat162float, (a)) X(__bfloat1622float2, (A)) X(__bfloat16_as_short, (a)) X(__bfloat16_as_ushort, (a)) X(__short_as_bfloat16, (short(p))) X(__ushort_as_bfloat16, ((unsigned short)(p)))
#else
#define NAME(before, after) before##half##after
#define NAMES(before, after) before##half2##after
#define WIDE X(__half2half2, (a)) X(__half2float, (a)) X(__half22float2, (A)) X(__half_as_short, (a)) X(__half_as_ushort, (a)) X(__short_as_half, (short(p))) X(__ushort_as_half, ((unsigned short)(p)))
#endif
#define CALL(f, a) X(f, a)  // f is put together first
#define Y(before, after, a) CALL(NAME(before, after), a)
#define Z(before, after, a) CALL(NAMES(before, after), a)
#define TO(m) Y(__, 2int_##m, (a)) Y(__, 2uint_##m, (a)) Y(__, 2short_##m, (a)) Y(__, 2ushort_##m, (a)) Y(__, 2ll_##m, (a)) Y(__, 2ull_##m, (a))
#define FROM(m) \
  Y(__int2, _##m, (int(p))) Y(__uint2, _##m, (unsigned(p))) Y(__short2, _##m, (short(p))) Y(__ushort2, _##m, ((unsigned short)(p))) \
  Y(__ll2, _##m, ((long long)(p))) Y(__ull2, _##m, ((unsigned long long)(p)))
#define COMPARED(f) X(__h##f, (a, b)) X(__h##f##2, (A, B)) X(__h##f##2_mask, (A, B)) X(__hb##f##2, (A, B))
#define CALLS \
  Y(__float2, , (s)) Y(__float2, _rn, (s)) Y(__float2, _rz, (s)) Y(__float2, _ru, (s)) Y(__float2, _rd, (s)) Y(__double2, , (d)) \
  WIDE X(__low2float, (A)) X(__high2float, (A)) Z(__float2, _rn, (s)) Z(__floats2, _rn, (s, t)) Z(__float22, _rn, (make_float2(s, t))) \
  Y(__, 2char_rz, (a)) Y(__, 2uchar_rz, (a)) TO(rn) TO(rz) TO(ru) TO(rd) FROM(rn) FROM(rz) FROM(ru) FROM(rd) \
  X(htrunc, (a)) X(hceil, (a)) X(hfloor, (a)) X(hrint, (a)) X(h2trunc, (A)) X(h2ceil, (A)) X(h2floor, (A)) X(h2rint, (A)) \
  Z(make_, , (a, b)) Z(__halves2, , (a, b)) Y(__low2, , (A)) Y(__high2, , (A)) Z(__low2, , (A)) Z(__high2, , (A)) \
  Z(__lows2, , (A, B)) Z(__highs2, , (A, B)) X(__lowhigh2highlow, (A)) \
  X(__hadd, (a, b)) X(__hsub, (a, b)) X(__hmul, (a, b)) X(__hadd_rn, (a, b)) X(__hsub_rn, (a, b)) X(__hmul_rn, (a, b)) \
  X(__hadd_sat, (a, b)) X(__hsub_sat, (a, b)) X(__hmul_sat, (a, b)) X(__hfma, (a, b, c)) X(__hfma_sat, (a, b, c)) X(__hfma_relu, (a, b, c)) \
  X(__hadd2, (A, B)) X(__hsub2, (A, B)) X(__hmul2, (A, B)) X(__hadd2_rn, (A, B)) X(__hsub2_rn, (A, B)) X(__hmul2_rn, (A, B)) \
  X(__hadd2_sat, (A, B)) X(__hsub2_sat, (A, B)) X(__hmul2_sat, (A, B)) X(__hfma2, (A, B, C)) X(__hfma2_sat, (A, B, C)) X(__hfma2_relu, (A, B, C)) \
  X(__hcmadd, (A, B, C)) X(__hneg, (a)) X(__habs, (a)) X(__hneg2, (A)) X(__habs2, (A)) X(__hisnan, (a)) X(__hisnan2, (A)) X(__hisinf, (a)) \
  X(__hmax, (a, b)) X(__hmin, (a, b)) X(__hmax2, (A, B)) X(__hmin2, (A, B)) X(__hmax_nan, (a, b)) X(__hmin_nan, (a, b)) X(__hmax2_nan, (A, B)) X(__hmin2_nan, (A, B)) \
  COMPARED(eq) COMPARED(ne) COMPARED(le) COMPARED(ge) COMPARED(lt) COMPARED(gt) COMPARED(equ) COMPARED(neu) COMPARED(leu) COMPARED(geu) COMPARED(ltu) COMPARED(gtu) \
  X(hsqrt, (a)) X(hrsqrt, (a)) X(hrcp, (a)) X(hlog, (a)) X(hlog2, (a)) X(hlog10, (a)) X(hexp, (a)) X(hexp2, (a)) X(hexp10, (a)) X(hsin, (a)) X(hcos, (a)) X(htanh, (a)) X(__hdiv, (a, b)) \
  X(h2sqrt, (A)) X(h2rsqrt, (A)) X(h2rcp, (A)) X(h2log, (A)) X(h2log2, (A)) X(h2log10, (A)) X(h2exp, (A)) X(h2exp2, (A)) X(h2exp10, (A)) X(h2sin, (A)) X(h2cos, (A)) X(h2tanh, (A)) X(__h2div, (A, B))

#define X(f, a) k_##f,
enum Function { CALLS kFunctions };
#undef X
