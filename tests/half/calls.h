// SPDX-License-Identifier: Apache-2.0
// Every function of emu/half.h, called once. The same text is compiled against the emulator and, in device.cu, by nvcc for the GPU.
// a, b, c are FP16; A, B, C pairs of them with a, b, c in the low half; s, t FP32; d FP64; p a word of 64 bits. An answer is its bytes in one 64-bit number.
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
inline uint16_t edge(uint32_t i) {
  const uint16_t e[16] = {0, 1, 0x03FF, 0x0400, 0x37FF, 0x3800, 0x3801, 0x3BFF, 0x3C00, 0x3E00, 0x4100, 0x6400, 0x7800, 0x7BFF, 0x7C00, 0x7E01};
  return uint16_t(e[i % 16] | (i / 16 % 2) << 15);
}
// a takes every FP16 in 65,536 inputs, so a function of one FP16 is there whole.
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
    const int e = (in.h[0] >> 10 & 31) + (in.h[2] >> 10 & 31) - 15;
    in.h[4] = uint16_t(((in.h[0] ^ in.h[2] ^ x) & 0x8000) | (e < 0 ? 0 : e > 30 ? 30 : e) << 10 | (x & 1023));
  }
  if (i % 8 != 7) {  // FP32 and FP64 of the size of FP16, most of them at or beside the middle of two
    const uint32_t end[4] = {0x0000, 0x0FFF, 0x1000, 0x1001};
    for (int k = 0; k < 2; ++k)
      in.s[k] = (in.s[k] & 0x80000000) | (100 + (in.s[k] >> 23 & 255) % 46) << 23 | (in.s[k] & 0x007FE000) | (x >> k & 1 ? end[x >> (4 + 2 * k) & 3] : in.s[k] & 0x1FFF);
    in.d = (in.d & 0x8000000000000000) | (996 + (in.d >> 52 & 2047) % 46) << 52 | (in.d & 0x000FFC0000000000) |
           (x & 4 ? (uint64_t(1) << 41) + (x >> 8 & 3) - 1 : x & 8 ? (uint64_t(1) << 41) + (uint64_t((x >> 8 & 3) + 1) << 12) - (uint64_t(2) << 12) : in.d & 0x3FFFFFFFFFF);
  }
  if (i % 3) in.p = (in.p >> (44 + x % 20)) * (x & 16 ? 1 : ~uint64_t(0)) + (x >> 5 & 1);  // integers that FP16 has, or nearly
  return in;
}

#define TO(m) X(__half2int_##m, (a)) X(__half2uint_##m, (a)) X(__half2short_##m, (a)) X(__half2ushort_##m, (a)) X(__half2ll_##m, (a)) X(__half2ull_##m, (a))
#define FROM(m) \
  X(__int2half_##m, (int(p))) X(__uint2half_##m, (unsigned(p))) X(__short2half_##m, (short(p))) X(__ushort2half_##m, ((unsigned short)(p))) \
  X(__ll2half_##m, ((long long)(p))) X(__ull2half_##m, ((unsigned long long)(p)))
#define COMPARED(f) X(__h##f, (a, b)) X(__h##f##2, (A, B)) X(__h##f##2_mask, (A, B)) X(__hb##f##2, (A, B))
#define CALLS                                                                                                                                      \
  X(__float2half, (s)) X(__float2half_rn, (s)) X(__float2half_rz, (s)) X(__float2half_ru, (s)) X(__float2half_rd, (s)) X(__double2half, (d))        \
  X(__half2float, (a)) X(__low2float, (A)) X(__high2float, (A)) X(__half22float2, (A)) X(__float2half2_rn, (s)) X(__floats2half2_rn, (s, t))        \
  X(__float22half2_rn, (make_float2(s, t))) X(__half2char_rz, (a)) X(__half2uchar_rz, (a)) TO(rn) TO(rz) TO(ru) TO(rd) FROM(rn) FROM(rz) FROM(ru) FROM(rd) \
  X(htrunc, (a)) X(hceil, (a)) X(hfloor, (a)) X(hrint, (a)) X(h2trunc, (A)) X(h2ceil, (A)) X(h2floor, (A)) X(h2rint, (A))                            \
  X(make_half2, (a, b)) X(__halves2half2, (a, b)) X(__half2half2, (a)) X(__low2half, (A)) X(__high2half, (A)) X(__low2half2, (A)) X(__high2half2, (A)) \
  X(__lows2half2, (A, B)) X(__highs2half2, (A, B)) X(__lowhigh2highlow, (A)) X(__half_as_short, (a)) X(__short_as_half, (short(p)))                  \
  X(__hadd, (a, b)) X(__hsub, (a, b)) X(__hmul, (a, b)) X(__hadd_rn, (a, b)) X(__hsub_rn, (a, b)) X(__hmul_rn, (a, b))                               \
  X(__hadd_sat, (a, b)) X(__hsub_sat, (a, b)) X(__hmul_sat, (a, b)) X(__hfma, (a, b, c)) X(__hfma_sat, (a, b, c)) X(__hfma_relu, (a, b, c))          \
  X(__hadd2, (A, B)) X(__hsub2, (A, B)) X(__hmul2, (A, B)) X(__hadd2_rn, (A, B)) X(__hsub2_rn, (A, B)) X(__hmul2_rn, (A, B))                         \
  X(__hadd2_sat, (A, B)) X(__hsub2_sat, (A, B)) X(__hmul2_sat, (A, B)) X(__hfma2, (A, B, C)) X(__hfma2_sat, (A, B, C)) X(__hfma2_relu, (A, B, C))    \
  X(__hcmadd, (A, B, C)) X(__hneg, (a)) X(__habs, (a)) X(__hneg2, (A)) X(__habs2, (A)) X(__hisnan, (a)) X(__hisnan2, (A)) X(__hisinf, (a))           \
  X(__hmax, (a, b)) X(__hmin, (a, b)) X(__hmax2, (A, B)) X(__hmin2, (A, B)) X(__hmax_nan, (a, b)) X(__hmin_nan, (a, b)) X(__hmax2_nan, (A, B)) X(__hmin2_nan, (A, B)) \
  COMPARED(eq) COMPARED(ne) COMPARED(le) COMPARED(ge) COMPARED(lt) COMPARED(gt) COMPARED(equ) COMPARED(neu) COMPARED(leu) COMPARED(geu) COMPARED(ltu) COMPARED(gtu)

#define X(f, a) k_##f,
enum Function { CALLS kFunctions };
#undef X
