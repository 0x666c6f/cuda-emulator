// SPDX-License-Identifier: Apache-2.0
// Every function of emu/integer.h, called once. The same text is compiled against the emulator and, in device.cu, by nvcc for the GPU.
// a, b, c are the words of an input, p and q two of 64 bits. An answer is one 64-bit number, with the predicates in bits 32 and 33.
#pragma once
#include <stdint.h>

struct Input {
  uint32_t a, b, c, d;
};
// Numbers at the edges of 8, 16, 24, 32 and 64 bits against each other, then random ones, some of them with few bits or with near parts.
inline uint32_t edge(uint32_t i) {
  const uint32_t e[] = {0, 1, 2, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x10000, 0x7F7F7F7F, 0x80808080, 0x7FFF7FFF, 0x80008000, 0x80007FFF, 0x007FFFFF, 0x00800000, 0x00FFFFFF,
                        0x01010101, 0x00010001, 0x55555555, 0xAAAAAAAA, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFF00FF00, 0xFFFEFFFE, 0xFEFEFEFE, 0xFFFFFFFE, 0xFFFFFFFF, 31, 32};
  return e[i % 32];
}
inline uint64_t mixed(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
inline Input input(uint64_t i) {
  const uint64_t u = mixed(i * 2 + 1), v = mixed(i * 2 + 2);
  Input in = {uint32_t(u), uint32_t(u >> 32), uint32_t(v), uint32_t(v >> 32)};
  if (i < 4096) return {edge(uint32_t(i)), edge(uint32_t(i >> 5)), edge(uint32_t(i >> 10) * 9 + uint32_t(i)), edge(uint32_t(i >> 7) + 5)};
  if (i % 4 == 1) in.a &= in.c, in.b &= in.d, in.c &= 63u;
  if (i % 4 == 2) in.b = in.a + (in.b & 0x01010101u) - (in.c & 0x01000100u), in.c = in.a ^ (in.d & 0x00010001u);
  if (i % 4 == 3) in.a = edge(uint32_t(u >> 8)), in.c = edge(uint32_t(v >> 8));
  return in;
}

#define PARTS(n)                                                                                                                                        \
  ONE(__vabs##n) ONE(__vabsss##n) ONE(__vneg##n) ONE(__vnegss##n) TWO(__vadd##n) TWO(__vaddss##n) TWO(__vaddus##n) TWO(__vsub##n) TWO(__vsubss##n)       \
  TWO(__vsubus##n) TWO(__vavgs##n) TWO(__vavgu##n) TWO(__vhaddu##n) TWO(__vabsdiffs##n) TWO(__vabsdiffu##n) TWO(__vmaxs##n) TWO(__vmaxu##n)             \
  TWO(__vmins##n) TWO(__vminu##n) TWO(__vsads##n) TWO(__vsadu##n)                                                                                        \
  TWO(__vcmpeq##n) TWO(__vcmpne##n) TWO(__vcmpges##n) TWO(__vcmpgeu##n) TWO(__vcmpgts##n) TWO(__vcmpgtu##n) TWO(__vcmples##n) TWO(__vcmpleu##n)         \
  TWO(__vcmplts##n) TWO(__vcmpltu##n) TWO(__vseteq##n) TWO(__vsetne##n) TWO(__vsetges##n) TWO(__vsetgeu##n) TWO(__vsetgts##n) TWO(__vsetgtu##n)         \
  TWO(__vsetles##n) TWO(__vsetleu##n) TWO(__vsetlts##n) TWO(__vsetltu##n)
#define THREES(f)                                                                                                                                        \
  CALL(f##_s32, uint32_t(f##_s32(int(a), int(b), int(c)))) CALL(f##_s32_relu, uint32_t(f##_s32_relu(int(a), int(b), int(c))))                            \
  CALL(f##_u32, f##_u32(a, b, c)) CALL(f##_u16x2, f##_u16x2(a, b, c)) CALL(f##_s16x2, f##_s16x2(a, b, c)) CALL(f##_s16x2_relu, f##_s16x2_relu(a, b, c))
#define WHICH(f)                                                                                                                                         \
  CALL(f##_s32, (r = uint32_t(f##_s32(int(a), int(b), &h)), r | uint64_t(h) << 32)) CALL(f##_u32, (r = f##_u32(a, b, &h), r | uint64_t(h) << 32))        \
  CALL(f##_s16x2, (r = f##_s16x2(a, b, &h, &l), r | uint64_t(h) << 32 | uint64_t(l) << 33))                                                              \
  CALL(f##_u16x2, (r = f##_u16x2(a, b, &h, &l), r | uint64_t(h) << 32 | uint64_t(l) << 33))
#define ONE(f) CALL(f, f(a))
#define TWO(f) CALL(f, f(a, b))
#define SIGNED2(f) CALL(f, uint32_t(f(int(a), int(b))))
#define LONG long long
#define CALLS                                                                                                                                            \
  CALL(__ffs, uint32_t(__ffs(int(a)))) CALL(__ffsll, uint32_t(__ffsll((LONG)p))) CALL(__popcll, uint32_t(__popcll(p))) CALL(__clzll, uint32_t(__clzll(p))) \
  ONE(__brev) CALL(__brevll, __brevll(p)) CALL(__fns, __fns(a, b & 31u, int(c % 71u) - 35))                                                              \
  CALL(__nv_bswap16, __nv_bswap16((unsigned short)a)) ONE(__nv_bswap32) CALL(__nv_bswap64, __nv_bswap64(p))                                             \
  SIGNED2(__mulhi) TWO(__umulhi) CALL(__mul64hi, uint64_t(__mul64hi((LONG)p, (LONG)q))) CALL(__umul64hi, __umul64hi(p, q)) SIGNED2(__mul24) TWO(__umul24) \
  CALL(__sad, __sad(int(a), int(b), c)) CALL(__usad, __usad(a, b, c)) SIGNED2(__hadd) SIGNED2(__rhadd) TWO(__uhadd) TWO(__urhadd)                        \
  CALL(__dp4a, uint32_t(__dp4a(int(a), int(b), int(c)))) CALL(__dp4a_u, __dp4a(a, b, c))                                                                 \
  CALL(__dp2a_lo, uint32_t(__dp2a_lo(int(a), int(b), int(c)))) CALL(__dp2a_lo_u, __dp2a_lo(a, b, c))                                                     \
  CALL(__dp2a_hi, uint32_t(__dp2a_hi(int(a), int(b), int(c)))) CALL(__dp2a_hi_u, __dp2a_hi(a, b, c))                                                     \
  CALL(__funnelshift_l, __funnelshift_l(a, b, c)) CALL(__funnelshift_lc, __funnelshift_lc(a, b, c))                                                      \
  CALL(__funnelshift_r, __funnelshift_r(a, b, c)) CALL(__funnelshift_rc, __funnelshift_rc(a, b, c))                                                      \
  PARTS(2) PARTS(4)                                                                                                                                      \
  SIGNED2(__vimax_s32_relu) SIGNED2(__vimin_s32_relu) TWO(__vimax_s16x2_relu) TWO(__vimin_s16x2_relu)                                                    \
  THREES(__vimax3) THREES(__vimin3) THREES(__viaddmax) THREES(__viaddmin) WHICH(__vibmax) WHICH(__vibmin)

#define CALL(f, e) k##f,
enum Function { CALLS kFunctions };
#undef CALL
