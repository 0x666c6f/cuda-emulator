// SPDX-License-Identifier: Apache-2.0
// CUDA's integer functions with one exact answer for every input. Outside API 1: a file has them when it includes this header.
//
// Bits and products  __ffs __ffsll __popcll __clzll __brev __brevll __fns __nv_bswap16/32/64 __mulhi __umulhi __mul64hi __umul64hi __mul24 __umul24
// Sums               __sad __usad __hadd __rhadd __uhadd __urhadd __dp4a __dp2a_lo __dp2a_hi __funnelshift_l/lc/r/rc
// Two or four parts  __vadd2 to __vsubus4, and __vimax3_s32 to __vibmin_u16x2
//
// __popc and __byte_perm are in cuda_emu.h, __clz is a switch of cuda_builtins.h. The vector dot products require the opt-in CUDA vector types.
#ifndef CUDA_EMULATOR_INTEGER_H
#define CUDA_EMULATOR_INTEGER_H

#include "cuda_emu.h"

namespace emu {
namespace integer {

// Part i of a word: the lanes of an int8_t, uint8_t, int16_t or uint16_t.
template <class T> inline int32_t part(uint32_t v, uint32_t i) { return T(v >> (8 * sizeof(T) * i)); }
template <class T, class F> inline uint32_t parts(F f) {
  constexpr uint32_t bits = 8 * sizeof(T), mask = (1u << bits) - 1u;
  uint32_t out = 0;
  for (uint32_t i = 0; i < 32u / bits; ++i) out |= (uint32_t(f(i)) & mask) << (bits * i);
  return out;
}
template <class T, class F> inline uint32_t map(uint32_t a, F f) {
  return parts<T>([&](uint32_t i) { return f(part<T>(a, i)); });
}
template <class T, class F> inline uint32_t map(uint32_t a, uint32_t b, F f) {
  return parts<T>([&](uint32_t i) { return f(part<T>(a, i), part<T>(b, i)); });
}
template <class T, class F> inline uint32_t map(uint32_t a, uint32_t b, uint32_t c, F f) {
  return parts<T>([&](uint32_t i) { return f(part<T>(a, i), part<T>(b, i), part<T>(c, i)); });
}
template <class T> inline int32_t clamp(int32_t v) {
  constexpr int32_t low = T(-1) < T(0) ? -(1 << (8 * sizeof(T) - 1)) : 0, high = low + (1 << (8 * sizeof(T))) - 1;
  return v < low ? low : v > high ? high : v;
}
inline int32_t distance(int32_t x, int32_t y) { return x > y ? x - y : y - x; }
template <class T> inline uint32_t distances(uint32_t a, uint32_t b) {
  uint32_t sum = 0;
  for (uint32_t i = 0; i < 4u / sizeof(T); ++i) sum += uint32_t(distance(part<T>(a, i), part<T>(b, i)));
  return sum;
}
template <class T> inline T larger(T x, T y) { return x > y ? x : y; }
template <class T> inline T smaller(T x, T y) { return x < y ? x : y; }
template <class A, class B> inline uint32_t dot(uint32_t a, uint32_t b, uint32_t c) {
  for (uint32_t i = 0; i < 4u / sizeof(A); ++i) c += uint32_t(part<A>(a, i)) * uint32_t(part<B>(b, i));
  return c;
}
inline uint64_t high(uint64_t x, uint64_t y) { return uint64_t((unsigned __int128)x * y >> 64); }
inline uint64_t reverse(uint64_t v) {
  uint64_t out = 0;
  for (int i = 0; i < 64; ++i) out |= (v >> i & 1u) << (63 - i);
  return out;
}
inline uint64_t join(uint32_t low, uint32_t high) { return uint64_t(high) << 32 | low; }

}  // namespace integer
}  // namespace emu

/* ---- bits and products ---------------------------------------------------------------------------------------------- */

static inline int __ffs(int v) { return __builtin_ffs(v); }
static inline int __ffsll(long long v) { return __builtin_ffsll(v); }
static inline int __popcll(unsigned long long v) { return __builtin_popcountll(v); }
static inline unsigned int __clzll(unsigned long v) { return v ? unsigned(__builtin_clzl(v)) : 64u; }
static inline unsigned int __brev(unsigned int v) { return uint32_t(emu::integer::reverse(v) >> 32); }
static inline unsigned long long __brevll(unsigned long long v) { return emu::integer::reverse(v); }
static inline unsigned short __nv_bswap16(unsigned short v) { return __builtin_bswap16(v); }
static inline unsigned int __nv_bswap32(unsigned int v) { return __builtin_bswap32(v); }
static inline unsigned long long __nv_bswap64(unsigned long long v) { return __builtin_bswap64(v); }
// The bit that is the |offset|th from base, up or down. CUDA does not define a base of more than 31.
static inline unsigned int __fns(unsigned int mask, unsigned int base, int offset) {
  if (base > 31u) emu::stop("__fns needs a base from 0 to 31");
  if (offset == 0) return mask >> base & 1u ? base : 0xFFFFFFFFu;
  const int step = offset > 0 ? 1 : -1;
  uint32_t left = offset > 0 ? uint32_t(offset) : 0u - uint32_t(offset);
  for (int at = int(base); at >= 0 && at < 32; at += step)
    if ((mask >> at & 1u) && --left == 0) return uint32_t(at);
  return 0xFFFFFFFFu;
}

static inline int __mulhi(int x, int y) { return int(int64_t(x) * y >> 32); }
static inline unsigned int __umulhi(unsigned int x, unsigned int y) { return uint32_t(uint64_t(x) * y >> 32); }
static inline long long __mul64hi(long long x, long long y) { return (long long)((__int128)x * y >> 64); }
static inline unsigned long long __umul64hi(unsigned long long x, unsigned long long y) { return emu::integer::high(x, y); }
static inline int __mul24(int x, int y) {
  const int32_t a = int32_t(uint32_t(x) << 8) >> 8, b = int32_t(uint32_t(y) << 8) >> 8;
  return int(uint32_t(a) * uint32_t(b));
}
static inline unsigned int __umul24(unsigned int x, unsigned int y) { return (x & 0xFFFFFFu) * (y & 0xFFFFFFu); }

/* ---- sums ----------------------------------------------------------------------------------------------------------- */

static inline unsigned int __sad(int x, int y, unsigned int z) { return (x > y ? uint32_t(x) - uint32_t(y) : uint32_t(y) - uint32_t(x)) + z; }
static inline unsigned int __usad(unsigned int x, unsigned int y, unsigned int z) { return (x > y ? x - y : y - x) + z; }
static inline int __hadd(int x, int y) { return int((int64_t(x) + y) >> 1); }
static inline int __rhadd(int x, int y) { return int((int64_t(x) + y + 1) >> 1); }
static inline unsigned int __uhadd(unsigned int x, unsigned int y) { return uint32_t((uint64_t(x) + y) >> 1); }
static inline unsigned int __urhadd(unsigned int x, unsigned int y) { return uint32_t((uint64_t(x) + y + 1u) >> 1); }

static inline int __dp4a(int a, int b, int c) { return int(emu::integer::dot<int8_t, int8_t>(uint32_t(a), uint32_t(b), uint32_t(c))); }
static inline unsigned int __dp4a(unsigned int a, unsigned int b, unsigned int c) { return emu::integer::dot<uint8_t, uint8_t>(a, b, c); }
static inline int __dp2a_lo(int a, int b, int c) { return int(emu::integer::dot<int16_t, int8_t>(uint32_t(a), uint32_t(b), uint32_t(c))); }
static inline unsigned int __dp2a_lo(unsigned int a, unsigned int b, unsigned int c) { return emu::integer::dot<uint16_t, uint8_t>(a, b, c); }
static inline int __dp2a_hi(int a, int b, int c) { return int(emu::integer::dot<int16_t, int8_t>(uint32_t(a), uint32_t(b) >> 16, uint32_t(c))); }
static inline unsigned int __dp2a_hi(unsigned int a, unsigned int b, unsigned int c) { return emu::integer::dot<uint16_t, uint8_t>(a, b >> 16, c); }
#ifdef CUDA_EMU_ENABLE_VECTORS
namespace emu {
namespace integer {
template <class V> inline uint32_t dot_bytes(V v) {
  return uint32_t(uint8_t(v.x)) | (uint32_t(uint8_t(v.y)) << 8) |
         (uint32_t(uint8_t(v.z)) << 16) | (uint32_t(uint8_t(v.w)) << 24);
}
template <class V> inline uint32_t dot_shorts(V v) {
  return uint32_t(uint16_t(v.x)) | (uint32_t(uint16_t(v.y)) << 16);
}
}  // namespace integer
}  // namespace emu

static inline int __dp4a(char4 a, char4 b, int c) {
  return __dp4a(int(emu::integer::dot_bytes(a)), int(emu::integer::dot_bytes(b)), c);
}
static inline unsigned int __dp4a(uchar4 a, uchar4 b, unsigned int c) {
  return __dp4a(emu::integer::dot_bytes(a), emu::integer::dot_bytes(b), c);
}
static inline int __dp2a_lo(short2 a, char4 b, int c) {
  return __dp2a_lo(int(emu::integer::dot_shorts(a)), int(emu::integer::dot_bytes(b)), c);
}
static inline unsigned int __dp2a_lo(ushort2 a, uchar4 b, unsigned int c) {
  return __dp2a_lo(emu::integer::dot_shorts(a), emu::integer::dot_bytes(b), c);
}
static inline int __dp2a_hi(short2 a, char4 b, int c) {
  return __dp2a_hi(int(emu::integer::dot_shorts(a)), int(emu::integer::dot_bytes(b)), c);
}
static inline unsigned int __dp2a_hi(ushort2 a, uchar4 b, unsigned int c) {
  return __dp2a_hi(emu::integer::dot_shorts(a), emu::integer::dot_bytes(b), c);
}
#endif


// Without c the shift wraps at 32, with c it stops there.
static inline unsigned int __funnelshift_l(unsigned int lo, unsigned int hi, unsigned int s) { return uint32_t(emu::integer::join(lo, hi) << (s & 31u) >> 32); }
static inline unsigned int __funnelshift_lc(unsigned int lo, unsigned int hi, unsigned int s) { return uint32_t(emu::integer::join(lo, hi) << (s < 32u ? s : 32u) >> 32); }
static inline unsigned int __funnelshift_r(unsigned int lo, unsigned int hi, unsigned int s) { return uint32_t(emu::integer::join(lo, hi) >> (s & 31u)); }
static inline unsigned int __funnelshift_rc(unsigned int lo, unsigned int hi, unsigned int s) { return uint32_t(emu::integer::join(lo, hi) >> (s < 32u ? s : 32u)); }

/* ---- two parts of 16 bits, or four of 8 ----------------------------------------------------------------------------- */

#define CUDA_EMU_1(name, S, e) \
  static inline unsigned int name(unsigned int a) { return emu::integer::map<S>(a, [](int32_t x) { return e; }); }
#define CUDA_EMU_2(name, T, e) \
  static inline unsigned int name(unsigned int a, unsigned int b) { return emu::integer::map<T>(a, b, [](int32_t x, int32_t y) { return e; }); }
#define CUDA_EMU_COMPARE(cc, n, T, op)         \
  CUDA_EMU_2(__vcmp##cc##n, T, x op y ? -1 : 0) \
  CUDA_EMU_2(__vset##cc##n, T, x op y ? 1 : 0)
#define CUDA_EMU_PARTS(n, S, U)                                                        \
  CUDA_EMU_1(__vabs##n, S, x < 0 ? -x : x)                                             \
  CUDA_EMU_1(__vabsss##n, S, emu::integer::clamp<S>(x < 0 ? -x : x))                   \
  CUDA_EMU_1(__vneg##n, S, -x)                                                         \
  CUDA_EMU_1(__vnegss##n, S, emu::integer::clamp<S>(-x))                               \
  CUDA_EMU_2(__vadd##n, U, x + y)                                                      \
  CUDA_EMU_2(__vaddss##n, S, emu::integer::clamp<S>(x + y))                            \
  CUDA_EMU_2(__vaddus##n, U, emu::integer::clamp<U>(x + y))                            \
  CUDA_EMU_2(__vsub##n, U, x - y)                                                      \
  CUDA_EMU_2(__vsubss##n, S, emu::integer::clamp<S>(x - y))                            \
  CUDA_EMU_2(__vsubus##n, U, emu::integer::clamp<U>(x - y))                            \
  CUDA_EMU_2(__vavgs##n, S, (x + y + (x + y >= 0 ? 1 : 0)) >> 1) /* half away from 0 */ \
  CUDA_EMU_2(__vavgu##n, U, (x + y + 1) >> 1)                                          \
  CUDA_EMU_2(__vhaddu##n, U, (x + y) >> 1)                                             \
  CUDA_EMU_2(__vabsdiffs##n, S, emu::integer::distance(x, y))                          \
  CUDA_EMU_2(__vabsdiffu##n, U, emu::integer::distance(x, y))                          \
  CUDA_EMU_2(__vmaxs##n, S, x > y ? x : y)                                             \
  CUDA_EMU_2(__vmaxu##n, U, x > y ? x : y)                                             \
  CUDA_EMU_2(__vmins##n, S, x < y ? x : y)                                             \
  CUDA_EMU_2(__vminu##n, U, x < y ? x : y)                                             \
  CUDA_EMU_COMPARE(eq, n, U, ==)                                                       \
  CUDA_EMU_COMPARE(ne, n, U, !=)                                                       \
  CUDA_EMU_COMPARE(ges, n, S, >=)                                                      \
  CUDA_EMU_COMPARE(geu, n, U, >=)                                                      \
  CUDA_EMU_COMPARE(gts, n, S, >)                                                       \
  CUDA_EMU_COMPARE(gtu, n, U, >)                                                       \
  CUDA_EMU_COMPARE(les, n, S, <=)                                                      \
  CUDA_EMU_COMPARE(leu, n, U, <=)                                                      \
  CUDA_EMU_COMPARE(lts, n, S, <)                                                       \
  CUDA_EMU_COMPARE(ltu, n, U, <)                                                       \
  static inline unsigned int __vsads##n(unsigned int a, unsigned int b) { return emu::integer::distances<S>(a, b); } \
  static inline unsigned int __vsadu##n(unsigned int a, unsigned int b) { return emu::integer::distances<U>(a, b); }
CUDA_EMU_PARTS(2, int16_t, uint16_t)
CUDA_EMU_PARTS(4, int8_t, uint8_t)
#undef CUDA_EMU_PARTS
#undef CUDA_EMU_COMPARE
#undef CUDA_EMU_2
#undef CUDA_EMU_1

/* ---- minimum and maximum of two or three, behind a sum, with ReLU, and with the comparison --------------------------- */

#define CUDA_EMU_RELU(which, pick)                                                                                                                    \
  static inline int __vi##which##_s32_relu(int a, int b) { return emu::integer::larger(emu::integer::pick(a, b), 0); }                                 \
  static inline unsigned int __vi##which##_s16x2_relu(unsigned int a, unsigned int b) {                                                                \
    return emu::integer::map<int16_t>(a, b, [](int32_t x, int32_t y) { return emu::integer::larger(emu::integer::pick(x, y), 0); });                   \
  }
#define CUDA_EMU_THREE(name, tail, both, end)                                                                                                          \
  static inline int name##_s32##tail(int a, int b, int c) {                                                                                            \
    using T [[maybe_unused]] = int32_t;                                                                                                                                \
    const int32_t x = a, y = b, z = c;                                                                                                                 \
    return end(both);                                                                                                                                  \
  }                                                                                                                                                    \
  static inline unsigned int name##_s16x2##tail(unsigned int a, unsigned int b, unsigned int c) {                                                      \
    using T [[maybe_unused]] = int16_t;                                                                                                                                \
    return emu::integer::map<T>(a, b, c, [](int32_t x, int32_t y, int32_t z) { return end(both); });                                                   \
  }
#define CUDA_EMU_THREE_U(name, both)                                                                                                                   \
  static inline unsigned int name##_u32(unsigned int x, unsigned int y, unsigned int z) {                                                              \
    using T [[maybe_unused]] = uint32_t;                                                                                                                                \
    return both;                                                                                                                                       \
  }                                                                                                                                                    \
  static inline unsigned int name##_u16x2(unsigned int a, unsigned int b, unsigned int c) {                                                            \
    using T [[maybe_unused]] = uint16_t;                                                                                                                                \
    return emu::integer::map<T>(a, b, c, [](uint32_t x, uint32_t y, uint32_t z) { return both; });                                                     \
  }
#define CUDA_EMU_SAME(v) (v)
#define CUDA_EMU_ZERO(v) emu::integer::larger<int32_t>((v), 0)
#define CUDA_EMU_PICK3(pick) emu::integer::pick(emu::integer::pick(x, y), z)
#define CUDA_EMU_ADDED(pick) emu::integer::pick<decltype(+z)>(T(uint32_t(x) + uint32_t(y)), z)
// T is the type in which the sum wraps before the comparison.
#define CUDA_EMU_FAMILY(name, both) CUDA_EMU_THREE(name, , both, CUDA_EMU_SAME) CUDA_EMU_THREE(name, _relu, both, CUDA_EMU_ZERO) CUDA_EMU_THREE_U(name, both)
CUDA_EMU_RELU(max, larger)
CUDA_EMU_RELU(min, smaller)
CUDA_EMU_FAMILY(__vimax3, CUDA_EMU_PICK3(larger))
CUDA_EMU_FAMILY(__vimin3, CUDA_EMU_PICK3(smaller))
CUDA_EMU_FAMILY(__viaddmax, CUDA_EMU_ADDED(larger))
CUDA_EMU_FAMILY(__viaddmin, CUDA_EMU_ADDED(smaller))

// The predicate says whether the answer is a, also where both are equal.
#define CUDA_EMU_WHICH(name, op)                                                                                     \
  static inline int name##_s32(int a, int b, bool* first) { return (*first = a op b) ? a : b; }                       \
  static inline unsigned int name##_u32(unsigned int a, unsigned int b, bool* first) { return (*first = a op b) ? a : b; } \
  CUDA_EMU_WHICH_2(name##_s16x2, int16_t, op)                                                                        \
  CUDA_EMU_WHICH_2(name##_u16x2, uint16_t, op)
#define CUDA_EMU_WHICH_2(name, T, op)                                                                                \
  static inline unsigned int name(unsigned int a, unsigned int b, bool* high, bool* low) {                            \
    *high = emu::integer::part<T>(a, 1) op emu::integer::part<T>(b, 1);                                              \
    *low = emu::integer::part<T>(a, 0) op emu::integer::part<T>(b, 0);                                               \
    return emu::integer::map<T>(a, b, [](int32_t x, int32_t y) { return x op y ? x : y; });                          \
  }
CUDA_EMU_WHICH(__vibmax, >=)
CUDA_EMU_WHICH(__vibmin, <=)
#undef CUDA_EMU_WHICH_2
#undef CUDA_EMU_WHICH
#undef CUDA_EMU_FAMILY
#undef CUDA_EMU_ADDED
#undef CUDA_EMU_PICK3
#undef CUDA_EMU_ZERO
#undef CUDA_EMU_SAME
#undef CUDA_EMU_THREE_U
#undef CUDA_EMU_THREE
#undef CUDA_EMU_RELU

#endif
