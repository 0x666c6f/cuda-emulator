// SPDX-License-Identifier: Apache-2.0
// See device_math64.h. The operations of each function are those that nvcc 13.5 makes of it, in their order, since the last bits hang on it.
#define CUDA_EMU_MATH64_LIBRARY
#include "device_math64.h"

#include <math.h>
#include <stdint.h>

#include "approx_unit.h"
#include "arith.h"
#include "ptx_inline.h"
#include "rounding.h"

namespace emu {
namespace math64 {
namespace {

using rounding::F64;
constexpr double kInf = __builtin_inf(), kLn2 = 0x1.62e42fefa39efp-1, kLn2Low = 0x1.abc9e3b39803fp-56;  // the two add up to ln 2
constexpr double kShift = 0x1.8p52;                                                                         // x + kShift has x, rounded, in its low word
constexpr double kPi = 0x1.921fb54442d18p+1, kPiLow = 0x1.1a62633145c07p-53, kHalfPi = 0x1.921fb54442d18p+0;

// One rounding each. The host's own operations, but for NaNs, where a GB10 differs from a host.
inline double add(double a, double b) { const double r = a + b; return r == r ? r : rounding::add<F64, rounding::rn>(a, b); }
inline double mul(double a, double b) { const double r = a * b; return r == r ? r : rounding::mul<F64, rounding::rn>(a, b); }
inline double div(double a, double b) { const double r = a / b; return r == r ? r : rounding::div<F64, rounding::rn>(a, b); }
inline double fma(double a, double b, double c) { const double r = __builtin_fma(a, b, c); return r == r ? r : rounding::fma<F64, rounding::rn>(a, b, c); }
inline double sub(double a, double b) { const double r = a - b; return r == r ? r : rounding::sub<F64, rounding::rn>(a, b); }
inline double turned(double a) { return bits<double>(bits<uint64_t>(a) ^ 1ull << 63); }
inline double neg(double a) { return a == a ? -a : add(a, a); }  // a NaN keeps its sign, as for abs
inline double abs(double a) { return a == a ? __builtin_fabs(a) : add(a, a); }
inline double copysign(double v, double s) { return bits<double>((bits<uint64_t>(v) & ~0ull >> 1) | (bits<uint64_t>(s) >> 63 << 63)); }
inline bool is_nan(double a) { return a != a; }
inline double nan() { return bits<double>(uint64_t(0xFFF8000000000000ull)); }

// The two words of a number. Some comparisons take the upper one as an FP32 number.
inline int32_t high(double a) { return int32_t(bits<uint64_t>(a) >> 32); }
inline uint32_t low(double a) { return uint32_t(bits<uint64_t>(a)); }
inline double words(uint32_t lower, uint32_t upper) { return bits<double>(uint64_t(upper) << 32 | lower); }
inline double times2(double a, int n) { return words(low(a), uint32_t(high(a)) + (uint32_t(n) << 20)); }  // by 2^n, in the bits of the exponent only
inline float upper(double a) { return bits<float>(uint32_t(high(a))); }
inline double power2(int n) { return words(0, (uint32_t(n) << 20) + 0x3FF00000u); }

inline int32_t nearest(double a) { return abs(a) < 0x1p30 ? int32_t(__builtin_rint(a)) : rounding::integer<F64, int, rounding::rn>(a); }
inline int64_t whole(double a) { return abs(a) < 0x1p62 ? int64_t(a) : rounding::integer<F64, long long, rounding::rz>(a); }
inline double to_whole(double a) { return is_nan(a) ? add(a, a) : __builtin_trunc(a); }
inline double to_nearest(double a) { return is_nan(a) ? add(a, a) : __builtin_rint(a); }
template <int N> inline double poly(double x, const double (&c)[N]) {
  double v = c[0];
  for (int i = 1; i < N; ++i) v = fma(v, x, c[i]);
  return v;
}

// The unit's start and the steps that nvcc has after it.
inline double start_rcp(double a) { return ptx::approx::coarse<false>(a); }
inline double start_rsqrt(double a) { return ptx::approx::coarse<true>(a); }
inline double rcp(double a) {
  const double r = start_rcp(a), e = fma(neg(a), r, 1);
  return fma(fma(e, e, e), r, r);
}
inline double root_below(double a) {  // the reciprocal root
  const double r = start_rsqrt(a), e = fma(a, neg(mul(r, r)), 1);
  return fma(fma(e, .375, .5), mul(e, r), r);
}
inline double root(double a) {
  const double r = start_rsqrt(a), h = times2(r, -1), s = mul(a, r), t = fma(fma(s, neg(s), a), h, s);
  return fma(fma(t, neg(t), a), fma(fma(r, neg(t), 1), h, h), t);
}
inline float ex2(float a) { return bits<float>(approx_unit::ex2(bits<uint32_t>(a))); }
inline float lg2(float a) { return bits<float>(approx_unit::lg2(bits<uint32_t>(a))); }

/* ---- exponentials ---- */

inline double exp_poly(double r) { static const double c[] = {0x1.ade1569ce2bdfp-26, 0x1.28af3fca213eap-22, 0x1.71dee62401315p-19, 0x1.a01997c89eb71p-16, 0x1.a01a014761f65p-13,
    0x1.6c16c1852b7afp-10, 0x1.1111111122322p-7, 0x1.55555555502a1p-5, 0x1.5555555555511p-3, 0x1.000000000000bp-1, 1, 1}; return poly(r, c); }
struct Parts { double p; int n; };  // p 2^n
inline Parts exp_parts(double x) {
  const double t = fma(x, 0x1.71547652b82fep+0, kShift), n = add(t, -kShift);
  return {exp_poly(fma(n, -0x1.abc9e3b39803fp-56, fma(n, -0x1.62e42fefa39efp-1, x))), int(low(t))};
}
inline double halves(Parts v) {  // in two steps, for numbers near the ends of the range
  const int n = int(uint32_t(v.n) + (uint32_t(v.n) >> 31)) >> 1;
  return mul(power2(v.n - n), times2(v.p, n));
}
inline double scaled(Parts v, double x, float near, float past) {
  const float a = fabsf(upper(x));
  if (a < near) return times2(v.p, v.n);
  return !(a < past) ? x < 0 ? 0 : add(x, kInf) : halves(v);
}
inline double exp_(double x) { return scaled(exp_parts(x), x, 4.191792964935303f, 4.2275390625f); }
inline double expm1_poly(double r) { static const double c[] = {0x1.1f4076acd15b6p-29, 0x1.af86d8ebd13cdp-26, 0x1.27e5092ba033dp-22, 0x1.71dde6c5f9da1p-19, 0x1.a01a018d034e6p-16,
    0x1.a01a01b3b694p-13, 0x1.6c16c16c1b5ddp-10, 0x1.111111110f74dp-7, 0x1.555555555554dp-5, 0x1.5555555555557p-3, .5}; return fma(mul(r, poly(r, c)), r, r); }

/* ---- logarithms ---- */

struct Split { double m; int e; };  // m 2^e, m from about 0.7 to 1.4. x is a normal number
inline Split split(double x, int e) {
  const uint32_t h = uint32_t(high(x)), m = (h & 0xFFFFFu) | 0x3FF00000u;
  const bool upper_part = m >= 1073127583u;
  return {words(low(x), upper_part ? m - 0x100000u : m), e + int(h >> 20) + upper_part};
}
inline double log_(double x) {
  int e = -1023;
  if (high(x) <= 0xFFFFF) x = mul(x, 0x1p54), e = -1077;
  if (uint32_t(high(x)) - 1u > 0x7FEFFFFEu) return (high(x) & 0x7FFFFFFF) == 0 ? -kInf : fma(x, kInf, kInf);
  const Split s = split(x, e);
  const double f = add(s.m, -1), r = rcp(add(s.m, 1)), u = fma(f, r, mul(f, r)), v = mul(u, u), d = sub(f, u), n = s.e;
  static const double c[] = {0x1.1380b3ae80f1ep-20, 0x1.0ee258b7a8b04p-18, 0x1.3b2669f02676fp-16, 0x1.745cba9ab0956p-14, 0x1.c71c72d1b5154p-12, 0x1.24924923be72dp-9, 0x1.999999999a3c4p-7,
      0x1.5555555555554p-4};
  const double h = fma(n, kLn2, u);
  return add(h, fma(n, kLn2Low, sub(fma(mul(v, poly(v, c)), u, mul(r, fma(neg(u), f, add(d, d)))), sub(fma(n, -kLn2, h), u))));
}
inline double log1p_(double x) {
  const float h = upper(x);
  if (!(h < 1.7916666269302368f) || !(h > -1.6999999284744263f)) return log_(add(x, 1));
  const double q = mul(div(x, add(x, 2)), neg(x)), u = add(x, q), v = mul(u, u);
  static const double c[] = {0x1.372fb2fbe14b5p-20, 0x1.087ffceb2dc44p-18, 0x1.3b9ff890f468cp-16, 0x1.7457efd51baf8p-14, 0x1.c71c8de3ce825p-12, 0x1.249248fa4661fp-9, 0x1.99999999d70c4p-7,
      0x1.5555555555462p-4};
  return add(x, fma(mul(v, poly(v, c)), u, q));
}
// ln x as h + l, for pow and tgamma. x > 0.
struct Double { double h, l; };
inline Double log_double(double x) {
  int e = -1023;
  if (uint32_t(high(x)) >> 20 == 0) x = mul(x, 0x1p54), e -= 54;
  const uint32_t w = uint32_t(high(x)), m = (w & 0x800FFFFFu) | 0x3FF00000u;
  const bool upper_part = m >= 1073127583u;
  const double y = words(low(x), upper_part ? m - 0x100000u : m), n = e + int(w >> 20) + upper_part;
  static const double c[] = {0x1.0f5ff7d2cafe2p-20, 0x1.0f5d241ad3b5ap-18, 0x1.3b20a75488a3fp-16, 0x1.745cde4faecd5p-14, 0x1.c71c7258a578bp-12, 0x1.249249242b91p-9, 0x1.9999999999dfbp-7};
  const double f = add(y, -1), r = rcp(add(y, 1)), u = fma(f, r, mul(f, r)), v = mul(u, u), p = poly(v, c), d = sub(f, u);
  const double lost = mul(r, fma(neg(u), f, add(d, d)));
  const double a = fma(v, p, 0x1.5555555555555p-4), b = add(fma(v, p, sub(0x1.5555555555555p-4, a)), -0x1.6a4cb00b9e7bp-59), t = add(a, b);
  const double w2 = mul(u, u), w3 = mul(w2, u), g = mul(t, w3);
  const double g_low = fma(add(b, sub(a, t)), w3, fma(t, fma(fma(u, times2(lost, 1), fma(u, u, neg(w2))), u, fma(w2, lost, fma(w2, u, neg(w3)))), fma(t, w3, neg(g))));
  const double s = add(g, g_low), k = add(u, s), k_low = add(lost, add(add(g_low, sub(g, s)), add(s, sub(u, k)))), z = add(k, k_low);
  const double q = fma(n, kLn2, z), q_low = fma(n, kLn2Low, sub(add(k_low, sub(k, z)), sub(fma(n, -kLn2, q), z))), h = add(q, q_low);
  return {h, add(q_low, sub(q, h))};
}
// x^y of x > 0
double power(double x, double y) {
  const Double l = log_double(x);
  const uint32_t w = uint32_t(high(y));
  y = words(low(y), w << 1 > 0xFDFFFFFFu ? w & 0xFF0FFFFFu : w);
  const double a = mul(l.h, y), b = fma(l.l, y, fma(l.h, y, neg(a))), s = add(a, b), r = exp_(s);
  return abs(r) == kInf ? r : fma(r, add(b, sub(a, s)), r);
}

/* ---- sine and cosine ---- */

const uint64_t kTwoOverPi[] = {0x6BFB5FB11F8D5D08ull, 0x3D0739F78A5292EAull, 0x7527BAC7EBE5F17Bull, 0x4F463F669E5FEA2Dull, 0x6D367ECF27CB09B7ull, 0xEF2F118B5A0A6D1Full, 0x1FF897FFDE05980Full,
                               0x9C845F8BBDF9283Bull, 0x3991D639835339F4ull, 0xE99C7026B45F7E41ull, 0xE88235F52EBB4484ull, 0xFE1DEB1CB129A73Eull, 0x06492EEA09D1921Cull, 0xB7246E3A424DD2E0ull,
                               0xFE5163ABDEBBC561ull, 0xDB6295993C439041ull, 0xFC2757D1F534DDC0ull, 0xA2F9836E4E441529ull};
// What is left of x beside n pi/2, from 2^31 on, with the bits of 2/pi that matter
double far(double x, int& n) {
  const uint64_t w = bits<uint64_t>(x);
  const int e = int(w >> 52 & 2047);
  n = 0;
  if (e == 2047) return x;
  const int from = (e - 1024) >> 6, first = 15 - from, last = 19 - from < 18 ? 19 - from : 18;
  const uint64_t m = w << 11 | 1ull << 63;
  uint64_t part[5] = {}, carry = 0;
  int k = 0;
  for (int i = first; i < last; ++i) {
    const unsigned __int128 p = (unsigned __int128)(kTwoOverPi[i]) * m + carry;
    part[k++] = uint64_t(p), carry = uint64_t(p >> 64);
  }
  part[k] = carry;
  uint64_t h = part[3], l = part[2];
  if (const int by = e & 63) h = h << by | l >> (64 - by), l = l << by | part[1] >> (64 - by);
  const uint32_t sign = uint32_t(w >> 32) & 0x80000000u;
  const uint64_t top = h >> 62;
  h = h << 2 | l >> 62, l <<= 2;
  const bool less = int64_t(h) >= 0;
  n = int(uint32_t(h >> 63) + uint32_t(top));
  if (sign) n = -n;
  if (!less) l = 0 - l, h = ~h + (l == 0);
  const int zeros = h ? __builtin_clzll(h) : 64;
  if (zeros) h = (zeros < 64 ? h << zeros : 0) | l >> (64 - zeros);
  const unsigned __int128 p = (unsigned __int128)(h) * 0xC90FDAA22168C235ull;
  uint64_t u = uint64_t(p >> 64);
  int down = zeros;
  if (int64_t(u) > 0) u = u << 1 | uint64_t(p) >> 63, ++down;
  const uint64_t r = (uint64_t(int64_t(-down)) << 52) + ((((u + 1) >> 10) + 1) >> 1) + 0x3FE0000000000000ull;
  return bits<double>(r | uint64_t(less ? sign : sign ^ 0x80000000u) << 32);
}
inline double reduced(double x, int& n) {
  n = nearest(mul(x, 0x1.45f306dc9c883p-1));
  const double k = n;
  if (!(abs(x) < 0x1p31) && x == x) return far(x, n);
  return fma(k, -0x1.b839a252049cp-104, fma(k, -0x1.1a62633145cp-54, fma(k, -0x1.921fb54442d18p+0, x)));
}
inline double cos_poly(double v) { static const double c[] = {-0x1.8ff8320fd8164p-37, 0x1.1eea7c1ef8528p-29, -0x1.27e4f8e06e6d9p-22, 0x1.a01a019ddbce9p-16, -0x1.6c16c16c15d47p-10,
    0x1.5555555555551p-5, -.5, 1}; return poly(v, c); }
inline double sin_poly(double v, double r) { static const double c[] = {0x1.5db65f9785ebap-33, -0x1.ae5f12cb0d246p-26, 0x1.71de369ace392p-19, -0x1.a01a019db62a1p-13, 0x1.1111111110818p-7,
    -0x1.5555555555554p-3, 0}; return fma(poly(v, c), r, r); }
inline double wave(double r, uint32_t n) {  // sin(r + n pi/2)
  const double v = mul(r, r), y = n & 1 ? cos_poly(v) : sin_poly(v, r);
  return n & 2 ? sub(0, y) : y;
}
inline double cos_(double x) {
  if (abs(x) == kInf) return wave(mul(x, 0), 1);
  int n;
  const double r = reduced(x, n);
  return wave(r, uint32_t(n) + 1);
}
inline double half_turns(double x, int64_t& n) {
  const double t = to_nearest(times2(x, 1)), r = fma(t, -.5, x);
  n = whole(t);
  return fma(r, kPi, mul(r, kPiLow));
}
inline double small_turns(double x) { return uint32_t(high(x)) << 1 > 0x86800000u ? mul(x, 0) : x; }

inline double asin_poly(double v) { static const double c[] = {0x1.0066bdc1895e9p-4, -0x1.3823b180754afp-4, 0x1.11e52cc2f79aep-4, -0x1.24eaf3526861bp-6, 0x1.1df02a31e6cb7p-6,
    0x1.47d18b0eec6ccp-7, 0x1.d0af961ba53bp-7, 0x1.1bf7734cf1c48p-6, 0x1.6e91483144ef7p-6, 0x1.f1c6e0a4f9f81p-6, 0x1.6db6dc27fa92bp-5, 0x1.333333320f91bp-4, 0x1.5555555555f4dp-3}; return poly(v, c); }
inline double atan_(double q) {
  const double v = mul(q, q);
  static const double c[] = {-0x1.53e1d2a25ff7ep-16, 0x1.d3b63dbb65b49p-13, -0x1.312788dde082ep-10, 0x1.f9690c8249315p-9, -0x1.2cf5aabc7cf0dp-7, 0x1.162b0b2a3bfdep-6, -0x1.a7256feb6fc6bp-6,
      0x1.171560ce4a489p-5, -0x1.4f44d841450e4p-5, 0x1.7ee3d3f36bb95p-5, -0x1.ad32ae04a9fd1p-5, 0x1.e17813d66954fp-5, -0x1.11089ca9a5bcdp-4, 0x1.3b12b2db51738p-4, -0x1.745d022f8dc5cp-4,
          0x1.c71c709dfe927p-4, -0x1.2492491fa1744p-3, 0x1.99999999840d2p-3, -0x1.555555555544cp-2};
  return fma(mul(v, poly(v, c)), q, q);
}

/* ---- the normal distribution and its relatives ---- */

struct Tail { double q, r, c; };  // for x >= 0
inline Tail tail(double x) {
  static const double c[] = {-0x1.8774ad4e0bfd7p-32, -0x1.4e1c6fd03d328p-27, -0x1.330149f7a56b6p-27, 0x1.bedded8376273p-24, 0x1.f9254c3abf22bp-25, -0x1.b9068c2148cfp-21, 0x1.4c6454db34009p-22,
      0x1.7f1c378f2311dp-18, -0x1.78e051c6d5c58p-17, -0x1.995b4ead14a9p-16, 0x1.3be27cf0a29b2p-13, -0x1.a1def3e81672ep-13, -0x1.8d4abe68c1713p-11, 0x1.49c67210dd6b4p-8, -0x1.096238568e357p-6,
          0x1.3079edf8c2dc9p-5, -0x1.0fb06dff601fcp-4, 0x1.7fee004dfbcdcp-4, -0x1.9ddb23c3db8c6p-4, 0x1.16ecefcfa5fdap-4, 0x1.f7f5df66fb6d6p-7, -0x1.1df1ad154a29dp-3, 0x1.3ba5916e9fd7fp+0};
  const double r = rcp(add(x, 4)), t = mul(add(x, -4), r), u = fma(r, fma(neg(t), x, fma(add(t, 1), -4, x)), t), p = poly(u, c), w = rcp(fma(x, 2, 1));
  const double q = mul(w, p);
  return {q, w, sub(fma(x, mul(q, -2), p), q)};
}
inline double erfc_(double x) {
  const uint32_t h = uint32_t(high(x)) & 0x7FFFFFFFu;
  if (h > 0x7FEFFFFFu) return h == 0x7FF00000u && low(x) == 0 ? high(x) < 0 ? 2 : 0 : add(x, x);
  const double a = abs(x), s = mul(a, neg(a));
  const Tail t = tail(a);
  const double e = halves(exp_parts(s));
  const double y = h > 0x403B4000u ? 0 : mul(fma(e, fma(neg(a), a, neg(s)), e), fma(t.c, t.r, t.q));
  return high(x) < 0 ? sub(2, y) : y;
}
// ln x of 0 < x < 1, shorter than log_
inline double log_short(double x) {
  const uint32_t h = uint32_t(high(x));
  const double m = words(low(x), (h & 0x801FFFFFu) | 0x3FE00000u);
  const double f = add(m, -1), r = rcp(add(m, 1)), t = mul(f, r), u = fma(fma(neg(t), f, fma(t, -2, f)), r, t), v = mul(u, u);
  static const double c[] = {0x1.5c5c218c775c9p-4, 0x1.55cf59cdc5d89p-5, 0x1.efd18cf6ebb9cp-5, 0x1.10682edcb8d1bp-4, 0x1.3b1dd3ac7fc96p-4, 0x1.745cb459b54a6p-4, 0x1.c71c741a0669fp-4,
      0x1.249249209112ep-3, 0x1.99999999a06c1p-3, 0x1.5555555555535p-2};
  const double l = fma(mul(v, poly(v, c)), u, u), n = double(int((h >> 20 & 2046u) + 2147482626u - 0x80000000u));
  return fma(n, 0x1.62e42fefa39efp-1, add(l, l));
}
inline double inverse_middle(double l) { static const double c[] = {-0x1.135d2e746e627p-68, -0x1.8ddf93324d327p-63, 0x1.7b83eef0b7c9fp-60, 0x1.9ba72cd589b91p-57, -0x1.33689090a6b96p-53,
    0x1.82e11898132ep-56, 0x1.de4acfd9e26bap-48, -0x1.6d33eed66c487p-45, -0x1.6f2167040d8e2p-44, 0x1.72a22c2d77e2p-39, -0x1.c8859c4e5c0afp-37, -0x1.dc583d118a561p-35, 0x1.20f47ccf46b3cp-30,
        -0x1.1a9e38dc84d6p-28, -0x1.f36cd6d3d46a9p-26, 0x1.c6b4f5d03b787p-22, -0x1.6e8a5434ae8a2p-20, -0x1.d1d1f7b8736f6p-17, 0x1.879c2a212f024p-13, -0x1.845769484fca8p-11, -0x1.8b6c33114f909p-8,
            0x1.ebd80d9b13e28p-3, 0x1.a755e7c99ae86p+0}; return poly(sub(-3.125, l), c); }

/* ---- the gamma function ---- */

double lgamma_above_0(double x) {
  const int32_t h = high(x);
  if (h < 0x3FF80000) {
    if (h >= 0x3FE66666) {
      static const double c[] = {0x1.81f6d2a4c431p-7, 0x1.3eb504359eb88p-5, 0x1.e35d8deb06317p-5, 0x1.ed469a8b6eccep-5, 0x1.cc1b1c357befep-5, 0x1.d7154db67f79fp-5, 0x1.fcc622cf2f7bbp-5,
          0x1.11747a4d1cc43p-4, 0x1.24ce16a21b8acp-4, 0x1.3b1c21a7bcbp-4, 0x1.556723452ed57p-4, 0x1.748c00891544fp-4, 0x1.9a0207808cf4p-4, 0x1.c80673b8ae26bp-4, 0x1.010b364b7e555p-3,
              0x1.2703a1d239658p-3, 0x1.5b40cb1137e6ep-3, 0x1.a8b9c17ac4f03p-3, 0x1.151322ac7cb52p-2, 0x1.9a4d55beab1d4p-2, 0x1.a51a6625307d6p-1, 0x1.2788cfc6fb619p-1};
      const double t = sub(1, x);
      return mul(t, poly(t, c));
    }
    static const double c[] = {-0x1.844988bfe659p-24, 0x1.7b77ceb0625e8p-21, -0x1.98c69c8710cc4p-22, -0x1.6527a5a11cf6ep-16, 0x1.0ec2950b1b5dep-13, -0x1.c4d80c24ba278p-13, -0x1.315b4e8cc0d09p-10,
        0x1.d917f15d5002p-8, -0x1.3b4abb41cb6fap-7, -0x1.59af1275b712p-5, 0x1.5512321a168ap-3, -0x1.5815e8fdce74cp-5, -0x1.4fcf4026add1ap-1, 0x1.2788cfc6fb5c8p-1};
    return neg(log_(fma(mul(x, poly(x, c)), x, x)));
  }
  if (h < 0x40080000) {
    static const double c[] = {0x1.52636124338b3p-27, -0x1.1fa71d78c0ee2p-24, 0x1.d111f31e61306p-23, -0x1.0502bbe1b2706p-21, 0x1.06850b2970292p-20, -0x1.108474875033dp-19, 0x1.24accc62909dcp-18,
        -0x1.3cb25209e63bep-17, 0x1.581cbbc8cdc7bp-16, -0x1.78e04b85c7597p-15, 0x1.a12730cf45051p-14, -0x1.d3fd354062012p-13, 0x1.0b36b0b4de323p-11, -0x1.38ac5c6d0317ap-10, 0x1.7add6eaab19fcp-9,
            -0x1.e404fc20e4d5bp-8, 0x1.51322ac7da39p-6, -0x1.13e001a5578a3p-4, 0x1.4a34cc4a60fa3p-2, 0x1.b0ee6072093cfp-2};
    const double t = add(x, -2);
    return mul(t, poly(t, c));
  }
  if (h < 0x40200000) {
    static const double a[] = {-0x1.f7040bb18fb05p+11, -0x1.22b7730207ef3p+18, -0x1.85a0db81de7dp+22, -0x1.a992b8ba94677p+25, -0x1.ac5cb6957cc2p+27, -0x1.c0e2b308774bep+28,
        -0x1.6ba13dcae7f67p+29, -0x1.cf33b9c3d120cp+29}, b[] = {1, -0x1.ff62e0be189fep+9, -0x1.074face10c93fp+17, -0x1.1b662f8d75791p+22, -0x1.ee64ab4d207f7p+25, -0x1.9051687c9951ap+28,
            -0x1.2b866bf0b853dp+30, -0x1.4e2130e9dc133p+30};
    const double t = add(x, -3);
    return add(t, div(poly(t, a), poly(t, b)));
  }
  const double l = times2(log_(x), -1), r = rcp(x), v = mul(r, r), t = add(x, -.5);
  static const double c[] = {-0x1.ac321034783f9p-10, 0x1.b68b992738fbfp-11, -0x1.380d01e4f7b8cp-11, 0x1.a019fa29f7264p-11, -0x1.6c16c16b2acecp-9, 0x1.5555555555545p-4};
  if (x == kInf) return kInf;
  return add(fma(l, t, neg(x)), fma(l, t, fma(poly(v, c), r, 0x1.d67f1c864beaep-1)));
}
inline double gamma_near(double t) { static const double c[] = {0x1.81b4960fcf5c9p-28, -0x1.af7049ae8a594p-23, 0x1.301d46d4b22f5p-20, -0x1.50272aeed0fc4p-20, -0x1.51ce1a40516f8p-16,
    0x1.0c8aa7419084cp-13, -0x1.c3650196bad8ap-13, -0x1.31711365a3e26p-10, 0x1.d919c52a7df35p-8, -0x1.3b4af28386f4dp-7, -0x1.59af103c37b4dp-5, 0x1.5512320b439efp-3, -0x1.5815e8fa26f4fp-5,
        -0x1.4fcf4026afa2bp-1, 0x1.2788cfc6fb619p-1, 1}; return poly(t, c); }  // 1 / gamma(1 + t)
inline double stirling(double r) { static const double c[] = {-0x1.4bee47c38a637p-9, 0x1.3c25da81303d5p-8, -0x1.b7c37a96cfc72p-9, 0x1.5a85abde1e324p-12, 0x1.a8b28f07b3f05p-11,
    -0x1.a15d1d45a282fp-15, -0x1.367d3468cb5bep-11, 0x1.2471b0e9f1005p-14, 0x1.9b1004744d5c4p-11, -0x1.e13ce69ab4b7fp-13, -0x1.5f7268ecf8a01p-9, 0x1.c71c71c71acep-9,
        0x1.5555555555556p-4}; return mul(r, poly(r, c)); }

/* ---- Bessel functions ---- */

// sqrt(2 / (pi x)) times a series in 1/x^2 and the cosine of x + a series - shift
template <int A, int B> inline double bessel_far(double x, const double (&angle)[A], const double (&size)[B], double shift) {
  if (x == kInf) return 0;
  const double r = rcp(x), v = mul(r, r);
  int n;
  const double t = reduced(fma(poly(v, angle), r, x), n);
  const double c = cos_(fma(double(n & 3), kHalfPi, add(t, shift)));
  return mul(mul(mul(f64_rsqrt(x), 0x1.9884533d43651p-1), poly(v, size)), c);
}
template <int N> inline double around(double x, double zero, double zero_low, const double (&c)[N]) { const double t = add(add(x, zero), zero_low); return mul(t, poly(t, c)); }
double j0_(double x) {  // x >= 0
  static const double a[] = {-0x1.0d18564c48c61p-51, -0x1.cf8f9a8c294bcp-48, 0x1.fab983cae498bp-44, 0x1.cd7c018579b88p-40, -0x1.bdd2342d64fddp-36, -0x1.5c2d9416b1e2bp-32, 0x1.2951d73174dd5p-28,
      0x1.7ff99802caeb5p-25, -0x1.1cce305c4c9f7p-21, -0x1.232c77e29e1bbp-18, 0x1.6ed3b9f0ef757p-15, 0x1.15382ba096a62p-12, -0x1.1f992590d1ae4p-9, -0x1.1bb1cbe1a465fp-7, 0x1.cfae864368d84p-5,
          0x1.ba1deea0294a3p-4, -0x1.09cdb3655128p-1}, b[] = {0x1.cb0a8f126b343p-52, 0x1.83fd1f333eb61p-48, -0x1.100e33e3fb413p-43, -0x1.846076d004627p-40, 0x1.e2f1d4f90720dp-36,
              0x1.1d03b1e4a119bp-32, -0x1.41d72b1b3bce9p-28, -0x1.2da37ce2a9ef8p-25, 0x1.32e6d9974f763p-21, 0x1.ad77d744a1879p-19, -0x1.863f481a37337p-15, -0x1.6f641f418f0f4p-13,
                  0x1.27e31fe9a969ep-9, 0x1.2f7ffe9025628p-8, -0x1.b2150cb41e8bfp-5, -0x1.f8f72e7a848dep-6, 0x1.5c6e60a097823p-2}, c[] = {-0x1.db7ffcf659e24p-52, -0x1.4b3a71aaac629p-48,
                      0x1.17ec150ecdce7p-43, 0x1.438f5ea1d10b2p-40, -0x1.edae7ec2c9e87p-36, -0x1.cadd2c4b91f58p-33, 0x1.4582c8ee12204p-28, 0x1.ceda451dd20f8p-26, -0x1.30e8cc3165e2fp-21,
                          -0x1.3324842bb1a2ep-19, 0x1.7800bc54fbddbp-15, 0x1.d79605276949ap-14, -0x1.0e0d60385a629p-9, -0x1.48e63600d82f3p-9, 0x1.68b984ec6493ap-5, 0x1.00f7fcf183e0bp-6,
                              -0x1.15f7977a772d4p-2}, angle[] = {-0x1.602fe1c34685ep+21, 0x1.ecd4523b12b84p+17, -0x1.7a2fc1972f05ap+13, 0x1.eba131f7e5bebp+8, -0x1.73b92e6e7cc7dp+4,
                                  0x1.a31bee63a2f08p+0, -0x1.ad320104d5d05p-3, 0x1.0aaaa9c76d07ep-4, -0x1.ffffffffdacecp-4}, size[] = {-0x1.115cb8c11a9dcp+14, 0x1.927467a655012p+10,
                                      -0x1.751787e247bd4p+6, 0x1.704c4e5fc36b2p+2, -0x1.15b747a2fd531p-1, 0x1.a7feacf6cb79bp-4, -0x1.fffffeddcf548p-5, 0x1.fffffffffc9e5p-1};
  if (x <= 0x1p-26) return 1;
  if (x <= 0x1.fb319f277bbe5p+1) return around(x, -0x1.33d152e971b4p+1, 0x1.0f539d7da258ep-53, a);
  if (x <= 0x1.c58fd1a62f5ecp+2) return around(x, -0x1.6148f5b2c2e45p+2, -0x1.75054cd60a517p-54, b);
  if (x <= 0x1.471fcb6a7a8cp+3) return around(x, -0x1.14eb56cccdecap+3, 0x1.51970714c7c25p-52, c);
  return bessel_far(x, angle, size, -0x1.921fb54442d18p-1);
}
double j1_(double x) {
  static const double a[] = {0x1.20e4adcde2ad3p-47, -0x1.dd167a0dc3f55p-43, 0x1.503f5a491e487p-42, 0x1.1f29940c2403ap-35, 0x1.4cf9302eacdefp-39, -0x1.84a53dbbca436p-28, 0x1.779bee4f63bccp-38,
      0x1.6c160e414f3fp-21, 0x1.f3d2f12430699p-39, -0x1.c71c72c0ced04p-15, 0x1.59bca506f1128p-41, 0x1.5555555506982p-9, 0x1.5ba0b425f1bfbp-46, -0x1.0000000000065p-4, 0x1.729a7253fb679p-55, .5},
          b[] = {-0x1.8d3cdbb60175ep-48, 0x1.1011a1df02dadp-43, 0x1.6013ac1e5e222p-40, -0x1.ec315d96d5f03p-36, -0x1.03be1b4b57207p-32, 0x1.45695f8b660f7p-28, 0x1.17069fcfcfff4p-25,
              -0x1.33825c36745ebp-21, -0x1.9799d4f90931bp-19, 0x1.83a06e2f7df13p-15, 0x1.6e4c2d53a7cf6p-13, -0x1.24b3409957b1cp-9, -0x1.537544c3325dfp-8, 0x1.b589d1da138e2p-5,
                  0x1.ae8a39f51ad13p-5, -0x1.9c6cf582cbf7fp-2}, c[] = {0x1.3eb867515fad6p-48, -0x1.0e8363db649a9p-43, -0x1.3b7dd4a6608fbp-40, 0x1.ec5e01482c75p-36, 0x1.c62bb9e882103p-33,
                      -0x1.4462eed732a23p-28, -0x1.d48dcad7dc59bp-26, 0x1.3026df29167e9p-21, 0x1.4255b0119666cp-19, -0x1.796a751b32693p-15, -0x1.07358bbdba284p-13, 0x1.13fbc7d6927b1p-9,
                          0x1.9a4b292e3dd75p-9, -0x1.80c83bdeee4fbp-5, -0x1.5e70dc60362bfp-6, 0x1.33518b3874e8ap-2}, angle[] = {-0x1.da26b212fdc9ap+25, 0x1.a30ac6857beep+22,
                              -0x1.764222ad7c91p+18, 0x1.eb02e0c306857p+13, -0x1.351859fa2b23bp+9, 0x1.e65a07af51f42p+4, -0x1.2f2b817f77a57p+1, 0x1.7bcc34da069fdp-2, -0x1.4fffff8a44463p-3,
                                  0x1.7ffffffff5cd7p-2}, size[] = {0x1.d02ea3f2f6751p+13, -0x1.9c06322a3f8bep+10, 0x1.b89354da77324p+6, -0x1.e352294653188p+2, 0x1.9bc7db16bd7a7p-1,
                                      -0x1.8bfe1c3a4f741p-3, 0x1.7fffff0d00be2p-3, 0x1.00000000068ccp+0};
  if (x <= 0x1.353aabad7b784p+1) return mul(x, poly(x, a));
  if (x <= 0x1.5b1d0574614eap+2) return around(x, -0x1.ea75575af6f09p+1, 0x1.60155a9d1b256p-53, b);
  if (x <= 0x1.13065e54c1aa9p+3) return around(x, -0x1.c0ff5f3b4725p+2, 0x1.b226d9d243827p-54, c);
  return bessel_far(x, angle, size, -0x1.2d97c7f3321d2p+1);
}
inline double j1_signed(double x) {
  const double a = abs(x), y = j1_(a);
  return a < 1e-30 ? mul(x, .5) : x < 0 ? neg(y) : y;
}
double y0_(double x) {  // x >= 0
  if (x <= 0x1.97f4a8f9d3f28p-1) {
    static const double c[] = {0x1.efbd0a1b77c65p-55, -0x1.3098c51c18514p-46, 0x1.23102d2f5f2f5p-38, -0x1.a5f2dee7d526ep-31, 0x1.bb77e758b38afp-24, -0x1.3d1a206ec4f36p-17, 0x1.183dcd3ed6294p-11,
        -0x1.03921cf04f123p-6, 0x1.5db69d7753176p-3};
    const double v = mul(x, x), l = log_(x), j = j0_(x);
    return fma(mul(l, 0x1.45f306dc9c883p-1), j, mul(add(add(v, -0x1.ba9674p-2), 0x1.5a30c8p-30), poly(v, c)));
  }
  static const double a[] = {-0x1.1630132d75fc3p-15, 0x1.d054b05d3c52dp-12, -0x1.6dac0b314b2e5p-9, 0x1.6a5d1de76263fp-7, -0x1.fd16652824592p-6, 0x1.0f69a9cc79fbdp-4, -0x1.cce40ef15583ep-4,
      0x1.446b11780e4fcp-3, -0x1.89ae7e19621f7p-3, 0x1.acba1b38ef7b8p-3, -0x1.b4166a03bbfa5p-3, 0x1.acca4d5d4889ap-3, -0x1.a1455932b9392p-3, 0x1.96d8db8d844ecp-3, -0x1.8f7fb77522edfp-3,
          0x1.8c0926abc9abp-3, -0x1.8d35b8fea468cp-3, 0x1.9424b8a0c8f94p-3, -0x1.a396a7f3403efp-3, 0x1.c068086c37055p-3, -0x1.cf18e6a4c5c4ep-3, 0x1.c3b1338af4239p-3, -0x1.f7e38a46d70dbp-2,
              0x1.c24371844b88ap-1}, b[] = {-0x1.aea62ac8bda68p-50, -0x1.2434958151ac7p-50, 0x1.1c24a40d33fe1p-46, 0x1.37cd62fa08ca4p-45, -0x1.3902e0298c52ap-43, -0x1.ddaad11cab40fp-46,
                  -0x1.209d9f06d7de4p-42, 0x1.bb9f464468e1ap-39, -0x1.8f67b07d1b44p-37, 0x1.7c8d60f9eaecfp-35, -0x1.9703405b49a8dp-33, 0x1.a6b64e76417e4p-31, -0x1.f6b5afb2f1359p-29,
                      0x1.4526b71c21ec1p-26, -0x1.776dbcbbc8e1dp-26, -0x1.3b211fc2df90ep-22, -0x1.486372e8562dcp-18, 0x1.ab2c1fbc3a254p-15, 0x1.99827653353b8p-13, -0x1.1e32bc4ed7084p-9,
                          -0x1.c116fdc599a09p-8, 0x1.df6d59bf50c77p-5, 0x1.a09c92903680bp-5, -0x1.9c34256a12a0bp-2}, c[] = {0x1.1cb3aba718b8ep-48, -0x1.f443bb4f53d75p-44, -0x1.70f737bd6a786p-40,
                              0x1.f0e9a20459e14p-36, 0x1.fa6b137d5e108p-33, -0x1.44296729fb7fap-28, -0x1.0a2813a80dfaap-25, 0x1.34aa737a83eb4p-21, 0x1.6a9227332d03cp-19, -0x1.8177e4f93c81ep-15,
                                  -0x1.26dd71e391775p-13, 0x1.1d35e85fd7b22p-9, 0x1.b2f14a955285cp-9, -0x1.8969c64cbf388p-5, -0x1.5aef611fc4d5ap-6, 0x1.334cca0697a5ap-2},
                                      angle[] = {0x1.a86a64be101dcp+25, -0x1.709c79aac5813p+22, 0x1.42a31c980a287p+18, -0x1.9cbe68930485dp+13, 0x1.f583e14e8a4e8p+8, -0x1.74a629c65068p+4,
                                          0x1.a32a7af17fae9p+0, -0x1.ad32497785cd6p-3, 0x1.0aaaa9fb75f7bp-4, -0x1.ffffffffe320fp-4}, size[] = {-0x1.5e91e6ac3ad03p+13, 0x1.3f56a049cdde7p+10,
                                              -0x1.572d39dfb8433p+6, 0x1.6a6041caa59e5p+2, -0x1.155e3a049388p-1, 0x1.a7fb92f417f7fp-4, -0x1.fffffb12e32f5p-5, 0x1.ffffffffeced5p-1};
  if (x <= 0x1.0347c4ab37b18p+1) return around(x, -0x1.c982eb8d417eap-1, -0x1.ea9d270347f83p-56, a);
  if (x <= 0x1.61663b5d9a628p+2) return around(x, -0x1.fa9534d98569cp+1, 0x1.f06ae7804384ep-54, b);
  if (x <= 0x1.14ef30c0c06edp+3) return around(x, -0x1.c581dc4e72103p+2, 0x1.9774a495f56cfp-54, c);
  return bessel_far(x, angle, size, -0x1.2d97c7f3321d2p+1);
}
double y1_(double x) {
  if (x < 1e-308) return div(-0x1.45f306dc9c883p-1, x);
  if (x <= 0x1.4c6f208132576p+0) {
    static const double c[] = {0x1.249f90687428cp-42, -0x1.f0b5b1fb7b95ep-35, 0x1.32e589311fa14p-27, -0x1.0a780aa4a92e9p-20, 0x1.2c7dbffcaec2bp-14, -0x1.835b97894ba4ap-9, 0x1.bd3975c75b4a3p-5,
        -0x1.91866143cbc8ap-3};
    const double j = x < 1e-30 ? mul(x, .5) : j1_(x), l = log_(x), v = mul(x, x);
    return fma(x, poly(v, c), mul(fma(j, l, neg(div(1, x))), 0x1.45f306dc9c883p-1));
  }
  static const double a[] = {-0x1.b87b0be2aa15p-29, 0x1.833aae4d8b975p-27, -0x1.4e279b423e68fp-27, 0x1.29dc6a747eb4fp-30, -0x1.1d15534496cd8p-25, 0x1.eec8d48fecep-24, -0x1.d1180af70a134p-23,
      0x1.c8386a0ea1388p-22, -0x1.01a014e7f325p-20, 0x1.1fb752010a32p-19, -0x1.3aa0aff4e332bp-18, 0x1.584a6c77f67p-17, -0x1.794c520fc2ebbp-16, 0x1.9d18d2d35cc71p-15, -0x1.c3fb7315c4599p-14,
          0x1.eea7adecce927p-13, -0x1.0b2d85257446fp-11, 0x1.17ab4b1fe5d5bp-10, -0x1.5429dc6516c0dp-9, 0x1.e671c7d0b090bp-8, -0x1.3a6dec36fb27cp-8, -0x1.0d2af4e931fd1p-5, -0x1.e56f82217b964p-4,
              0x1.0aa48442f014bp-1}, b[] = {0x1.a3c76069f1d8cp-52, 0x1.69a30996793e2p-51, -0x1.dd8432fe756e7p-50, -0x1.43158eee220f7p-46, 0x1.8d44491230f5ap-45, -0x1.38842eaf4edbcp-43,
                  0x1.4958dafbfaf5ap-40, -0x1.449a60e664848p-38, 0x1.38bc8cd594a76p-39, -0x1.a798002141323p-32, 0x1.80b4198956aaap-28, 0x1.b62b5f21bacd4p-26, -0x1.255e729fb6aaep-21,
                      -0x1.80618f6bae5aap-19, 0x1.85b940f8e8d36p-15, 0x1.337c7e10e14e8p-13, -0x1.1be6db99332cap-9, -0x1.10a329e2be9b8p-8, 0x1.a15d92dfe3fcfp-5, 0x1.00b9f8571c9bep-5,
                          -0x1.5c7c556f0c19ap-2}, c[] = {0x1.09ccc22945996p-52, -0x1.3515f67644276p-43, -0x1.2c5b978e9f5c7p-40, 0x1.ec1151613913cp-36, 0x1.9e38d13c4a824p-33,
                              -0x1.41e75e1088eb5p-28, -0x1.a384ebb13cfe1p-26, 0x1.2becb27f8c8f8p-21, 0x1.176e72b989fd8p-19, -0x1.6f7bab102f822p-15, -0x1.b50d7e1d278e1p-14, 0x1.07a678d60004fp-9,
                                  0x1.3ced2a2e69115p-9, -0x1.6395dfe49fcd4p-5, -0x1.02b3933cf21b1p-6, 0x1.15f993fceab5cp-2}, angle[] = {-0x1.43281a050209cp+26, 0x1.024e99ba46e7bp+23,
                                      -0x1.a6875d7dfbd65p+18, 0x1.032c041790233p+14, -0x1.39f895bc22946p+9, 0x1.e77cc78ecd2d8p+4, -0x1.2f368d0117be9p+1, 0x1.7bcc786009a25p-2,
                                          -0x1.4fffffc51bc7ap-3, 0x1.7ffffffffb5eap-2}, size[] = {0x1.13db326ecebfep+14, -0x1.c26e89385d5b1p+10, 0x1.c6ab923c6f55ep+6, -0x1.e61eaf3bd2fa1p+2,
                                              0x1.9bf15d9b97dd1p-1, -0x1.8bfecf93d7d19p-3, 0x1.7fffff756aa6cp-3, 0x1.0000000003646p+0};
  if (x <= 0x1.9b510ec2adc83p+1) return around(x, -0x1.193bed4dff243p+1, 0x1.bd1e50d219bfdp-55, a);
  if (x <= 0x1.c0d26d5a541cbp+2) return around(x, -0x1.5b7fe4e87b02ep+2, -0x1.dfe7bac228e8cp-52, b);
  if (x <= 0x1.2585c739acdddp+3) return around(x, -0x1.13127ae6169b4p+3, -0x1.479cc068d9046p-52, c);
  return bessel_far(x, angle, size, -0x1.f6a7a2955385ep+1);
}
struct Growing { double p, size, by; };
// exp(x / 2) and a series in 1/x over sqrt(x), for x from about 9 on
inline Growing bessel_i(double x, const double (&c)[18]) { return {poly(rcp(x), c), root_below(x), exp_(mul(x, .5))}; }

/* ---- lengths ---- */

struct Scale { double by, back; };  // powers of two with which the largest number is near 1
inline Scale scale(double largest) { const uint32_t h = uint32_t(high(largest)) & 0xFFC00000u; return {words(0, h ^ 0x7FD00000u), words(0, h | 0x100000u)}; }
inline double least(double a, double b) { return is_nan(a) ? b : is_nan(b) ? a : a < b ? a : b; }  // of numbers without a sign
inline double most(double a, double b) { return is_nan(a) ? b : is_nan(b) ? a : a > b ? a : b; }
constexpr double kMost = 0x1.fffffffffffffp+1023;
inline double root_of(double s, double back) { return mul(back, mul(s, root_below(least(s, kMost)))); }
struct Sum { double s, largest, plain; };
template <int N> inline Sum squares(const double (&v)[N]) {
  double a[N], left[N], sum = 0;
  for (int i = 0; i < N; ++i) a[i] = abs(v[i]), sum = !i ? a[i] : i == 1 ? add(sum, a[i]) : add(a[i], sum);
  double largest = a[0];
  for (int i = 1; i < N; ++i) left[i] = least(largest, a[i]), largest = i == 1 ? most(largest, a[i]) : most(a[i], largest);
  const double by = scale(largest).by, last = mul(left[N - 1], by), top = mul(largest, by);
  double s = mul(last, last);
  for (int i = N - 2; i > 0; --i) { const double t = mul(left[i], by); s = fma(t, t, s); }
  return {fma(top, top, s), largest, sum};
}
template <int N> inline double length(const double (&v)[N]) {
  const Sum s = squares(v);
  if (uint32_t(high(s.largest)) >= 0x7FF00000u) return s.largest;
  return s.plain > s.largest ? root_of(s.s, scale(s.largest).back) : s.plain;
}
template <int N> inline double length_below(const double (&v)[N]) {
  const Sum s = squares(v);
  if (s.largest == kInf) return 0;
  return s.plain > 0 ? mul(scale(s.largest).by, root_below(s.s)) : add(s.plain, kInf);
}
struct Many { double largest, by, top, s; };
inline Many many(int n, const double* v) {
  double largest = abs(v[0]), s = 0;
  for (int i = 1; i < n; ++i) largest = most(abs(v[i]), largest);
  const double by = scale(largest).by, top = mul(largest, by);
  int used = 0;
  for (int i = 0; i < n; ++i) {  // all but the first of the largest ones
    const double t = mul(by, abs(v[i]));
    if (t != top || i != used) s = fma(t, t, s), ++used;
  }
  return {largest, by, top, s};
}

}  // namespace

/* ---- the functions ---- */

double f64_exp(double x) { return exp_(x); }
double f64_exp2(double x) {
  const double t = add(x, kShift), r = sub(x, add(t, -kShift));
  return scaled({exp_poly(fma(r, kLn2, mul(r, kLn2Low))), int(low(t))}, x, 4.498046875f, 4.52490234375f);
}
double f64_exp10(double x) {
  const double t = fma(x, 0x1.a934f0979a371p+1, kShift), n = add(t, -kShift), r = fma(n, 0x1.9dc1da994fd21p-59, fma(n, -0x1.34413509f79ffp-2, x));
  return scaled({exp_poly(fma(r, 0x1.26bb1bbb55516p+1, mul(r, -0x1.f48ad494ea3e9p-53))), int(low(t))}, x, 3.8004419803619385f, 3.8160228729248047f);
}
double f64_expm1(double x) {
  const float h = upper(x);
  if (!(h < 4.1931471824646f) || !(h > -3.1640625f)) return is_nan(x) ? add(x, x) : high(x) < 0 ? -1 : kInf;
  const double t = fma(x, 0x1.71547652b82fep+0, kShift), k = add(t, -kShift);
  const uint32_t twice = uint32_t(high(x)) << 1;
  const bool small = twice < 2142496327u;
  const double r = small ? x : fma(k, -0x1.abc9e3b39803fp-56, fma(k, -0x1.62e42fefa39efp-1, x));
  const int n = small ? 0 : int(low(t));
  const double p = power2(n == 1024 ? 1023 : n), y = fma(expm1_poly(r), p, sub(p, 1));
  return twice == 0 ? x : n == 1024 ? add(y, y) : y;
}
double f64_log(double x) { return log_(x); }
double f64_log2(double x) { const double l = log_(x); return fma(l, 0x1.71547652b82fep+0, mul(l, 0x1.777d0ffda0d24p-56)); }
double f64_log10(double x) { const double l = log_(x); return fma(l, 0x1.bcb7b1526e50ep-2, mul(l, 0x1.95355baaafad3p-57)); }
double f64_log1p(double x) { return log1p_(x); }
int f64_ilogb(double x) {
  const double a = abs(x);
  if (a == kInf) return INT32_MAX;
  if (is_nan(x) || a == 0) return INT32_MIN;
  return high(a) < 0x100000 ? -1011 - __builtin_clzll(bits<uint64_t>(a)) : (high(a) >> 20) - 1023;
}
double f64_logb(double x) { return is_nan(x) ? add(x, x) : abs(x) == kInf ? kInf : x == 0 ? -kInf : f64_ilogb(x); }

double f64_sin(double x) {
  if (abs(x) == kInf) return wave(mul(x, 0), 0);
  int n;
  const double r = reduced(x, n);
  return wave(r, uint32_t(n));
}
double f64_cos(double x) { return cos_(x); }
void f64_sincos(double x, double* s, double* c) {
  int n = 0;
  const double r = abs(x) == kInf ? mul(x, 0) : reduced(x, n), v = mul(r, r), p = cos_poly(v), q = sin_poly(v, r);
  const double a = n & 1 ? p : q, b = n & 1 ? turned(q) : p;
  *s = n & 2 ? turned(a) : a, *c = n & 2 ? turned(b) : b;
}
double f64_tan(double x) {
  int n = 0;
  const double r = abs(x) == kInf ? mul(x, 0) : reduced(x, n), v = mul(r, r);
  static const double c[] = {0x1.48dac2799bcb9p-17, -0x1.9757c5b27ebb1p-16, 0x1.980e90fd91e04p-15, -0x1.ae2b0417d7e1dp-16, 0x1.19f5341bfba57p-14, 0x1.5e791a00f6919p-14, 0x1.ff2e7fadec73ap-13,
      0x1.34bc1b206da62p-11, 0x1.7db18ef2f83f9p-10, 0x1.d6d2e7ae49fbcp-9, 0x1.226e3a816a776p-7, 0x1.664f485d2566p-6, 0x1.ba1ba1babf31dp-5, 0x1.11111111105d2p-3, 0x1.555555555555ep-2};
  const double p = mul(v, poly(v, c)), y = fma(p, r, r);
  if (!(n & 1)) return y;
  const double q = neg(rcp(y));
  return fma(fma(q, fma(p, r, neg(sub(y, r))), fma(y, q, 1)), q, q);
}
double f64_sinpi(double x) {
  int64_t n;
  const double r = half_turns(x, n);
  const double y = wave(r, uint32_t(n));
  return x == to_whole(x) ? mul(x, 0) : y;
}
double f64_cospi(double x) {
  int64_t n;
  const double r = half_turns(small_turns(x), n);
  return wave(r, uint32_t(n) + 1);
}
void f64_sincospi(double x, double* s, double* c) {
  x = small_turns(x);
  int64_t n;
  const double r = half_turns(x, n), v = mul(r, r), p = cos_poly(v), q = sin_poly(v, r), a = n & 1 ? p : q, b = n & 1 ? turned(q) : p;
  *s = x == to_whole(x) ? mul(x, 0) : n & 2 ? turned(a) : a;
  *c = add(n & 2 ? turned(b) : b, 0);
}
double f64_asin(double x) {
  if (fabsf(upper(x)) < 1.7687499523162842f) { const double v = mul(x, x); return fma(mul(v, asin_poly(v)), x, x); }
  const double v = fma(abs(x), -.5, .5), r = mul(v > 0 || v < 0 ? high(v) < 0 ? nan() : root(v) : v, -2);
  return copysign(add(add(add(r, 0x1.921fb54442d18p-1), fma(r, mul(v, asin_poly(v)), 0x1.1a62633145c07p-54)), 0x1.921fb54442d18p-1), x);
}
double f64_acos(double x) {
  const double a = abs(x);
  if (high(a) <= 1071801957) {
    const double v = mul(a, a), y = fma(mul(v, asin_poly(v)), a, a);
    return high(x) < 0 ? add(kHalfPi, add(y, 0x1.1a62633145c07p-54)) : sub(kHalfPi, add(y, -0x1.1a62633145c07p-54));
  }
  const double v = sub(1, a), s = times2(root(times2(v, -1)), 1);
  static const double c[] = {0x1.715b371155f7p-19, -0x1.ac2fe66faac4bp-20, 0x1.9a9b88efcd9b8p-18, 0x1.d0f40a8a0c4c3p-18, 0x1.46d4cfa9e0e1fp-16, 0x1.79c168d1e2422p-15, 0x1.c9a88c3bca54p-14,
      0x1.1c4e64bd476dfp-12, 0x1.6e8ba60009c8fp-11, 0x1.f1c71c62b05a2p-10, 0x1.6db6db6dc9f2cp-8, 0x1.333333333329cp-6, 0x1.5555555555555p-4};
  double y = high(v) < 1 ? mul(a, 0) : fma(mul(v, poly(v, c)), s, s);
  if (high(v) < 0) y = mul(y, kInf);
  return high(x) < 0 ? sub(0x1.921fb54442d18p+1, add(y, -0x1.1a62633145c07p-53)) : y;
}
double f64_atan(double x) {
  const double a = abs(x), y = atan_(!(a > 1) ? a : a == kInf ? 0 : rcp(a));
  return copysign(a > 1 ? sub(kHalfPi, y) : y, x);
}
double f64_atan2(double y, double x) {
  const double a = abs(x), b = abs(y), top = b > a ? b : a;
  const double t = atan_(div(b > a ? a : b, top));
  double r;
  if (top == 0) r = high(x) < 0 ? kPi : 0;
  else if (a == b) r = high(x) < 0 ? 0x1.2d97c7f3321d2p+1 : 0x1.921fb54442d18p-1;
  else r = b > a ? add(high(x) < 0 ? t : neg(t), kHalfPi) : high(x) < 0 ? sub(kPi, t) : t;
  const double s = add(b, a);
  return is_nan(s) ? s : copysign(r, y);
}

double f64_sinh(double x) {
  const double a = abs(x);
  double y;
  if (high(a) <= 0x3FEFFFFF) {
    static const double c[] = {0x1.b4c75ab274c53p-41, 0x1.611a561d87defp-33, 0x1.ae64671b18f5cp-26, 0x1.71de3a465b1e4p-19, 0x1.a01a01a02899dp-13, 0x1.11111111110a6p-7, 0x1.5555555555556p-3};
    const double v = mul(a, a);
    y = fma(mul(v, poly(v, c)), a, a);
  } else {
    const double t = fma(a, 0x1.71547652b82fep+0, kShift), k = add(t, -kShift);
    const uint32_t twice = uint32_t(high(a)) << 1;
    const bool small = twice < 2142496327u;
    const double r = small ? a : fma(k, -0x1.abc9e3b39803fp-56, fma(k, -0x1.62e42fefa39efp-1, a));
    const int n = small ? 0 : int(low(t) - 1u);
    const double p = power2(n == 1024 ? 1023 : n);
    double e = fma(expm1_poly(r), p, sub(p, .5));
    if (n == 1024) e = add(e, e);
    y = a >= 0x1.633ce8fb9f87ep+9 ? kInf : add(e, div(e, fma(e, 2, 1)));
  }
  return copysign(y, x);
}
double f64_cosh(double x) {
  const double a = abs(x);
  if (uint32_t(high(a)) > 1082536910u) { const double y = x <= kInf ? kInf : x; return add(y, y); }
  const Parts e = exp_parts(a);
  const double p = times2(e.p, e.n - 2), y = fma(rcp(p), .0625, p);
  return add(y, y);
}
double f64_tanh(double x) {
  const double a = abs(x);
  if (a < 0x1.4f92224dd2f1ap-1 || is_nan(a)) {
    static const double c[] = {-0x1.0bc46e2f5e964p-16, 0x1.4359f420afc3dp-14, -0x1.df9f0728c5d84p-13, 0x1.337d1cec4f033p-11, -0x1.7d6e9674335b3p-10, 0x1.d6d000d7aad3dp-9, -0x1.226e1f3cf1ef5p-7,
        0x1.664f47ec0c8cfp-6, -0x1.ba1ba1b80ab4p-5, 0x1.111111110fa4ap-3, -0x1.555555555555p-2, 0};
    const double v = mul(x, x);
    return fma(poly(v, c), x, x);
  }
  static const double c[] = {0x1.ae904a4741b81p-26, 0x1.28a27f89b6999p-22, 0x1.71de715ff7e07p-19, 0x1.a019a6b0ac45ap-16, 0x1.a01a017eed94fp-13, 0x1.6c16c17f2a71bp-10, 0x1.11111111173c4p-7,
      0x1.555555555211ap-5, 0x1.555555555554p-3, 0x1.0000000000005p-1};
  const double t = add(a, a);
  const float n = __builtin_rintf(float(t) * 1.4426950216293335f);
  const double r = fma(double(n), -0x1.62e42fefa39efp-1, t), p = double(ex2(n));
  const double q = rcp(sub(2, fma(neg(fma(mul(r, poly(r, c)), r, r)), p, sub(1, p))));
  return copysign(high(a) > 1077088193 ? 1 : fma(q, -2, 1), x);
}
double f64_asinh(double x) {
  const double a = abs(x), s = fma(x, x, 1);
  const bool large = uint32_t(high(a)) > 1138753535u;
  const double r = start_rsqrt(s), e = fma(s, neg(mul(r, r)), 1), q = rcp(fma(s, fma(fma(e, .375, .5), mul(e, r), r), 1));
  const double y = log1p_(large ? a : fma(a, mul(a, q), a));
  return copysign(large ? add(y, kLn2) : y, x);
}
double f64_acosh(double x) {
  const double t = add(x, -1), s = fma(x, x, -1);
  const bool large = uint32_t(high(t)) > 1127219199u;
  const double y = log1p_(add(t, large ? -0x1.0000000000001p+0 : high(t) == 0 ? 0 : root(s)));
  return large ? add(y, kLn2) : y;
}
double f64_atanh(double x) {
  const double a = abs(x);
  return copysign(mul(log1p_(div(add(a, a), sub(1, a))), .5), x);
}

double f64_sqrt(double x) { return x >= 0 ? __builtin_sqrt(x) : rounding::sqrt<F64, rounding::rn>(x); }
double f64_rsqrt(double x) { return ptx::approx::refined(x); }
double f64_cbrt(double x) {
  double a = abs(x);
  int e = high(a) >> 20, down = 0;
  if (e == 0) a = mul(a, 0x1p54), e = high(a) >> 20, down = -18;
  const int n = int(__builtin_rintf(float(e - 1022) * 0.3333333432674408f));
  const double y = times2(a, -3 * n), r = double(ex2(lg2(float(y)) * 0.3333333432674408f)), s = mul(r, r);
  const double z = fma(r, mul(fma(s, neg(r), y), rcp(fma(times2(s, 1), r, y))), r), twice = add(x, x);
  return twice == x || is_nan(x) ? twice : copysign(times2(z, n + down), x);
}
double f64_rcbrt(double x) {
  double a = abs(x);
  int e = high(a) >> 20, down = 0;
  if (e == 0) a = mul(a, 0x1p54), e = high(a) >> 20, down = 18;
  const int n = int(__builtin_rintf(float(e - 1022) * 0.3333333432674408f));
  const double y = times2(a, -3 * n), r = double(ex2(lg2(float(y)) * -0.3333333432674408f)), s = mul(r, r), m = neg(mul(y, r));
  const double t = fma(neg(m), neg(fma(r, r, neg(s))), fma(s, neg(fma(y, r, m)), fma(s, m, 1)));
  const double z = fma(fma(t, 0x1.c71c71c71c71cp-3, 0x1.5555555555555p-2), mul(t, r), r), twice = add(x, x);
  if (twice == x) return copysign(words(0, uint32_t(high(x)) ^ 0x7FF00000u), x);
  return copysign(is_nan(x) ? twice : times2(z, down - n), x);
}

double f64_erf(double x) {
  static const double c[] = {-0x1.0679afba6f279p-48, 0x1.7088fdb46fa5fp-43, -0x1.df9f9b976a9b2p-39, 0x1.7f1f5590cc332p-35, -0x1.a28a3cd2d56c4p-32, 0x1.485ee67835925p-29, -0x1.76db45919f583p-27,
      0x1.2d698d98c8d71p-25, -0x1.20a2c7155d5c6p-24, -0x1.1d29b37ca1397p-27, 0x1.2ef6cc0f67a49p-21, -0x1.102b892333b6fp-19, 0x1.a30375ba9a84ep-19, 0x1.aad18dedea43ep-19, -0x1.f05355bc5b225p-16,
          0x1.0e37a3108bc8bp-14, 0x1.b292d828e5cb2p-16, -0x1.356626ebf9bfap-11, 0x1.bca68f73d6afcp-10, -0x1.b6b69ebbc280bp-13, -0x1.396685912a453p-6, 0x1.a4f4e2a1abef8p-4, 0x1.45f306dc9c8bbp-1,
              0x1.06eba8214db69p-3}, d[] = {0x1.ae904a4741b81p-26, 0x1.28a27f89b6999p-22, 0x1.71de715ff7e07p-19, 0x1.a019a6b0ac45ap-16, 0x1.a01a017eed94fp-13, 0x1.6c16c17f2a71bp-10,
                  0x1.11111111173c4p-7, 0x1.555555555211ap-5, 0x1.555555555554p-3, 0x1.0000000000005p-1};
  const double a = abs(x), p = poly(a, c), t = fma(p, a, a);
  const float n = __builtin_rintf(float(t) * -1.4426950216293335f);
  const double r = fma(double(n), -0x1.62e42fefa39efp-1, neg(t)), e = double(ex2(n));
  const double y = fma(neg(add(r, fma(mul(r, poly(r, d)), r, neg(fma(p, a, sub(a, t)))))), e, sub(1, e));
  return copysign(a >= 0x1.7afb48dc96626p+2 ? 1 : y, x);
}
double f64_erfc(double x) { return erfc_(x); }
double f64_erfcx(double x) {
  double y;
  if (fabsf(upper(x)) < 3.f) {
    const Tail t = tail(abs(x));
    y = fma(t.c, t.r, t.q);
  } else {
    static const double c[] = {-0x1.d88p+4, 6.5625, -1.875, .75, -.5, 1};
    const double r = div(1, x);
    y = mul(mul(r, 0x1.20dd750429b6dp-1), poly(mul(r, r), c));
  }
  if (high(x) >= 0) return y;
  const double s = mul(x, x), e = exp_(s), t = add(e, e);
  return t == kInf ? kInf : sub(fma(t, fma(x, x, neg(s)), t), y);
}
double f64_erfinv(double x) {
  double y;
  if (fabsf(upper(x)) < 1.875f) {
    const double l = log_short(fma(x, neg(x), 1));
    if (uint32_t(high(l)) < 0xC0190000u) y = inverse_middle(l);
    else {
      const double r = f64_sqrt(neg(l));
      static const double a[] = {0x1.3040f87dbd932p-29, 0x1.85cbe52878635p-24, -0x1.2777453dd3955p-22, 0x1.395abcd554c6cp-26, 0x1.936388a3790adp-20, -0x1.0d5db812b5083p-18, 0x1.8860cd5d652f6p-19,
          0x1.a29a0cacdfb23p-17, -0x1.8cef1f80281f2p-15, 0x1.1e684d0b9188ap-14, 0x1.932cd54c8a222p-16, -0x1.7448a89ef8aa3p-12, 0x1.f3cc55ad40c25p-11, -0x1.ba924132f38b1p-10, 0x1.468eeca533cf8p-9,
              -0x1.ebadabb891bbdp-9, 0x1.5ffcfe5b76afcp-8, 0x1.0158a6d641d39p+0, 0x1.8abcc380d5a48p+1}, b[] = {-0x1.dcec3a7785389p-36, -0x1.18feec0e38727p-32, 0x1.9e6bf2dda45e3p-30,
                  -0x1.0468fb24e2f5fp-28, 0x1.05ac6a8fba182p-27, -0x1.0102e495fb9cp-26, 0x1.f4c20e1334af8p-26, -0x1.22d220fdf9c3ep-24, 0x1.ebc8bb824cb54p-23, -0x1.0a8d40ea372ccp-20,
                      0x1.2fbd29d093d2bp-18, -0x1.4a3497e1e0facp-16, 0x1.3ebf4eb00938fp-14, -0x1.c2f36a8fc5d53p-13, -0x1.22ea5df04047cp-13, 0x1.02a30d1fba0dcp+0, 0x1.3664ddd1ad7fbp+2};
      y = high(r) <= 1074790399 ? poly(add(r, -3.25), a) : poly(add(r, -5), b);
    }
  } else y = is_nan(x) ? x : abs(x) == 1 ? kInf : nan();
  return mul(x, y);
}
double f64_erfcinv(double x) {
  const double other = sub(2, x);
  if (x >= 0x1.fa4d2ad8f904dp-11 && x <= 0x1.ffc0b65aa4e0ep+0) { const double y = inverse_middle(log_short(mul(other, x))); return fma(y, neg(x), y); }
  const bool above = high(x) > 0x3FEFFFFF;
  const double t = above ? other : x;
  double y;
  if (upper(t) >= 6.110554228409837e-13f) {
    static const double a[] = {0x1.be9222591afabp-1, 0x1.0a0e7333839aap+1, 0x1.8768cf7e57d5cp+1, 0x1.b77e7e28da583p+1, 0x1.34f26a4f99cf9p+0, 0x1.1f674adb019edp-3, 0x1.5ddae9506431dp-8,
        0x1.ada49aa32489cp-15}, b[] = {1, 0x1.1e90ff51c2197p+1, 0x1.11ea3a7cf382p+2, 0x1.1a0e4a4749594p+2, 0x1.d4e977d38c14dp+1, 0x1.37fd567ec0d5fp+0, 0x1.1fb9d7f676033p-3, 0x1.5ddcdf98946e4p-8,
            0x1.ada42d79d8dbbp-15};
    const double r = root_below(neg(log_short(t)));
    y = div(poly(r, a), mul(r, poly(r, b)));
  } else {
    static const double a[] = {0x1.8e2101c71b0bfp-1, 0x1.a2013964e259cp+0, 0x1.abfe90921be68p-2, 0x1.7e41314de00d4p-6, 0x1.11bd487102e94p-12}, b[] = {1, 0x1.59895c30baa54p+0,
        0x1.ae8e5956a143fp+0, 0x1.acce85ff7383dp-2, 0x1.7e43b6cac34fep-6, 0x1.11bd08289eb12p-12};
    const double r = f64_rsqrt(neg(log_(t)));
    y = div(poly(r, a), mul(r, poly(r, b)));
  }
  return above ? neg(y) : y;
}
double f64_normcdf(double x) {
  if (abs(x) > 38.5) x = copysign(38.5, x);
  const double a = mul(x, -0x1.6a09e667f3bcdp-1), b = fma(x, 0x1.bdd3413b26456p-55, fma(x, -0x1.6a09e667f3bcdp-1, neg(a))), t = add(a, b);
  double y = erfc_(t);
  if (uint32_t(high(x)) >= uint32_t(-1074790399)) y = fma(mul(mul(t, -2), y), add(sub(a, t), b), y);
  return mul(y, .5);
}
double f64_normcdfinv(double x) { const double y = f64_erfcinv(add(x, x)); return add(fma(y, -0x1.6a09e667f3bccp+0, mul(y, -0x1.21165f626cdd5p-53)), 0); }

double f64_lgamma(double x) {
  const double a = abs(x);
  if (is_nan(x)) return add(x, x);
  const double y = lgamma_above_0(a);
  if (high(x) >= 0) return y;
  if (a == to_whole(a)) return kInf;
  if (high(a) < 0x3C000000) return neg(log_(a));
  int64_t n;
  const double r = half_turns(a, n);
  const double s = wave(r, uint32_t(n));
  return sub(log_(div(kPi, mul(a, abs(s)))), y);
}
double f64_tgamma(double x) {
  const float h = upper(x);
  if (is_nan(x)) return add(x, x);
  if (x >= 0) {
    if (h < 2.25f) {
      double t = x, y = 1;
      if (h >= 2.1875f) t = add(x, -1), y = t;
      if (h >= 2.0625f) y = fma(t, y, neg(y)), t = add(t, -1); else y = 1, t = x;
      if (h >= 1.9375f) y = fma(t, y, neg(y)), t = add(t, -1); else y = 1, t = x;
      const bool above = h >= 1.75f;
      if (above) t = add(t, -1); else t = x;
      const double g = gamma_near(t);
      return div(y, above ? g : mul(x, g));
    }
    const Double l = log_double(x);
    const double m = add(x, -.5), a = mul(l.h, m), b = fma(l.l, m, fma(l.h, m, neg(a))), s = add(a, b), k = sub(s, x);
    const double lost = add(add(b, sub(a, s)), sub(sub(s, k), x)), t = add(k, lost), e = exp_(t), g = fma(add(lost, sub(k, t)), e, e);
    const double y = fma(g, 0x1.40d931ff62706p+1, mul(g, -0x1.a6a0d6f814637p-53));
    return x >= 0x1.573fae561f648p+7 ? kInf : fma(stirling(rcp(x)), y, y);
  }
  if (x == to_whole(x)) return nan();
  if (h > -2.25f) {
    double t = x, y = x;
    if (h <= -2.1875f) y = fma(t, y, y), t = add(t, 1);
    if (h <= -2.0625f) y = fma(t, y, y), t = add(t, 1);
    if (h <= -1.9375f) y = fma(t, y, y), t = add(t, 1);
    if (h <= -1.75f) y = fma(t, y, y), t = add(t, 1);
    return div(1, mul(y, gamma_near(t)));
  }
  if (h > -3.611328125f) {
    int64_t n;
    const double r = half_turns(x, n);
    const double s = wave(r, uint32_t(n)), a = abs(x);
    const Parts e = exp_parts(a);
    const uint32_t odd = uint32_t(e.n);
    double g;
    if (odd + 1022u > 2044u) {
      const uint32_t w = odd + 2046u, half = w << 19 & 0xFFF00000u;
      g = mul(mul(words(0, half), e.p), words(0, (w << 20) - half));
    } else g = mul(e.p, power2(e.n));
    const double q = div(fma(g, 0x1.40d931ff62706p+0, mul(g, -0x1.a6a0d6f814637p-54)), mul(a, fma(stirling(rcp(a)), s, s)));
    const double m = add(a, -.5), p = power(a, neg(h > -3.529541015625f ? m : times2(m, -1)));
    return mul(p, h <= -3.529541015625f ? mul(p, q) : q);
  }
  const double f = __builtin_floor(x), k = __builtin_floor(mul(f, .5));
  return sub(f, add(k, k)) == 1 ? -0. : 0;
}

double f64_j0(double x) { return j0_(abs(x)); }
double f64_j1(double x) { return j1_signed(x); }
double f64_y0(double x) { return x < 0 ? nan() : y0_(abs(x)); }
double f64_y1(double x) { return x == 0 ? -kInf : x < 0 ? nan() : y1_(abs(x)); }
double f64_jn(int n, double x) {
  if (n == 0) return j0_(abs(x));
  if (n == 1) return j1_signed(x);
  if (n < 0) return nan();
  if (x == 0) return n & 1 ? x : 0;
  const double a = abs(x), t = div(2, x);
  if (a > double(n - 1)) {
    double y = j1_signed(x), before = j0_(a);
    for (int i = 1; i < n; ++i) { const double next = fma(mul(t, i), y, neg(before)); before = y, y = next; }
    return y;
  }
  const uint32_t m = (uint32_t(n) + rounding::integer<F64, unsigned, rounding::rz>(f64_sqrt(mul(double(uint32_t(n)), 60)))) & ~1u;
  if (a < mul(double(m), 1e-14)) {
    double y = 1;
    uint32_t i = 1;
    do y = mul(y, div(mul(x, .5), double(i))); while (y != 0 && i++ < uint32_t(n));
    return y != 0 ? y : n & 1 ? mul(x, 0) : 0;
  }
  double y = 1, before = 0, answer = 0, sum = 0;
  for (uint32_t i = m; i; --i) {
    double next = fma(mul(t, double(i)), y, neg(before));
    if (double(fabsf(float(next))) > 0x1.c6bf52634p+49) next = mul(next, 1e-15), y = mul(y, 1e-15), answer = mul(answer, 1e-15), sum = mul(sum, 1e-15);
    if (i - 1 == uint32_t(n)) answer = next;
    if (i & 1) sum = fma(next, 2, sum);
    before = y, y = next;
  }
  return div(answer, sub(sum, y));
}
double f64_yn(int n, double x) {
  if (n == 0) return f64_y0(x);
  if (n == 1) return f64_y1(x);
  if (n < 0 || !(x >= 0)) return nan();
  if (x < 0x1p-1022) return -kInf;
  const double t = div(2, x);
  double y = y1_(abs(x)), before = y0_(abs(x));
  for (int i = 1; i < n; ++i) { const double next = fma(mul(t, i), y, neg(before)); before = y, y = next; }
  return is_nan(y) ? -kInf : y;
}
double f64_cyl_bessel_i0(double x) {
  const double a = abs(x);
  if (uint32_t(high(a)) - 1076238844u > 127526403u) {
    static const double c[] = {0x1.4d7f592957da6p-130, 0x1.8c41d50ab516fp-122, 0x1.95dda3f2c417bp-111, 0x1.367189a01363ep-101, 0x1.e90745678b866p-92, 0x1.416d14fa3a4bdp-82, 0x1.69d021fde720ep-73,
        0x1.5601014e9543p-64, 0x1.0b313c032523p-55, 0x1.522a42ffef89p-47, 0x1.522a440809476p-39, 0x1.02e85c07ba843p-31, 0x1.23456789b9de8p-24, 0x1.c71c71c71b63cp-18, 0x1.c71c71c71c7c2p-12,
            0x1.ffffffffffffbp-7, .25, 1};
    return poly(mul(a, a), c);
  }
  static const double c[] = {0x1.2f851fc237b1dp+32, 0x1.fefdd4ff37461p+32, -0x1.a8a1907f57f7p+32, 0x1.10b6852851c22p+31, -0x1.925fc57ccb35p+28, 0x1.85261a7176974p+25, -0x1.06bfa24be44dbp+22,
      0x1.003cc0da58b08p+18, -0x1.6e73aa6a2c47ap+13, 0x1.85e17bc10541ap+8, -0x1.16c6690365068p+3, 0x1.934e08086004cp-2, 0x1.6aa7c7d428943p-4, 0x1.6eac2735a091ep-5, 0x1.debaa90561e71p-6,
          0x1.cb94ddfd23f7p-6, 0x1.9884533d30179p-5, 0x1.9884533d43657p-2};
  const Growing g = bessel_i(a, c);
  return mul(g.by, mul(mul(g.size, g.p), g.by));
}
double f64_cyl_bessel_i1(double x) {
  const double a = abs(x);
  if (uint32_t(high(a)) - 1076232192u > 127533055u) {
    static const double c[] = {0x1.68d52e367973fp-125, 0x1.76b71c28918bp-117, 0x1.8082fe6606acbp-106, 0x1.0ec04908e2753p-96, 0x1.8d983808a730dp-87, 0x1.e21624af0555ap-78, 0x1.f18024073231ep-69,
        0x1.ab810d07c53a4p-60, 0x1.2c97677fab629p-51, 0x1.522a42918d8a1p-43, 0x1.27e4fb8f617fcp-35, 0x1.845c8a0abd799p-28, 0x1.6c16c16c369a2p-21, 0x1.c71c71c71a4b2p-15, 0x1.5555555555681p-9,
            0x1.ffffffffffff1p-5};
    const double v = mul(x, x);
    return fma(x, mul(poly(v, c), v), mul(x, .5));
  }
  static const double c[] = {0x1.8729da7e5a092p+30, -0x1.a9923a6810426p+33, 0x1.15d3db3c5ffep+33, -0x1.4d2d89a3913c1p+31, 0x1.dcdff9b080398p+28, -0x1.c5f2e01fb2ff9p+25, 0x1.2fcfb5fd5415p+22,
      -0x1.26d4cd831fc06p+18, 0x1.a49abc2cad407p+13, -0x1.bf09a8d0b4bcfp+8, 0x1.3f8f8f6f2689p+3, -0x1.d6e31961ece73p-2, -0x1.bbdc121c5123bp-4, -0x1.d76aacf55fc53p-5, -0x1.4f1c4ff86494bp-5,
          -0x1.7efc0e3c7167ep-5, -0x1.32633e6decf48p-3, 0x1.9884533d43649p-2};
  const Growing g = bessel_i(a, c);
  return copysign(mul(mul(mul(g.p, g.size), g.by), g.by), x);
}

double f64_pow(double x, double y) {
  if (x == 1 || y == 0) return 1;
  const double a = abs(x), b = abs(y);
  const uint32_t hx = uint32_t(high(x));
  const int e = int(uint32_t(high(y)) >> 20 & 2047u) - 1012;
  const bool odd = uint32_t(e) < 64u && bits<uint64_t>(y) << e == 1ull << 63 && b != .5, down = high(y) < 0;
  if (is_nan(x) || is_nan(y)) return add(x, y);
  if (b == kInf) return x == -1 ? 1 : (a > 1) != down ? kInf : 0;
  if (a == kInf) return copysign(down ? 0 : kInf, high(x) < 0 && odd ? -1. : 1.);
  if (x == 0) { const uint32_t w = odd ? hx : 0; return words(0, down ? w | 0x7FF00000u : w); }
  const double r = power(a, y);
  if (high(x) >= 0) return r;
  return y != to_whole(y) ? nan() : odd ? neg(r) : r;
}
double f64_powi(double x, int n) {
  uint32_t k = n < 0 ? 0u - uint32_t(n) : uint32_t(n);
  double y = k & 1 ? x : 1;
  while (k >>= 1) { x = mul(x, x); if (k & 1) y = mul(x, y); }
  return n < 0 ? div(1, y) : y;
}
double f64_hypot(double x, double y) {
  const uint64_t p = bits<uint64_t>(abs(x)), q = bits<uint64_t>(abs(y));
  const double little = bits<double>(p < q ? p : q), big = bits<double>(p < q ? q : p);
  if (uint32_t(high(little)) >= 0x7FF00000u) return little;
  if (little == 0) return big;
  const Scale k = scale(big);
  const double a = mul(k.by, little), b = mul(k.by, big);
  return root_of(fma(b, b, mul(a, a)), k.back);
}
double f64_rhypot(double x, double y) {
  const uint64_t p = bits<uint64_t>(abs(x)), q = bits<uint64_t>(abs(y));
  const double little = bits<double>(p < q ? p : q), big = bits<double>(p < q ? q : p);
  const double by = scale(big).by, a = mul(by, little), b = mul(by, big), r = mul(by, root_below(fma(b, b, mul(a, a))));
  if (uint32_t(high(r)) < 0x7FF00000u) return r;
  return little == kInf ? 0 : is_nan(big) ? add(little, big) : big == kInf ? 0 : kInf;
}
double f64_norm3d(double x, double y, double z) { return length<3>({x, y, z}); }
double f64_norm4d(double x, double y, double z, double t) { return length<4>({x, y, z, t}); }
double f64_rnorm3d(double x, double y, double z) { return length_below<3>({x, y, z}); }
double f64_rnorm4d(double x, double y, double z, double t) { return length_below<4>({x, y, z, t}); }
double f64_norm(int n, const double* v) {
  const Many m = many(n, v);
  if (m.s == 0 || uint32_t(high(m.largest)) >= 0x7FF00000u) return m.largest;
  return root_of(fma(m.top, m.top, m.s), scale(m.largest).back);
}
double f64_rnorm(int n, const double* v) {
  const Many m = many(n, v);
  return m.largest == kInf ? 0 : mul(m.by, f64_rsqrt(fma(m.top, m.top, m.s)));
}

double f64_fmod(double x, double y) {
  if (is_nan(x) || is_nan(y)) return add(x, y);
  if (abs(x) == kInf || y == 0) return nan();
  return copysign(__builtin_fmod(x, y), x);
}
double f64_remainder(double x, double y) { int q; return f64_remquo(x, y, &q); }
double f64_remquo(double x, double y, int* quotient) {
  *quotient = 0;
  if (is_nan(x) || is_nan(y)) return add(x, y);
  if (abs(x) == kInf || y == 0) return nan();
  int q = 0;
  const double r = __builtin_remquo(abs(x), abs(y), &q);
  *quotient = (high(x) < 0) != (high(y) < 0) ? -(q & 7) : q & 7;
  return bits<double>(bits<uint64_t>(r) ^ (bits<uint64_t>(x) >> 63 << 63));
}
double f64_fdim(double x, double y) { return x <= y ? 0 : sub(x, y); }
double f64_fmax(double x, double y) { return is_nan(x) && is_nan(y) ? add(x, y) : is_nan(x) ? y : is_nan(y) ? x : x > y || (x == y && high(x) >= 0) ? x : y; }
double f64_fmin(double x, double y) { return is_nan(x) && is_nan(y) ? add(x, y) : is_nan(x) ? y : is_nan(y) ? x : x < y || (x == y && high(x) < 0) ? x : y; }
double f64_fused(double x, double y, double z) { return fma(x, y, z); }
double f64_fabs(double x) { return abs(x); }
double f64_nextafter(double x, double y) {
  if (is_nan(x) || is_nan(y)) return add(x, y);
  if (x == y) return x == 0 ? y : x;
  if (x == 0) return copysign(0x1p-1074, y);
  return bits<double>(bits<uint64_t>(x) + ((x < y) == (x > 0) ? 1 : -1));
}
double f64_floor(double x) { return is_nan(x) ? add(x, x) : __builtin_floor(x); }
double f64_ceil(double x) { return is_nan(x) ? add(x, x) : __builtin_ceil(x); }
double f64_trunc(double x) { return to_whole(x); }
double f64_rint(double x) { return to_nearest(x); }
double f64_nearbyint(double x) { return to_nearest(x); }
double f64_round(double x) { return to_whole(rounding::add<F64, rounding::rz>(x, copysign(.5, x))); }
long long f64_llrint(double x) { return rounding::integer<F64, long long, rounding::rn>(x); }
long long f64_llround(double x) { return whole(f64_round(x)); }
double f64_modf(double x, double* i) {
  *i = to_whole(x);
  return x == *i ? copysign(0, x) : sub(x, *i);
}
double f64_frexp(double x, int* e) {
  *e = 0;
  if (is_nan(x) || x == 0 || abs(x) == kInf) return add(x, x);
  int down = 0;
  if ((uint32_t(high(x)) & 0x7FF00000u) == 0) x = mul(x, 0x1p54), down = -54;
  *e = int(uint32_t(high(x)) >> 20 & 2047u) - 1022 + down;
  return bits<double>((bits<uint64_t>(x) & 0x800FFFFFFFFFFFFFull) | 0x3FE0000000000000ull);
}
double f64_ldexp(double x, int n) {
  n = n < -2099 ? -2099 : n > 2099 ? 2099 : n;
  if (uint32_t(n + 216) < 433u) return mul(mul(mul(mul(x, power2(n)), 1), 1), 1);
  const int k = n + 4092, q = k >> 2;
  const double by = words(0, uint32_t(q) << 20);
  return mul(mul(mul(mul(x, words(0, uint32_t(k - 3 * q) << 20)), by), by), by);
}
double f64_scalbln(double x, long n) { return f64_ldexp(x, n < INT32_MIN ? INT32_MIN : n > INT32_MAX ? INT32_MAX : int(n)); }

}  // namespace math64
}  // namespace emu
