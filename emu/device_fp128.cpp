// SPDX-License-Identifier: Apache-2.0 AND BSL-1.0
// CUDA's functions of _Float128 with the bits of a GB10 (device_fp128.h).
//
// Sums, products, quotients, fused sums and square roots are exact and rounded once. nvcc has integer code for them, and so has this file.
// The others are sequences of FP64 operations, whose last bits hang on the sequence. CUDA's come from SLEEF, by Naoki Shibata and contributors, under the Boost Software License 1.0
// (NOTICE): numbers of three doubles, about 159 bits, beside an exponent of their own. The names here are other ones, the operations and their order are the same.
#include "device_fp128.h"

#include <string.h>

namespace emu {
namespace fp128 {
namespace {
__extension__ typedef unsigned __int128 u128;
typedef uint64_t u64;
typedef int64_t i64;

// ---- integers: a number is its word, and a finite one is fraction * 2^power ------------------------------------------------------------------------------------------------------
constexpr u128 kSign = u128(1) << 127, kOne = u128(1) << 112, kInfinity = u128(0x7FFF) << 112, kQuiet = u128(1) << 111;
u128 of(Words w) { return u128(w.high) << 64 | w.low; }
Words words(u128 w) { return {u64(w), u64(w >> 64)}; }
u128 size(u128 w) { return w & ~kSign; }
bool is_nan(u128 w) { return size(w) > kInfinity; }
bool is_infinite(u128 w) { return size(w) == kInfinity; }
int places(u128 v) { return u64(v >> 64) ? 128 - __builtin_clzll(u64(v >> 64)) : u64(v) ? 64 - __builtin_clzll(u64(v)) : 0; }

struct Finite { bool minus; int power; u128 fraction; };
Finite finite(u128 w) {
  const int e = int(size(w) >> 112);
  Finite r = {bool(w >> 127), (e ? e : 1) - 16383 - 112, (w & (kOne - 1)) | (e ? kOne : 0)};
  if (!e && r.fraction) { const int by = 113 - places(r.fraction); r.fraction <<= by, r.power -= by; }
  return r;
}
// v * 2^power to the nearest, to even; the last place of v also stands for all that is below it. v has 115 places or more, or is exact.
u128 rounded(bool minus, u128 v, int power) {
  const u128 sign = minus ? kSign : 0;
  if (!v) return sign;
  const int by = 128 - places(v);
  v <<= by, power -= by;
  int e = power + 127 + 16383, drop = 15;
  if (e < 1) drop += 1 - e, e = 1;
  if (drop > 128) drop = 129;
  u128 kept = drop > 127 ? 0 : v >> drop;
  const u128 half = drop > 128 ? 0 : u128(1) << (drop - 1), rest = drop > 127 ? v : v & ((half << 1) - 1);
  if (drop <= 128 && (rest > half || (rest == half && (kept & 1)))) kept++;
  const u128 r = (u128(e - 1) << 112) + kept;  // a carry goes into the exponent
  return sign | (e >= 32767 || r >= kInfinity ? kInfinity : r);
}
// Of two NaNs the one with the larger fraction, and of equal ones the positive one; it comes out quiet.
u128 larger_nan(u128 x, u128 y) {
  if (!is_nan(y)) return x | kQuiet;
  if (!is_nan(x)) return y | kQuiet;
  const u128 a = x & (kOne - 1), b = y & (kOne - 1);
  return (a > b || (a == b && !(x >> 127)) ? x : y) | kQuiet;
}
constexpr u128 kInvalid = kSign | kInfinity | kQuiet;

u128 add(u128 x, u128 y) {
  if (is_nan(x) || is_nan(y)) return larger_nan(x, y);
  if (is_infinite(x)) return is_infinite(y) && x != y ? kInvalid : x;
  if (is_infinite(y)) return y;
  if (size(x) < size(y)) { const u128 t = x; x = y, y = t; }
  if (!size(y)) return size(x) ? x : x & y;
  Finite a = finite(x), b = finite(y);
  const int by = a.power - b.power;
  a.fraction <<= 14, b.fraction <<= 14;
  const u128 moved = by > 127 ? 1 : by ? b.fraction >> by | ((b.fraction & ((u128(1) << by) - 1)) != 0) : b.fraction;
  if (a.minus == b.minus) return rounded(a.minus, a.fraction + moved, a.power - 14);
  return a.fraction == moved ? 0 : rounded(a.minus, a.fraction - moved, a.power - 14);
}
struct Wide { u128 high, low; };  // 256 bits
Wide product(u128 a, u128 b) {
  const u128 m = u64(-1), ll = (a & m) * (b & m), lh = (a & m) * (b >> 64), hl = (a >> 64) * (b & m), hh = (a >> 64) * (b >> 64), mid = (ll >> 64) + (lh & m) + (hl & m);
  return {hh + (lh >> 64) + (hl >> 64) + (mid >> 64), mid << 64 | (ll & m)};
}
u128 mul(u128 x, u128 y) {
  const u128 sign = (x ^ y) & kSign;
  if (is_nan(x) || is_nan(y) || (is_infinite(x) && !size(y)) || (is_infinite(y) && !size(x))) return sign | kInfinity | kQuiet;
  if (is_infinite(x) || is_infinite(y)) return sign | kInfinity;
  if (!size(x) || !size(y)) return sign;
  const Finite a = finite(x), b = finite(y);
  const Wide p = product(a.fraction << 15, b.fraction << 15);
  return rounded(sign, p.high | (p.low != 0), a.power + b.power - 30 + 128);
}
u128 divided(u128 x, u128 y) {
  const u128 sign = (x ^ y) & kSign;
  if (is_nan(x) || is_nan(y)) return larger_nan(x, y);
  if (is_infinite(x)) return is_infinite(y) ? kInvalid : sign | kInfinity;
  if (is_infinite(y)) return sign;
  if (!size(y)) return size(x) ? sign | kInfinity : kInvalid;
  if (!size(x)) return sign;
  const Finite a = finite(x), b = finite(y);
  u128 rest = a.fraction, q = 0;
  for (int i = 0; i < 117; i++) {
    q <<= 1;
    if (rest >= b.fraction) rest -= b.fraction, q |= 1;
    rest <<= 1;
  }
  return rounded(sign, q << 1 | (rest != 0), a.power - b.power - 117);
}
u128 fused(u128 x, u128 y, u128 z) {
  const bool invalid = (is_infinite(x) && !size(y)) || (is_infinite(y) && !size(x));
  if (is_nan(x) || is_nan(y)) return larger_nan(larger_nan(x, y), z);
  if (invalid) return larger_nan(kInvalid, z);
  if (is_nan(z)) return z | kQuiet;
  const u128 sign = (x ^ y) & kSign;
  if (is_infinite(x) || is_infinite(y)) return is_infinite(z) && (z & kSign) != sign ? kInvalid : sign | kInfinity;
  if (is_infinite(z)) return z;
  if (!size(x) || !size(y)) return size(z) ? z : z & sign;
  const Finite a = finite(x), b = finite(y);
  Wide p = product(a.fraction << 14, b.fraction << 14);  // 253 or 254 places
  int power = a.power + b.power - 28;
  bool minus = sign != 0;
  if (size(z)) {
    const Finite c = finite(z);
    Wide s = {c.fraction << 13, 0};  // 254 places
    int below = c.power - 13 - 128;
    if (below > power || (below == power && s.high > p.high)) {  // the one with the larger power stays
      const Wide t = p;
      const int u = power;
      const bool v = minus;
      p = s, s = t, power = below, below = u, minus = c.minus;
      if (v != minus) minus = minus, s = s;
    }
    const bool other = (sign != 0) != c.minus;
    const int by = power - below;
    u128 lost = 0;
    if (by > 255) lost = 1, s = {0, 0};
    else if (by > 127) lost = s.low | (by > 128 ? s.high << (256 - by) : 0), s = {0, by > 128 ? s.high >> (by - 128) : s.high};
    else if (by) lost = s.low << (128 - by), s = {s.high >> by, s.low >> by | s.high << (128 - by)};
    s.low |= lost != 0;
    if (!other) p.low += s.low, p.high += s.high + (p.low < s.low);
    else {
      if (p.high < s.high || (p.high == s.high && p.low < s.low)) { const Wide t = p; p = s, s = t, minus = !minus; }
      const bool borrow = p.low < s.low;
      p.low -= s.low, p.high -= s.high + borrow;
      if (!p.high && !p.low) return 0;
    }
  }
  if (!p.high) return rounded(minus, p.low, power);
  const int by = 128 - places(p.high);
  if (by) p.high = p.high << by | p.low >> (128 - by), p.low <<= by;
  return rounded(minus, p.high | (p.low != 0), power + 128 - by);
}
u128 root(u128 x) {
  if (is_nan(x)) return x | kQuiet;
  if (!size(x)) return x;
  if (x >> 127) return is_infinite(x) ? x | kQuiet : kInvalid;
  if (is_infinite(x)) return x;
  Finite a = finite(x);
  if (a.power & 1) a.fraction <<= 1, a.power--;
  // 116 places of the root of fraction * 2^118, two places of it at a time
  u128 rest = 0, r = 0;
  for (int i = 0; i < 116; i++) {
    const int at = 114 - 2 * i;
    rest = rest << 2 | (at >= 0 ? (a.fraction >> at) & 3 : 0);
    const u128 next = r << 2 | 1;
    r <<= 1;
    if (rest >= next) rest -= next, r |= 1;
  }
  return rounded(false, r << 1 | (rest != 0), (a.power - 116) / 2 - 1);
}
enum class Way { kZero, kDown, kUp, kAway, kEven };
u128 whole(u128 x, Way way) {
  if (is_nan(x)) return x | kQuiet;
  const int e = int(size(x) >> 112) - 16383;
  if (e >= 112 || !size(x)) return x;
  const bool minus = x >> 127;
  const u128 unit = e < 0 ? 0 : u128(1) << (112 - e), rest = e < 0 ? size(x) : x & (unit - 1), low = e < 0 ? 0 : size(x) - rest;
  if (!rest) return x;
  bool up = way == Way::kDown ? minus : way == Way::kUp ? !minus : false;
  if (way == Way::kAway) up = e >= -1 && (e < 0 || rest >= unit >> 1);
  if (way == Way::kEven) up = e < 0 ? size(x) > u128(16382) << 112 : rest > unit >> 1 || (rest == unit >> 1 && (e ? (low & unit) != 0 : true));
  return (x & kSign) | (up ? (e < 0 ? u128(16383) << 112 : low + unit) : low);
}

// ---- two and three doubles -------------------------------------------------------------------------------------------------------------------------------------------------------
struct Two { double a, b; };
struct Three { double a, b, c; };
struct Number { i64 e; Three t; };  // t * 2^(e - 16383), and 1 <= |t.a| < 2 but for zero, infinity and NaN
constexpr double kInf = __builtin_inf();
double fma(double a, double b, double c) { return __builtin_fma(a, b, c); }
u64 bits(double x) { u64 w; memcpy(&w, &x, 8); return w; }
double real(u64 w) { double x; memcpy(&x, &w, 8); return x; }
bool minus(double x) { return bits(x) >> 63; }
double flip(double x, double by) { return real(bits(x) ^ (bits(by) & 1ull << 63)); }
double power(i64 n) { return real(u64(n + 1023) << 52); }
i64 exponent(double x) { return i64(bits(x) >> 52 & 0x7FF) - 1023; }
double doubled(double x) { return real(bits(x) + (1ull << 52)); }
double cleared(double x, int n) { return real(bits(x) >> n << n); }

Two sum(double a, double b) { const double s = a + b, t = s - a; return {s, (a - (s - t)) + (b - t)}; }
Two sum(double a, double b, double f) {  // a + b * f
  const double s = fma(b, f, a), t = s - a;
  return {s, (a - (s - t)) + fma(b, f, -t)};
}
Two difference(double a, double b) { const double s = a - b, t = s - a; return {s, (a - (s - t)) - (b + t)}; }
Two difference(double a, double b, double f) {
  const double s = fma(-b, f, a), t = s - a;
  return {s, (a - (s - t)) - fma(b, f, t)};
}
Two joined(double large, double small) { const double s = large + small; return {s, (large - s) + small}; }
Two product(double a, double b) { const double p = a * b; return {p, fma(a, b, -p)}; }
Three ordered(Three x) {
  const Two u = joined(x.a, x.b), v = joined(u.b, x.c);
  return {u.a, v.a, v.b};
}
Three normal(Three x) {
  x = ordered(x);
  const Two u = joined(x.a, x.b);
  return {u.a, u.b, x.c};
}
Three scaled(Three x, double f) { return {x.a * f, x.b * f, x.c * f}; }
Three flipped(Three x, double by) { return {flip(x.a, by), flip(x.b, by), flip(x.c, by)}; }
Three negative(Three x) { return {-x.a, -x.b, -x.c}; }

Three add(Three x, Three y) {
  const Two s = sum(x.a, y.a), t = sum(x.b, y.b), u = sum(s.b, t.a);
  return normal({s.a, u.a, x.c + y.c + t.b + u.b});
}
Three sub(Three x, Three y) {
  const Two s = difference(x.a, y.a), t = difference(x.b, y.b), u = sum(s.b, t.a);
  return normal({s.a, u.a, x.c + -y.c + t.b + u.b});
}
Three loose(Two x, Three y) {
  const Two s = sum(x.a, y.a), t = sum(x.b, y.b), u = sum(s.b, t.a);
  return {s.a, u.a, t.b + u.b + y.c};
}
Three loose(double x, Three y) {
  const Two s = sum(x, y.a), u = sum(s.b, y.b);
  return {s.a, u.a, u.b + y.c};
}
Three add(double x, Three y) { return normal(loose(x, y)); }
Three times(double x, Three y) {
  const Two p = product(x, y.a), q = product(x, y.b), s = sum(p.b, q.a);
  return {p.a, s.a, fma(x, y.c, q.b) + s.b};
}
Three times(Two x, Two y) {
  const Two p = product(x.a, y.a), q = product(x.a, y.b), r = product(x.b, y.a), s = sum(p.b, q.a), t = sum(s.a, r.a);
  return {p.a, t.a, fma(x.b, y.b, q.b + r.b) + s.b + t.b};
}
Three times(Two x, Three y) {
  const Two p = product(x.a, y.a), q = product(x.a, y.b), r = product(x.b, y.a), s = sum(p.b, q.a), t = sum(s.a, r.a);
  return {p.a, t.a, fma(x.b, y.b, fma(x.a, y.c, q.b + r.b)) + s.b + t.b};
}
Three times(Three x, Three y) {
  const Two p = product(x.a, y.a), q = product(x.a, y.b), r = product(x.b, y.a), s = sum(p.b, q.a), t = sum(s.a, r.a);
  return {p.a, t.a, fma(x.c, y.a, fma(x.b, y.b, fma(x.a, y.c, q.b + r.b))) + s.b + t.b};
}
Three mul(Three x, Three y) { return ordered(times(x, y)); }
Three square(Three x) { return mul(x, x); }
Two reciprocal(Two y) {
  const double r = 1 / y.a;
  return {r, r * fma(r, -y.b, fma(-y.a, r, 1))};
}
Two reciprocal(double y) {
  const double r = 1 / y;
  return {r, r * fma(-y, r, 1)};
}
Three reciprocal(Three y) {
  const Two r = reciprocal(Two{y.a, y.b});
  return loose(r, times(Two{-1 * r.a, -1 * r.b}, loose(-1, times(r, y))));
}
Three quotient(Three x, Three y) { return mul(x, reciprocal(y)); }
Three root(Three x) {
  const double t = __builtin_sqrt(x.a + x.b);
  const Two p = product(t, t), s = sum(x.a, p.a), q = {s.a, s.b + (x.b + p.b)}, r = reciprocal(t), m = product(q.a, r.a);
  const Two h = {.5 * m.a, .5 * fma(q.a, r.b, fma(q.b, r.a, m.b))};
  const Two i = reciprocal(h);
  const Three rest = loose(-1, times(i, h)), inverse = normal(loose(i, times(Two{-1 * i.a, -1 * i.b}, rest)));
  if (x.a == 0) return {0, 0, 0};
  return scaled(normal(times(add(x, times(h, h)), inverse)), .5);
}

// Polynomials, the lowest coefficient first. The upper part takes a power of the operand of its own, so many steps go side by side.
Two square(Two x) { const Two p = product(x.a, x.a); return {p.a, fma(x.a + x.a, x.b, p.b)}; }
Two step(Two x, Two low, Two high) {
  const Two p = product(x.a, high.a);
  const double e = fma(x.a, high.b, fma(x.b, high.a, p.b)), s = low.a + p.a;
  return {s, low.a - s + p.a + low.b + e};
}
int half(int n) { int h = 1; while (2 * h < n) h *= 2; return h; }
double series(double x, const double* c, int n) {
  if (n == 1) return c[0];
  const int h = half(n);
  double p = x;
  for (int i = 1; i < h; i *= 2) p *= p;
  return fma(p, series(x, c + h, n - h), series(x, c, h));
}
// top stands after the n coefficients.
Two series(Two x, const Two* c, int n, Two top) {
  if (n == 0) return top;
  if (n == 1) return step(x, c[0], top);
  const int h = half(n + 1);
  Two p = x;
  for (int i = 1; i < h; i *= 2) p = square(p);
  return step(p, series(x, c, h - 1, c[h - 1]), series(x, c + h, n - h, top));
}
Three step(Three x, Three low, Three high) {
  if (low.b == 0 && low.c == 0) return add(low.a, high.a == 1 && high.b == 0 && high.c == 0 ? x : mul(x, high));
  return add(low, mul(x, high));
}
Three series(Three x, const Three* c, int n) {
  if (n == 1) return c[0];
  if (n == 2) return step(x, c[0], c[1]);
  const int h = half(n);
  Three p = x;
  for (int i = 1; i < h; i *= 2) p = square(p);
  return add(series(x, c, h), mul(p, series(x, c + h, n - h)));
}
Three series(Three x, const Three* c, int n, Two top) {
  if (n == 1) return add(c[0], times(top, x));
  const int h = half(n + 1);
  Three p = x;
  for (int i = 1; i < h; i *= 2) p = square(p);
  if (h == n) return add(series(x, c, h), times(top, p));
  return add(series(x, c, h), mul(p, series(x, c + h, n - h, top)));
}
template <int L, int M> Three series(Three x, const Three (&low)[L], const Two (&mid)[M], Two top) { return series(x, low, L, series(Two{x.a, x.b}, mid, M, top)); }
template <int L, int M, int H> Three series(Three x, const Three (&low)[L], const Two (&mid)[M], const double (&high)[H]) { return series(x, low, mid, Two{series(x.a, high, H), 0}); }

// ---- with an exponent ------------------------------------------------------------------------------------------------------------------------------------------------------------
Number number(Three t) {  // of a t that has one to give
  const i64 e = exponent(t.a);
  return {e + 16383, scaled(t, power(-e))};
}
Number number(double x) {
  if (x == 0) return {15060, {x, 0, 0}};
  const i64 e = exponent(x);
  return {e + 16383, {e == 1024 ? x : x * power(-e), 0, 0}};
}
Number exactly(Three t) {  // t.a may be zero
  if (t.a == 0) return {15060, t};
  return number(t);
}
double twice(double x, i64 n) { const i64 h = n >> 1; return x * power(h) * power(n - h); }
Three plain(Number x) {
  if (!(bits(x.t.a) << 1 < 0x7FFull << 53)) return x.t;
  if (x.e > 17407) return {flip(kInf, x.t.a), 0, 0};
  if (x.t.a == 0 || x.e < 15103) return {flip(0, x.t.a), 0, 0};
  const i64 n = x.e - 16383;
  return {twice(x.t.a, n), twice(x.t.b, n), twice(x.t.c, n)};
}
bool is_nan(Number x) { return x.t.a != x.t.a; }
bool is_infinite(Number x) { return x.t.a == kInf || x.t.a == -kInf; }
bool is_zero(Number x) { return x.t.a == 0; }
Number flipped(Number x, double by) { return {x.e, flipped(x.t, by)}; }
Number absolute(Number x) { return flipped(x, x.t.a); }
int compared(Number x, Number y) {
  const double a = x.t.a, b = y.t.a;
  if (a >= 0 && b < 0) return 1;
  if (a < 0 && b >= 0) return -1;
  if (a == 0 && b == 0) return 0;
  if (minus(a) == minus(b) && x.e != y.e) return (x.e > y.e) != minus(a) ? 1 : -1;
  return a > b ? 1 : a < b ? -1 : x.t.b > y.t.b ? 1 : x.t.b < y.t.b ? -1 : x.t.c > y.t.c ? 1 : x.t.c < y.t.c ? -1 : 0;
}
Number total(Number x, Number y, bool less) {
  i64 by = y.e - x.e;
  if (is_zero(x) != is_zero(y)) by = is_zero(x) ? 1000000 : -1000000;
  if (by > 200) return less ? Number{y.e, negative(y.t)} : y;
  if (by < -200) return x;
  const double f = power(by);
  const Two s = less ? difference(x.t.a, y.t.a, f) : sum(x.t.a, y.t.a, f), t = less ? difference(x.t.b, y.t.b, f) : sum(x.t.b, y.t.b, f), u = sum(s.b, t.a);
  const Three r = normal({s.a, u.a, fma(less ? -y.t.c : y.t.c, f, x.t.c) + t.b + u.b});
  const i64 e = exponent(r.a);
  return {is_zero(x) ? y.e : e + x.e, scaled(r, power(-e))};
}
Number add(Number x, Number y) { return total(x, y, false); }
Number sub(Number x, Number y) { return total(x, y, true); }
Number held(Three r, i64 e) {
  const i64 n = exponent(r.a);
  r = scaled(r, power(-n));
  return {r.a == 0 ? 0 : e + n, r};
}
Number mul(Number x, Number y) { return held(normal(times(x.t, y.t)), x.e + y.e - 16383); }
Number quotient(Number x, Number y) { return held(normal(times(x.t, reciprocal(y.t))), x.e - y.e + 16383); }
Number root(Number x) {
  const Three t = scaled(x.t, x.e & 1 ? 1 : 2), r = root(t);
  const i64 n = exponent(r.a), e = i64(u64(x.e + 16383 + (1 << 21)) >> 1) - (1 << 20) + n;
  if (x.t.a == 0) return {e, {0, 0, 0}};
  return {e, scaled(r, power(-n))};
}

Number number(u128 w) {
  const u64 low = u64(w), high = u64(w >> 64), sign = high & 1ull << 63, m = ~0ull >> 12;
  i64 e = i64(high >> 48 & 0x7FFF);
  if (!size(w)) return {e, {real(sign), 0, 0}};
  if (e == 0x7FFF) return {e, {is_nan(w) ? __builtin_nan("") : real(sign | bits(kInf)), 0, 0}};
  Three t = {real(sign | 0x3FF0000000000000ull | ((high << 4 | low >> 60) & m)), real(sign | bits(real(0x3CB0000000000000ull | (low >> 8 & m)) - 0x1p-52)),
             real(sign | bits(real(0x3970000000000000ull | (low << 44 & m)) - 0x1p-104))};
  t = normal(t);
  if (e == 0) {
    t = normal({t.a - flip(1, t.a), t.b, t.c});
    const i64 n = exponent(t.a);
    t = scaled(t, power(-n)), e = n + 1;
    t.a = real(sign | bits(t.a));
  }
  return {e, t};
}
u128 rounded(Number x) {
  const u128 sign = minus(x.t.a) ? kSign : 0;
  if (is_nan(x)) return sign | ~kSign;
  if (x.t.a == 0) return sign;
  if (is_infinite(x)) return sign | kInfinity;
  Three t = flipped(x.t, x.t.a);
  const bool small = x.e < 1;
  i64 e = small ? 1 : x.e;
  if (x.e >= 2 && x.e <= 32765) {
    const bool below = t.a == 1 && t.b < 0;  // under a power of two there is one place more
    e -= below ? 2 : 1;
    if (below) t = {doubled(t.a), doubled(t.b), doubled(t.c)};
    double g = cleared(t.b + 0x1p-49, 4);
    t.c += t.b - (g - (0x1p-96 + 0x1p-49));
    const double d = cleared(t.a + 2, 1);
    t.b = g + (t.a - (d - 2));
    t.a = d - 0x1p-50;
    t.c = t.c + (0x1p-97 + 0x1p-60) - 0x1p-60;  // the last place: to the nearest, to even
    t.b += 0x1p-50 - 0x1p-97;
  } else {  // near the ends of the range the same with other steps, which differ in some ties
    const bool below = t.a == 1 && t.b < -0x1p-114 && e != 1;
    e -= below ? 2 : 1;
    t = scaled(t, below ? 2 : !small ? 1 : x.e < -120 ? 0 : real((u64(x.e) << 52) + bits(.5)));
    double g = cleared(t.b + 0x1p-49, 4);
    t.c += t.b - (g - (0x1p-96 + 0x1p-49));
    t.b = g;
    const double c = small ? 3 : 2, d = cleared(t.a + c, 1);
    g = t.b + (t.a - (d - c));
    t.c += (t.b - g) + (t.a - (d - c));
    t.a = d;
    t.b = cleared(g, 4);
    t.c += g - t.b;
    g = t.c < 0x1p-96 ? 0x1p-97 : 0;
    t.b -= g, t.c += g;
    g = t.b < 0x1p-49 ? 0x1p-50 : 0;
    t.a -= g, t.b += g;
    t.c = t.c + 0x1p-60 - 0x1p-60;
  }
  const u64 m = ~0ull >> 12;
  u128 r = u128(bits(t.a) >> 3 & (m >> 3)) << 64 | (bits(t.a) & m) << 61 | (bits(t.c) & m) >> 36;
  r += u128(bits(t.b) & m) << 11;
  u64 high = u64(r >> 64) & (small ? 0xFFFFFFFFFFFFull : 0x3FFFFFFFFFFFFull);
  high += u64(e) << 48;
  if (e > 32765) return sign | kInfinity;
  return sign | ((u128(high) << 64 | u64(r)) & ~kSign);
}

// ---- functions -------------------------------------------------------------------------------------------------------------------------------------------------------------------
constexpr Three kPi = {0x1.921fb54442d18p1, 0x1.1a62633145c07p-53, -0x1.f1976b7ed8fbcp-109}, kPi2 = {0x1.921fb54442d18p0, 0x1.1a62633145c07p-54, -0x1.f1976b7ed8fbcp-110}, kZero = {0, 0, 0}, kUnit = {1, 0, 0};
constexpr double kPerPi = 0x1.45f306dc9c883p-2, kPerLn2 = 0x1.71547652b82fep0;
// x less n times a constant, which comes in two parts.
Three less(Three x, double n, Three upper, Three lower) { return add(add(x, times(n, upper)), times(n, lower)); }
constexpr Three kMinusPi = {-0x1.921fb54442d18p1, -0x1.1a62633145c07p-53, 0}, kMinusPiLow = {0x1.f1976b7ed8fbcp-109, -0x1.4cf98e804177dp-163, -0x1.31d89cd9128a5p-217};
Three half_of(Three x) { return scaled(x, .5); }

// 1 / (2 pi), the first bits of it
constexpr u64 kPerTurn[] = {
  0x28be60db9391054a, 0x7f09d5f47d4d3770, 0x36d8a5664f10e410, 0x7f9458eaf7aef158, 0x6dc91b8e909374b8, 0x01924bba82746487, 0x3f877ac72c4a69cf, 0xba208d7d4baed121,
  0x3a671c09ad17df90, 0x4e64758e60d4ce7d, 0x272117e2ef7e4a0e, 0xc7fe25fff7816603, 0xfbcbc462d6829b47, 0xdb4d9fb3c9f2c26d, 0xd3d18fd9a797fa8b, 0x5d49eeb1faf97c5e,
  0xcf41ce7de294a4ba, 0x9afed7ec47e35742, 0x1580cc11bf1edaea, 0xfc33ef0826bd0d87, 0x6a78e45857b986c2, 0x19666157c5281a10, 0x237ff620135cc9cc, 0x41818555b29cea32,
  0x58389ef0231ad1f1, 0x0670d9f3773a024a, 0xa0d6711da2e58729, 0xb76bd13455c6414f, 0xa97fc1c14fdf8cfa, 0x0cb0b793e60c9f6e, 0xf0cf49bbdac797be, 0x27ce87cd72bc9fc7,
  0x61fc48641f1f091a, 0xbe9bb55dcb4c10ce, 0xc571852d674670f0, 0xb12b50534b174003, 0x119f618b5c78e6b1, 0xa6c0188cdf34ad25, 0xe9ed35554dfd8fb5, 0xc60428ff1d934aa7,
  0x592af5dc3e1f18d5, 0xec1eb9c545d59270, 0x36758ece2129f2c8, 0xc91de2b588d516ae, 0x47c006c2bc77f386, 0x7fcc67da87999855, 0xe651feeb361fdfad, 0xd948a27a0c982ff9,
  0xb3713bc24d9b350f, 0xd775f785b78ed624, 0xa6f78a08b4ba218a, 0x1356388cb2b185b8, 0xc232df78143005e9, 0xc77cd6f8060d04cb, 0x9884a0c05220d6e3, 0xbd5fec2b7cba4790,
  0xd29234d9c436376a, 0x9097ebb3985aa90a, 0x02ad2674fca9819f, 0xddd720f0a8e20f18, 0x5e1ce296a32bef75, 0xdbd8e98b72effd3b, 0xe06359f049917295, 0x4db672b4aa0a2358,
  0x709df24485098126, 0xd184b11671113172, 0x246c937cc5c02b50, 0xf539524a44357f7f, 0x2f80332507bbb39c, 0x3d4f84e03c7b30f9, 0xecca3e31e50164cf, 0x9c706cc24bbcd142,
  0xe704a21ec82ae7ed, 0x4bb0a491cbcc9edb, 0x55432429dc87f9da, 0xe5b2cc52859e789e, 0x506277fd25e53a21, 0x39b8a5cc665afb62, 0x0d97d7c3bf6eed26, 0x921b2919d09c9c4c,
  0x97636e0567c2796f, 0x094c634e5d3dc701, 0x4c0043035a0212d6, 0x3b8b242a91c0b9dd, 0x0935af699f7ddc92, 0x1bbbc5a7e9a523bd, 0xa46d1454f47c82b3, 0xcce6081f92fd5a18,
  0xec97cfb740d7501f, 0xe2614a549570190d, 0xc4361b4c920c9d53, 0x16f51c539b951170, 0x4242da7d4ab55985, 0x2741c9d4011776ce, 0xed315dba85fe61df, 0x5ad26e89c74a5a65,
  0xab333195052b5ab8, 0xa4227662141c8b2f, 0xa9012501dddc0c3c, 0xc9ff002a1c7a9270, 0x998f781920f765e5, 0xcfe8ff6510e32183, 0x77904c674e64a31c, 0x3779edc5cef7c20a,
  0xcdc568201724e016, 0xa48444363a03ebe0, 0x1b12fff6c3e40e1d, 0x8616456958aef2d8, 0x6e6271ef5004013c, 0xb489dd527dadbaee, 0xc8b6ea85028bc9a2, 0x5da0d90ccec246a5,
  0x03aa8e9470a8c76b, 0xbb6bc4899713709b, 0x671e8b65d5b020cf, 0xc0fdbc0263100ae6, 0x4c5b41ed0e454803, 0x16f0f63124bd52eb, 0x71a97293b34de9cd, 0xaa79a524aada10b7,
  0x7798c67be31d94a2, 0xda0df6ff2ae86b8c, 0x4577e86b8036bec3, 0x1993592dc17b4c19, 0x4a6fd595cebfd1ee, 0x7e5abcef9d77e4ca, 0x0c202afda3198572, 0xc10188be87793669,
  0x2ccf63c6d5c2734d, 0xba5093a92f84ed48, 0xccc6aabc2a1953e9, 0x707483cfc2f35e16, 0xddbe48c122dedc85, 0xe254e9b1b89b9bc0, 0x3afbd612a6edf6b1, 0x2e99aab3f3dd8740,
  0xb44b7c6c7066631d, 0xeb70f69221a8177d, 0xfd20318bfc2b26bb, 0x376f170fdb77b407, 0xf1e42db6ca8e8968, 0xe6abc024d4eb4115, 0xedad0b4a5fa012e9, 0xc1f683aa9da8565e,
  0xca84858b6df73f79, 0x7ebfb6e27f6fa25b, 0x1db93f2a419c200f, 0x855ba17fe1ff41cf, 0x8a0cd9d861860aba, 0xaf536bf9ecdb9b63, 0xce59e556efcc5235, 0xe105b7cc10cb71cd,
  0x5849739c326e32cc, 0x3f5b2fe88029391b, 0x0168375691dbc874, 0x8498a1172e52585c, 0x38159ac054a64dd5, 0x542df547b13c4cd7, 0xdb84f90c176a4ba1, 0x70ec874d8ca8692d,
  0xc2352c7a887dc5b9, 0x1a63ddffc9e000c3, 0x0b5023683353e669, 0x4834e8acc2974bd0, 0xbe6d32f684742f9f, 0x7076e6ef45eae068, 0xb2971a8205d54b95, 0x4009fc051fe181f8,
  0x5902c5235065b7af, 0xa1cabf76ad895acd, 0x225effbcc167afee, 0x53da9a2a0a9296b1, 0x13ef3e0b6616b5e5, 0x71fd235343698e88, 0x17d5e92c4fc5254e, 0x2000483321b75c6d,
  0xb7b27d582fc45953, 0x5ac1c06b2c233430, 0x2c92155443bec7b0, 0xdca54ec1a8cd5030, 0x1ef701b311783e8a, 0x53b232b5907cfa37, 0x991f361926cc6fb6, 0x70e5e935161df178,
  0xda44f6bc0f0eae91, 0x861197dd557d6f74, 0xb1a49b974bab3b51, 0x03908f8721f1187a, 0x7f4a7cf5b9f29f08, 0x8d645bf178022375, 0xfff89a9bb1bf6c30, 0x4224dd175f2cab5a,
  0xe75bb35edc8f9a84, 0x71aa73fdf7dcca6e, 0xb26d54402dc36cb8, 0x892e9d181f7962b6, 0x1d0b054343062065, 0x199f858a405d9ea7, 0xefbf7f7bd1558d9f, 0xb644f67b2e6ea2ff,
  0x25f109ea0c70dbbc, 0x4db16515aa362d6a, 0x2d03b333cb62448d, 0x15dbe2558b38f3a6, 0x6e4835aa979ae70a, 0x8fb317c45282ff7e, 0xfd385b4ee38b21b8, 0xa1353a6a6d3f347b,
  0xbbf24d4b984e4bd1, 0x084e323646c2bf20, 0x5a92bef6070be12d, 0x14e32653b3089537, 0x154ab5b1b0258642, 0xee1c0699255a5816, 0x89bb948fc3c45fc4, 0x6d7d3d72ff0b6f0d,
  0x3baf0d33177a1817, 0xb766e399fbcce4ae, 0x05f266d6186f15f8, 0x71a0d4440fb6121c, 0x7777470b68462bd1, 0x8b0875fcd6661eb6, 0x701527bea193ff01, 0x95ab9e794d88a248,
  0xab4e3724d9eaba15, 0x4e09a0a6f9f2a903, 0x546c4ce643b5ea52, 0x015a7c2c9969e21f, 0xe5d3220db47e6ce4, 0x8852a09ec873e637, 0x27d01551f70e9d38, 0x50bad9f7e77f97f5,
  0x17a919dedeab2ea8, 0xbd9548e20ad56e90, 0x421b96618a8860d1, 0xce79b8e27527b950, 0x3ed27a55bff283c7, 0x2296714afea53170, 0x74f3f143eb96b6e1, 0xb151d890e14ee188,
  0x651e4b21d8441ed3, 0x0a868b2004afd0e4, 0x09a2224f1e39312a, 0x1ef6f9708eb13abd, 0x09a299fdefe4834a, 0xe8d96c64cf42df2f, 0x77146918f749f778, 0x5a466526a54a6a0a,
  0x339a2d3b424827d1, 0x32a61398e09c08df, 0x1f8cae43e3bd69f9, 0xd585023c484aa76d, 0x535f9bd446696afe, 0x6d75b7e098776580, 0x8d85a7ceb12868a0, 0xdb7b5c9ea34e6a6e,
  0x20970c9ad6c9d1bb, 0x4d001dc034957d3f, 0x135640601c78384f, 0xe26ca57cd92a3c6b};
struct Turn { Three rest; int quarters; };
// An operand from 2^28 on: 45 bits of 1 / (2 pi) at a time, from where the product with the operand has less than a turn. What is left are quarters of a turn, up to the nearest, and the rest.
Turn turn(Number x) {
  i64 e = x.e - 16383 - (x.t.a == 1 || x.t.b < 0);
  if (e < 106) e = 106;
  const Number y = {x.e + 106 - e, x.t};
  const Three d = normal(plain(y));
  Three r = kZero;
  int q = 0;
  for (int i = 0; i < 8; i++) {
    const i64 at = e - 106 + 45 * i - 7;  // 45 bits, the first of which stands for 2^6
    const auto word = [&](i64 n) { return n < 0 ? 0 : kPerTurn[n]; };
    const i64 from = at + 64;  // so that it is not below zero
    const u64 w = from % 64 ? word(from / 64 - 1) << from % 64 | word(from / 64) >> (64 - from % 64) : word(from / 64 - 1);
    r = add(r, normal(times(double(w >> 19) * 0x1p-38 * power(-45 * i), d)));
    const double n = __builtin_rint(r.a * 4);
    q += int(n - 4 * __builtin_rint(r.a));
    r.a -= n * .25;
    r = normal(r);
  }
  r = normal(times(r, Three{0x1.921fb54442d18p2, 0x1.1a62633145c07p-52, -0x1.f1976b7ed8fbcp-108}));
  return {y.e < 16383 ? d : r, q};
}
constexpr i64 kFar = 16383 + 28, kTiny = 16383 - 0x300;

constexpr Three kSin3[] = {
  {1, 0, 0}, {-0x1.5555555555555p-3, -0x1.5555555555555p-57, -0x1.5551a17f11d76p-111},
  {0x1.1111111111111p-7, 0x1.1111111111111p-63, 0x1.200bf8bbbd89cp-120}, {-0x1.a01a01a01a01ap-13, -0x1.a01a01a019e76p-73, -0x1.dc3ee4801021dp-129}};
constexpr Two kSin2[] = {
  {0x1.71de3a556c734p-19, -0x1.c154f8ddc773cp-73}, {-0x1.ae64567f544e4p-26, 0x1.c062e06e97749p-80}, {0x1.6124613a86d09p-33, 0x1.f28e0abce42d7p-87},
  {-0x1.ae7f3e733b81fp-41, -0x1.1d768b1d37329p-97}, {0x1.952c77030ad4ap-49, 0x1.a719ddeb8f252p-103}, {-0x1.2f49b46814156p-57, 0x1.0479a670329b2p-111},
  {0x1.71b8ef6dcf358p-66, 0x1.e63e3f95e32eep-123}, {-0x1.761b41313e5f1p-75, -0x1.5cabb589acd26p-131}};
constexpr double kSin1[] = {0x1.3f3ccdb391e3bp-84, -0x1.d1aafa534e0dfp-94, 0x1.2592bbdcc8949p-103, -0x1.3d6d231699eedp-113};
Number sin(Number x) {
  Three d = plain(x);
  const double n = __builtin_rint(d.a * kPerPi);
  int q;
  if (x.e < kFar) q = int(n), d = less(d, n, kMinusPi, kMinusPiLow);
  else {
    const Turn t = turn(x);
    q = ((t.quarters & 3) * 2 + (t.rest.a > 0 ? 2 : 1)) >> 2;
    d = t.quarters & 1 ? add(t.rest, flipped(negative(kPi2), t.rest.a)) : t.rest;
  }
  const Three s = square(d), u = series(s, kSin3, kSin2, kSin1);
  if (x.e < kTiny) return x;
  return number(mul(u, flipped(d, q & 1 ? -1. : 1.)));
}
constexpr Three kCos3[] = {
  {1, 0, 0}, {-0x1.5555555555555p-3, -0x1.5555555555555p-57, -0x1.5551a17f11d76p-111},
  {0x1.1111111111111p-7, 0x1.1111111111111p-63, 0x1.200bf8bbbd89cp-120}, {-0x1.a01a01a01a01ap-13, -0x1.a01a01a019e76p-73, -0x1.dc3ee4801021dp-129}};
constexpr Two kCos2[] = {
  {0x1.71de3a556c734p-19, -0x1.c154f8ddc773cp-73}, {-0x1.ae64567f544e4p-26, 0x1.c062e06e97749p-80}, {0x1.6124613a86d09p-33, 0x1.f28e0abce42d7p-87},
  {-0x1.ae7f3e733b81fp-41, -0x1.1d768b1d37329p-97}, {0x1.952c77030ad4ap-49, 0x1.a719ddeb8f252p-103}, {-0x1.2f49b46814156p-57, 0x1.0479a670329b2p-111},
  {0x1.71b8ef6dcf358p-66, 0x1.e63e3f95e32eep-123}, {-0x1.761b41313e5f1p-75, -0x1.5cabb589acd26p-131}};
constexpr double kCos1[] = {0x1.3f3ccdb391e3bp-84, -0x1.d1aafa534e0dfp-94, 0x1.2592bbdcc8949p-103, -0x1.3d6d231699eedp-113};
constexpr Three kMinusPi2 = {-0x1.921fb54442d18p0, -0x1.1a62633145c07p-54, 0}, kMinusPi2Low = {0x1.f1976b7ed8fbcp-110, -0x1.4cf98e804177dp-164, -0x1.31d89cd9128a5p-218};
Number cos(Number x) {
  Three d = plain(x);
  const double n = fma(2, __builtin_rint(fma(d.a, kPerPi, -.5)), 1);
  int q;
  if (x.e < kFar) q = int(n), d = less(d, n, kMinusPi2, kMinusPi2Low);
  else {
    const Turn t = turn(x);
    q = ((t.quarters & 3) * 2 + (t.rest.a > 0 ? 8 : 7)) >> 1;
    d = t.quarters & 1 ? t.rest : add(t.rest, flipped(negative(kPi2), t.rest.a));
  }
  return number(flipped(mul(series(square(d), kCos3, kCos2, kCos1), d), q & 2 ? 1. : -1.));
}
constexpr Three kTan3[] = {
  {1, 0, 0}, {0x1.5555555555555p-2, 0x1.5555555555555p-56, 0x1.45e8398891e05p-110},
  {0x1.1111111111111p-3, 0x1.11111111111a7p-59, 0x1.f07fbc68f434ep-113}};
constexpr Two kTan2[] = {
  {0x1.ba1ba1ba1ba1cp-5, -0x1.7917917927ac4p-59}, {0x1.664f4882c10fap-6, -0x1.9a5287d7487a6p-63}, {0x1.226e355e6c23dp-7, -0x1.c292d5fe9cd77p-61},
  {0x1.d6d3d0e157dep-9, -0x1.27e51b0fbf831p-63}, {0x1.7da36452b75e3p-10, -0x1.38ac8a8af4676p-64}, {0x1.3558248036746p-11, 0x1.4cce393b83c4bp-70},
  {0x1.f57d7734d157fp-13, 0x1.3613a8f21bd7bp-67}, {0x1.967e18afcde1ap-14, -0x1.fabb2efe114fep-68}, {0x1.497d8ee9b0076p-15, -0x1.c7a256ad9a7d7p-69},
  {0x1.0b132d481d7fdp-16, -0x1.5ca260815d8dap-70}, {0x1.b0f72a6fb40f9p-18, 0x1.8a729927fa90fp-72}, {0x1.5ef311179dc5dp-19, -0x1.15942cbe0908p-73},
  {0x1.1c749da7df4bbp-20, -0x1.0dc409f7425a3p-74}};
constexpr double kTan1[] = {0x1.cd75dfb5b77f9p-22, 0x1.732ede652b98dp-23, 0x1.3fac73172d3edp-24, 0x1.5c0171b95b9efp-26, 0x1.7a3aa6e71c50dp-26};
Number tan(Number x) {
  Three d = plain(x);
  const double n = __builtin_rint(d.a * (2 * kPerPi));
  int q;
  if (x.e < kFar) q = int(n), d = less(d, n, kMinusPi2, kMinusPi2Low);
  else {
    const Turn t = turn(x);
    q = t.quarters, d = t.rest;
  }
  d = half_of(d);
  if (x.e < kTiny) return x;
  const Three u = mul(series(square(d), kTan3, kTan2, kTan1), d), y = add(-1, square(u)), s = scaled(u, -2);
  return number(normal(q & 1 ? times(negative(y), reciprocal(s)) : times(s, reciprocal(y))));
}

constexpr Three kMinusLn2 = {-0x1.62e42fefa39efp-1, -0x1.abc9e3b39803fp-56, 0}, kMinusLn2Low = {-0x1.7b57a079a1934p-111, 0x1.ace93a4ebe5d1p-165, 0x1.23a2a82ea0c24p-219};
constexpr Three kExp3[] = {
  {1, 0, 0}, {1, 0, 0},
  {0.5, 0, 0}, {0x1.5555555555555p-3, 0x1.555555555555p-57, 0x1.9b0e438a3dcafp-111}};
constexpr Two kExp2[] = {
  {0x1.5555555555555p-5, 0x1.5555555555559p-59}, {0x1.1111111111111p-7, 0x1.11111111549ccp-63}, {0x1.6c16c16c16c17p-10, -0x1.f49f49f4d396cp-65},
  {0x1.a01a01a01a01ap-13, 0x1.a018a87036aa4p-73}, {0x1.a01a01a01a01ap-16, 0x1.a01bd96d19cf1p-76}, {0x1.71de3a556c734p-19, -0x1.c075a9fac9bap-73},
  {0x1.27e4fb7789f5cp-22, 0x1.cabff14bc3484p-76}, {0x1.ae64567f544d9p-26, 0x1.2c8f3d2f3e4fep-80}, {0x1.1eed8eff8d8ap-29, 0x1.a6acd8258f69cp-83}};
constexpr double kExp1[] = {0x1.6124613a98bd7p-33, 0x1.93974a8bf472bp-37, 0x1.ae7f3c27718c2p-41, 0x1.ae7f3f768378p-45, 0x1.95554673aa2ep-49, 0x1.682f5629a836cp-53};
constexpr Three kExp23[] = {
  {1, 0, 0}, {0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56, 0x1.7e18ab2434937p-111},
  {0x1.ebfbdff82c58fp-3, -0x1.5e43a53e44da3p-57, -0x1.35efcb8d864b6p-112}, {0x1.c6b08d704a0cp-5, -0x1.d33162751335dp-59, 0x1.b5268d31a8a39p-113}};
constexpr Two kExp22[] = {
  {0x1.3b2ab6fba4e77p-7, 0x1.4e65df05a9f32p-62}, {0x1.5d87fe78a6731p-10, 0x1.0717f69ac5a73p-66}, {0x1.430912f86c787p-13, 0x1.bd2c2a2663b18p-67},
  {0x1.ffcbfc588b0c7p-17, -0x1.e53ac0c030366p-71}, {0x1.62c0223a5c824p-20, -0x1.380203cffa699p-79}, {0x1.b5253d395e7c4p-24, -0x1.2b59f5c2b70d7p-79},
  {0x1.e4cf5158b8ecap-28, -0x1.1535ae6e9c84cp-85}, {0x1.e8cac7351bb18p-32, 0x1.d18bcb33f0e47p-88}, {0x1.c3bd650fc297ep-36, 0x1.5d4fe39edad28p-90}};
constexpr double kExp21[] = {0x1.8161931681b2fp-40, 0x1.314964d58ea2ap-44, 0x1.c36e81be2a2fep-49, 0x1.38e89a2a62094p-53, 0x1.986e0c7d81c4bp-58, 0x1.f7375db4389e4p-63};
constexpr Three kExp103[] = {
  {1, 0, 0}, {0x1.26bb1bbb55516p1, -0x1.f48ad494ea3e9p-53, -0x1.9e27035699501p-107},
  {0x1.53524c73cea69p1, -0x1.e2bfab318d695p-53, 0x1.7118f7ac40b7bp-108}, {0x1.0470591de2ca4p1, 0x1.823527cec1063p-53, 0x1.6ce02d13925ebp-107}};
constexpr Two kExp102[] = {
  {0x1.2bd7609fd98c4p0, 0x1.31ea51f65ed7fp-54}, {0x1.1429ffd1d4d76p-1, 0x1.11719508c4963p-56}, {0x1.a7ed70847c8b6p-3, -0x1.4260c23207fa1p-58},
  {0x1.16e4dfc333a87p-4, -0x1.33e9f8a173359p-58}, {0x1.4116b05fdaa5dp-6, -0x1.07bbba782979cp-61}, {0x1.4897c45d93d42p-8, -0x1.ace8ecc7e101ep-65},
  {0x1.2ea52b2d182afp-10, 0x1.9e11396042871p-64}, {0x1.facfd5d909d57p-13, -0x1.809f846c8e7e8p-68}, {0x1.84fe12df80bdep-15, -0x1.af7b181cdc0d2p-69}};
constexpr double kExp101[] = {0x1.1398ad2c503fap-17, 0x1.6a9e984b92e12p-20, 0x1.bd502c81e9fd3p-23, 0x1.0057c7448249cp-25, 0x1.15e05d4eee93ep-28, 0x1.1c53df786178bp-31};
constexpr Three kExpm13[] = {
  {1, 0, 0}, {0.5, 0, 0},
  {0x1.5555555555555p-3, 0x1.5555555555555p-57, 0x1.55e851535d92fp-111}, {0x1.5555555555555p-5, 0x1.5555555555555p-59, 0x1.03af63f76a887p-113}};
constexpr Two kExpm12[] = {
  {0x1.1111111111111p-7, 0x1.1111111111113p-63}, {0x1.6c16c16c16c17p-10, -0x1.f49f49f49f04p-65}, {0x1.a01a01a01a01ap-13, 0x1.a01a019ec2052p-73},
  {0x1.a01a01a01a01ap-16, 0x1.a01a00e1b0d59p-76}, {0x1.71de3a556c734p-19, -0x1.c154f850a3db7p-73}, {0x1.27e4fb7789f5cp-22, 0x1.cbbc282e24146p-76},
  {0x1.ae64567f544e4p-26, -0x1.c0708ec9efa18p-80}, {0x1.1eed8eff8d898p-29, -0x1.2cc9016965fc2p-83}, {0x1.6124613a86d0ap-33, -0x1.4a6fe8a1468ap-87},
  {0x1.93974a8c07ca5p-37, 0x1.80931e5e8e4ddp-92}, {0x1.ae7f3e733b4c7p-41, -0x1.3b6b22d3e3ebp-96}};
constexpr double kExpm11[] = {0x1.ae7f3e7335fa3p-45, 0x1.952c770557f19p-49, 0x1.68278661177f3p-53, 0x1.2f49a4ed89866p-57, 0x1.e54198d834febp-62, 0x1.722d425597b59p-66, 0x1.0edfc450b1c4p-70};
// The square of u with n more in the exponent, and the ends of the range.
Number raised(Number x, Three u, double n, i64 end) {
  const bool large = is_infinite(x) || x.e > end;
  if (large) return number(x.t.a > 0 ? kInf : 0);
  Number r = number(square(u));
  r.e += i64(n);
  return r;
}
Number exp(Number x) {
  const Three t = plain(x);
  const double n = __builtin_rint(t.a * kPerLn2);
  return raised(x, series(half_of(less(t, n, kMinusLn2, kMinusLn2Low)), kExp3, kExp2, kExp1), n, 16397);
}
Number exp2(Number x) {
  const Three t = plain(x);
  const double n = __builtin_rint(t.a);
  return raised(x, series(half_of(add(-n, t)), kExp23, kExp22, kExp21), n, 16397);
}
Number exp10(Number x) {
  const Three t = plain(x);
  const double n = __builtin_rint(t.a * 0x1.a934f0979a371p1);
  return raised(x, series(half_of(less(t, n, {-0x1.34413509f79ffp-2, 0x1.9dc1da994fd21p-59, 0}, {-0x1.22f04d5a618a8p-114, -0x1.e8f9a4c52f379p-168, -0x1.adf318f2ca1a9p-223})), kExp103, kExp102, kExp101), n, 16395);
}
Number expm1(Number x) {
  if (x.e < 16000) return x;
  Three t = plain(x);
  if (t.a < -100) return number(-1.);
  if (is_infinite(x) || x.e > (x.t.a > 0 ? 16397 : 16389)) return number(x.t.a > 0 ? kInf : -1);
  const double n = __builtin_rint(t.a * kPerLn2);
  t = less(t, n, kMinusLn2, kMinusLn2Low);
  Number r = number(mul(t, series(t, kExpm13, kExpm12, kExpm11)));
  if (n == 0) return r;
  r = add(r, number(1.));
  r.e += i64(n);
  return sub(r, number(1.));
}

constexpr Three kLn2 = {0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56, 0x1.7b57a079a1934p-111};
// The power of two that brings x to between .75 and 1.5
i64 near_one(Number x) { return exponent(x.t.a * (1 / .75)) + x.e - 16383; }
Three ratio(Number x, i64 n) {
  const Three t = plain({x.e - n, x.t});
  return quotient(add(-1, t), add(1, t));
}
constexpr Three kLog3[] = {
  {2, 0, 0}, {0x1.5555555555555p-1, 0x1.5555555555555p-55, 0x1.5360091c1a65ap-109}};
constexpr Two kLog2[] = {
  {0.4, -0x1.999999999998cp-56}, {0x1.2492492492492p-2, 0x1.249249248e1bbp-56}, {0x1.c71c71c71c71cp-3, 0x1.c71c71dcd76f4p-57},
  {0x1.745d1745d1746p-3, -0x1.745d5b8e19bbcp-58}, {0x1.3b13b13b13b14p-3, -0x1.3af0442c40f37p-57}, {0x1.1111111111111p-3, 0x1.548e47f91fc0cp-60},
  {0x1.e1e1e1e1e1e25p-4, -0x1.d5f743a3363eep-60}, {0x1.af286bca1ac81p-4, -0x1.d839da4aca2d8p-58}, {0x1.8618618625042p-4, -0x1.5ffa8a2b1b49cp-61},
  {0x1.642c858dd2138p-4, 0x1.8289c2816111bp-58}, {0x1.47ae14fb817b6p-4, -0x1.1b9964170dc82p-59}};
constexpr double kLog1[] = {0x1.2f683aa216137p-4, 0x1.1a7d559670c73p-4, 0x1.08204857ecbcep-4, 0x1.f4256eac55337p-5, 0x1.b1e44ee89bdfep-5, 0x1.3bfdf69d93407p-4};
constexpr Three kLog23[] = {
  {0x1.71547652b82fep1, 0x1.777d0ffda0d24p-55, -0x1.60bb5156214cep-109}, {0x1.ec709dc3a03fdp-1, 0x1.d27f05548af0cp-55, -0x1.0274a243940c6p-110},
  {0x1.2776c50ef9bfep-1, 0x1.e4b29ccc535f1p-55, 0x1.1a56dc368352ap-109}};
constexpr Two kLog22[] = {
  {0x1.a61762a7aded9p-2, 0x1.fb22e490ced47p-57}, {0x1.484b13d7c02a9p-2, -0x1.e55fc4df115ddp-60}, {0x1.0c9a84994022dp-2, 0x1.42b8b4e43faf4p-57},
  {0x1.c68f568d3176p-3, 0x1.cfb32852f788fp-59}, {0x1.89f3b1694cffep-3, -0x1.9f5fb6734d8e1p-59}, {0x1.5b9ac9b743f16p-3, -0x1.acc55deb35162p-57},
  {0x1.3703c1f4d0cecp-3, -0x1.2e509ad7ac593p-60}, {0x1.1964ec6fd7176p-3, -0x1.869856d024edep-60}, {0x1.00ecd7dd8603fp-3, 0x1.476e45946196p-61},
  {0x1.d8be0915182f5p-4, -0x1.66f59a8bb128p-59}, {0x1.b5b94f82a2e27p-4, -0x1.9a58d592ac7a1p-58}};
constexpr double kLog21[] = {0x1.978c77590c0d8p-4, 0x1.7d0495feba59p-4, 0x1.6923e41b5ec5dp-4, 0x1.36c2125d7b349p-4, 0x1.ce2ff1b9c5155p-4};
constexpr Three kLog103[] = {
  {0x1.bcb7b1526e50ep-1, 0x1.95355baaafad3p-56, 0x1.ee0f31ecf5d72p-111}, {0x1.287a7636f435fp-2, -0x1.9c871838e0373p-57, 0x1.132b6d8862023p-111}};
constexpr Two kLog102[] = {
  {0x1.63c62775250d8p-3, 0x1.442aafbbbf2abp-58}, {0x1.fc3fa615105c7p-4, 0x1.550c3f46d0e37p-60}, {0x1.8b4df2f3f047ep-4, 0x1.97a5ea486a8fap-58},
  {0x1.436e526a7ec67p-4, 0x1.aaa6bbce7b04fp-58}, {0x1.11ac1e5a1c809p-4, -0x1.1432c595cd378p-58}, {0x1.da5d89f186bcdp-5, 0x1.e99b6b8560d65p-61},
  {0x1.a28ec50249a5p-5, 0x1.1d53b8efd8dddp-61}, {0x1.767fbdbeb3625p-5, -0x1.2ddfc7c3100ecp-61}, {0x1.52d51961edb7cp-5, -0x1.2310c9a50dc5dp-59},
  {0x1.355e655fd9904p-5, 0x1.37c7d2d2e02c7p-60}, {0x1.1c9e7b689927dp-5, -0x1.5a11f446be98bp-59}};
constexpr double kLog101[] = {0x1.078a7698d3339p-5, 0x1.ea889a0673defp-6, 0x1.cddeb491044d6p-6, 0x1.935a1027b881bp-6, 0x1.1ceb6d02613f1p-5};
constexpr Three kLogk3[] = {
  {2, 0, 0}, {0x1.5555555555555p-1, 0x1.5555555555555p-55, 0x1.555a2f9b0758dp-109},
  {0.4, -0x1.999999999999ap-56, 0x1.f63534f9464a3p-111}, {0x1.2492492492492p-2, 0x1.2492492492574p-56, -0x1.1394ea0801d9ap-113},
  {0x1.c71c71c71c71cp-3, 0x1.c71c71c6ca4fep-57, 0x1.a0201dc475787p-112}};
constexpr Two kLogk2[] = {
  {0x1.745d1745d1746p-3, -0x1.745d1625a99a6p-58}, {0x1.3b13b13b13b14p-3, -0x1.3b145842cb674p-57}, {0x1.1111111111111p-3, 0x1.132fc8523c65dp-59},
  {0x1.e1e1e1e1e1e1ep-4, -0x1.415dfcc387e31p-61}, {0x1.af286bca1af3ap-4, 0x1.c9aa0271bd069p-59}, {0x1.8618618618013p-4, 0x1.7eb3a2d5268e2p-58},
  {0x1.642c8590cb39cp-4, -0x1.890e784f5e7c6p-60}, {0x1.47ae1475c8808p-4, 0x1.26b15d39ba693p-58}, {0x1.2f684ca7c3652p-4, 0x1.79ead51d58f6p-61},
  {0x1.1a7b7cf9b78f1p-4, -0x1.84723bfeea5f9p-58}, {0x1.08446804c404cp-4, -0x1.082cf4e7458a8p-60}};
constexpr double kLogk1[] = {0x1.f028509ac21b9p-5, 0x1.d85869b59dd91p-5, 0x1.95c896e0fc5abp-5, 0x1.322e586335eddp-4};
template <int L, int M, int H> Number log(Number x, Three unit, const Three (&low)[L], const Two (&mid)[M], const double (&high)[H]) {
  if (x.t.a == 0) return number(-kInf);
  if (is_infinite(x)) return x;
  const i64 n = near_one(x);
  const Three r = ratio(x, n);
  return number(add(times(double(n), unit), mul(r, series(square(r), low, mid, high))));
}
Number log(Number x) { return log(x, kLn2, kLog3, kLog2, kLog1); }
Number log10(Number x) { return log(x, {0x1.34413509f79ffp-2, -0x1.9dc1da994fd21p-59, 0x1.22f04d5a618a8p-114}, kLog103, kLog102, kLog101); }
Number log2(Number x) {
  if (x.t.a == 0) return number(-kInf);
  if (is_infinite(x)) return x;
  const i64 n = near_one(x);
  const Three r = ratio(x, n);
  return number(loose(double(n), mul(r, series(square(r), kLog23, kLog22, kLog21))));
}
constexpr Three kLog1p3[] = {
  {2, 0, 0}, {0x1.5555555555555p-1, 0x1.5555555555555p-55, 0x1.5360091c1a65ap-109}};
constexpr Two kLog1p2[] = {
  {0.4, -0x1.999999999998cp-56}, {0x1.2492492492492p-2, 0x1.249249248e1bbp-56}, {0x1.c71c71c71c71cp-3, 0x1.c71c71dcd76f4p-57},
  {0x1.745d1745d1746p-3, -0x1.745d5b8e19bbcp-58}, {0x1.3b13b13b13b14p-3, -0x1.3af0442c40f37p-57}, {0x1.1111111111111p-3, 0x1.548e47f91fc0cp-60},
  {0x1.e1e1e1e1e1e25p-4, -0x1.d5f743a3363eep-60}, {0x1.af286bca1ac81p-4, -0x1.d839da4aca2d8p-58}, {0x1.8618618625042p-4, -0x1.5ffa8a2b1b49cp-61},
  {0x1.642c858dd2138p-4, 0x1.8289c2816111bp-58}, {0x1.47ae14fb817b6p-4, -0x1.1b9964170dc82p-59}};
constexpr double kLog1p1[] = {0x1.2f683aa216137p-4, 0x1.1a7d559670c73p-4, 0x1.08204857ecbcep-4, 0x1.f4256eac55337p-5, 0x1.b1e44ee89bdfep-5, 0x1.3bfdf69d93407p-4};
Number log1p(Number x) {  // of an x that is not below -1
  if (x.t.a == kInf || x.e < 16250) return x;
  if (compared(x, number(-1.)) == 0) return number(-kInf);
  const bool small = x.e < 16383 + 0x3F0;
  i64 n = exponent((small ? plain(add(x, number(1.))).a : x.t.a) * (1 / .75));
  if (!small) n += x.e - 16383;
  Three t = plain({x.e - n, x.t});
  if (small) t = add(loose(power(-n), {-1, 0, 0}), t);
  const Three r = quotient(add(small ? 0 : -1, t), add(small ? 2 : 1, t));
  return number(add(times(double(n), kLn2), mul(r, series(square(r), kLog1p3, kLog1p2, kLog1p1))));
}

bool is_whole(Number x) {
  if (x.e < 15400 && x.t.a != 0) return false;
  if (x.e > 17000) return true;
  const Three t = plain(x);
  return t.a == __builtin_trunc(t.a) && t.b == __builtin_trunc(t.b) && t.c == __builtin_trunc(t.c);
}
Number pow(Number x, Number y) {
  if (is_zero(y) || compared(x, number(1.)) == 0) return number(1.);
  const bool whole = is_whole(y), odd = whole && !is_whole({y.e - 1, y.t});
  if (is_infinite(x) || is_zero(x)) {
    const double t = minus(y.t.a) != is_zero(x) ? 0 : kInf;
    return number(odd ? flip(t, x.t.a) : t);
  }
  if (is_infinite(y)) {
    const Number d = flipped(sub(absolute(x), number(1.)), y.t.a);
    return number(d.t.a < 0 ? 0 : is_zero(d) ? 1 : kInf);
  }
  const Number d = mul(log(absolute(x), kLn2, kLogk3, kLogk2, kLogk1), y);
  Number r = exp(d);
  if ((!minus(d.t.a) && d.e > 16396) || is_nan(r)) r = number(kInf);
  if (x.t.a > 0 || (whole && !odd)) return r;
  if (!whole) return number(__builtin_nan(""));
  return {r.e, negative(r.t)};
}

constexpr Three kAsin3[] = {
  {0x1.5555555555555p-3, 0x1.5555555555555p-57, 0x1.a268e1047bb47p-112}, {0.075, 0x1.9999999999cb1p-59, 0x1.286ebfbc9c0d4p-113},
  {0x1.6db6db6db6db7p-5, -0x1.249249255b353p-60, 0x1.ccc33b9f401a4p-116}};
constexpr Two kAsin2[] = {
  {0x1.f1c71c71c71c7p-6, 0x1.c71c750d61e17p-62}, {0x1.6e8ba2e8ba2e9p-6, -0x1.174656da00f06p-60}, {0x1.1c4ec4ec4ec4fp-6, -0x1.d82b760bb22ffp-61},
  {0x1.c99999999999ap-7, -0x1.bc74cce1ed6f4p-61}, {0x1.7a8787878787ap-7, 0x1.d434e2d5e5af6p-61}, {0x1.3fde50d794305p-7, 0x1.0ea826d9c8c9fp-65},
  {0x1.12ef3cf3d002ep-7, -0x1.a9c28352daf5fp-63}, {0x1.df3bd37a433c6p-8, 0x1.7ea61b5ae3aa3p-63}, {0x1.a6863d74a41cfp-8, -0x1.9d4a2f2f0ede8p-65},
  {0x1.782dd9c63fe8ap-8, -0x1.188eb816995e3p-63}, {0x1.51ba35557a276p-8, 0x1.852910c63e4c7p-65}, {0x1.3167fbe934e2fp-8, -0x1.4f0850d545564p-66},
  {0x1.15f16ddd775aep-8, 0x1.0fcd150d091c8p-62}, {0x1.fc79f30a770cp-9, -0x1.887da261a8716p-65}, {0x1.d5830e5a4dce2p-9, 0x1.23b29e3d36b2fp-63},
  {0x1.a49c42ab6a542p-9, -0x1.fc968e81fbb11p-63}, {0x1.d38935495820bp-9, -0x1.139992c4af785p-63}, {0x1.7b77df468b8b8p-12, -0x1.40148484e0261p-66},
  {0x1.a47fbd605ad83p-7, 0x1.913ce628f5c36p-61}, {-0x1.08005888daf43p-5, 0x1.4a62fd331573bp-59}, {0x1.9955c9b654d3fp-4, -0x1.729d936bf127p-58},
  {-0x1.c33a3aa02bea2p-3, 0x1.0e854d7b6f1bfp-57}, {0x1.9df1a053109a5p-2, 0x1.25143cb7f1d03p-56}, {-0x1.1be4fd175cf64p-1, -0x1.5e49bf645314dp-55},
  {0x1.1e2c33e6e7997p-1, -0x1.f059174ab3b97p-56}, {-0x1.7235e974421abp-2, -0x1.43dc9f596e191p-56}, {0x1.ef57e84f3c52fp-4, 0x1.739d3eb927edfp-58}};
constexpr Three kAcos3[] = {
  {0x1.5555555555555p-3, 0x1.5555555555555p-57, 0x1.a268e1047bb47p-112}, {0.075, 0x1.9999999999cb1p-59, 0x1.286ebfbc9c0d4p-113},
  {0x1.6db6db6db6db7p-5, -0x1.249249255b353p-60, 0x1.ccc33b9f401a4p-116}};
constexpr Two kAcos2[] = {
  {0x1.f1c71c71c71c7p-6, 0x1.c71c750d61e17p-62}, {0x1.6e8ba2e8ba2e9p-6, -0x1.174656da00f06p-60}, {0x1.1c4ec4ec4ec4fp-6, -0x1.d82b760bb22ffp-61},
  {0x1.c99999999999ap-7, -0x1.bc74cce1ed6f4p-61}, {0x1.7a8787878787ap-7, 0x1.d434e2d5e5af6p-61}, {0x1.3fde50d794305p-7, 0x1.0ea826d9c8c9fp-65},
  {0x1.12ef3cf3d002ep-7, -0x1.a9c28352daf5fp-63}, {0x1.df3bd37a433c6p-8, 0x1.7ea61b5ae3aa3p-63}, {0x1.a6863d74a41cfp-8, -0x1.9d4a2f2f0ede8p-65},
  {0x1.782dd9c63fe8ap-8, -0x1.188eb816995e3p-63}, {0x1.51ba35557a276p-8, 0x1.852910c63e4c7p-65}, {0x1.3167fbe934e2fp-8, -0x1.4f0850d545564p-66},
  {0x1.15f16ddd775aep-8, 0x1.0fcd150d091c8p-62}, {0x1.fc79f30a770cp-9, -0x1.887da261a8716p-65}, {0x1.d5830e5a4dce2p-9, 0x1.23b29e3d36b2fp-63},
  {0x1.a49c42ab6a542p-9, -0x1.fc968e81fbb11p-63}, {0x1.d38935495820bp-9, -0x1.139992c4af785p-63}, {0x1.7b77df468b8b8p-12, -0x1.40148484e0261p-66},
  {0x1.a47fbd605ad83p-7, 0x1.913ce628f5c36p-61}, {-0x1.08005888daf43p-5, 0x1.4a62fd331573bp-59}, {0x1.9955c9b654d3fp-4, -0x1.729d936bf127p-58},
  {-0x1.c33a3aa02bea2p-3, 0x1.0e854d7b6f1bfp-57}, {0x1.9df1a053109a5p-2, 0x1.25143cb7f1d03p-56}, {-0x1.1be4fd175cf64p-1, -0x1.5e49bf645314dp-55},
  {0x1.1e2c33e6e7997p-1, -0x1.f059174ab3b97p-56}, {-0x1.7235e974421abp-2, -0x1.43dc9f596e191p-56}, {0x1.ef57e84f3c52fp-4, 0x1.739d3eb927edfp-58}};
struct Arc { bool near; Three x, square; };
Arc arc(Three d) {
  const bool near = __builtin_fabs(d.a) <= .5;
  const Three a = flipped(d, d.a), s = near ? square(d) : scaled(add(-1, a), -.5);
  return {near, near ? a : root(s), s};
}
constexpr Two kNone = {0, 0};
template <int L, int M> Three arcs(Three x, const Three (&low)[L], const Two (&mid)[M]) { return series(x, low, L, series(Two{x.a, x.b}, mid, M - 1, mid[M - 1])); }
Number asin(Number x) {
  if (x.e < kTiny) return x;
  const Three d = plain(x);
  const Arc c = arc(d);
  Three u = add(c.x, mul(arcs(c.square, kAsin3, kAsin2), mul(c.x, c.square)));
  if (!c.near) u = sub(kPi2, scaled(u, 2));
  return number(flipped(u, d.a));
}
Number acos(Number x) {
  const Three d = plain(x);
  const Arc c = arc(d);
  const Three u = add(c.x, mul(arcs(c.square, kAcos3, kAcos2), mul(c.x, c.square)));
  if (c.near) return exactly(sub(kPi2, flipped(u, d.a)));
  const Three r = scaled(u, 2);
  return exactly(minus(d.a) ? sub(kPi, r) : r);
}
constexpr Three kAtan3[] = {
  {-0x1.5555555555555p-2, -0x1.5555555555555p-56, -0x1.54bab26f1b45ep-110}, {0.2, -0x1.999999999999cp-57, 0x1.3410f5e5cb70cp-111},
  {-0x1.2492492492492p-3, -0x1.2492492491f64p-57, -0x1.894cad2e069ebp-111}};
constexpr Two kAtan2[] = {
  {0x1.c71c71c71c71cp-4, 0x1.c71c71c64a9c2p-58}, {-0x1.745d1745d1746p-4, 0x1.745d188792119p-59}, {0x1.3b13b13b13b14p-4, -0x1.3b14036af03cdp-58},
  {-0x1.1111111111111p-4, -0x1.1099f8d48b5ecp-60}, {0x1.e1e1e1e1e1e1ep-5, 0x1.a1fad789bc54ep-61}, {-0x1.af286bca1af28p-5, 0x1.9786cf8d53928p-59},
  {0x1.86186186185f7p-5, -0x1.183cb981e7492p-59}, {-0x1.642c8590b1d16p-5, -0x1.44b93be08a685p-63}, {0x1.47ae147ada28bp-5, 0x1.b094457234778p-59},
  {-0x1.2f684bd97911fp-5, 0x1.bb566bf79dcd3p-61}, {0x1.1a7b9606f6871p-5, 0x1.780911f290655p-59}, {-0x1.08420fe6c179ap-5, 0x1.0a9732bfc6aaap-63},
  {0x1.f07c10014a209p-6, -0x1.69d3c152be1a5p-62}, {-0x1.d41ca92882d58p-6, 0x1.333fbe14b6c6cp-62}, {0x1.baca884d10345p-6, 0x1.efd9b3af57182p-60},
  {-0x1.a3f707025fa7fp-6, -0x1.ca70d6ff34df2p-61}, {0x1.8ed0db45b3e53p-6, 0x1.d4961c84bb86dp-61}, {-0x1.79467a77ec85ap-6, 0x1.468b69eb62293p-61},
  {0x1.5dc3928e4804ap-6, 0x1.6cbf08d22f44p-60}};
constexpr double kAtan1[] = {-0x1.30e40ec489915p-6, 0x1.cb8cefdb21f8ep-7, -0x1.0119cb929d606p-7, 0x1.344080e799313p-9};
Number atan(Number x) {
  if (x.t.a == 0 || x.e < kTiny) return x;
  const Three s = flipped(plain(x), x.t.a);
  const bool above = s.a > 1, middle = x.e > 16380 && x.e < 16400;
  Three t = above ? kUnit : s, u = above ? s : kUnit;
  if (middle) {
    const Three r = add(above ? negative(s) : Three{-1, 0, 0}, root(add(1, square(s))));
    u = t, t = r;
  }
  const Three q = quotient(t, u), v = square(q);
  t = mul(q, add(1, mul(v, series(v, kAtan3, kAtan2, kAtan1))));
  if (x.e > 16880) t = kZero;
  if (middle) t = scaled(t, 2);
  if (is_infinite(x)) t = kZero;
  if (above || x.e > 16880) t = sub(kPi2, t);
  return number(minus(x.t.a) ? negative(t) : t);
}

Number moved(Number x, i64 n) { return {x.e + n, x.t}; }
Number sinh(Number x) {
  if (x.e < 16323) return x;
  if (is_infinite(x) || x.e > 16396) return number(flip(kInf, x.t.a));
  const Number d = expm1(moved(absolute(x), 1));
  return flipped(moved(quotient(d, root(add(number(1.), d))), -1), x.t.a);
}
Number cosh(Number x) {
  if (x.e < 16200) return number(1.);
  if (is_infinite(x) || x.e > 16396) return number(kInf);
  const Number d = exp(absolute(x));
  return moved(add(d, quotient(number(1.), d)), -1);
}
Number tanh(Number x) {
  if (x.e < 16323) return x;
  if (x.e > 16389) return number(flip(1, x.t.a));
  const Number d = expm1(moved(absolute(x), 1));
  return flipped(quotient(d, add(number(2.), d)), x.t.a);
}
Number asinh(Number x) {
  if (x.e < 16323) return x;
  if (is_infinite(x)) return x;
  const Number y = absolute(x);
  const bool large = y.e > 16382;
  Number d = large ? quotient(number(1.), y) : y;
  d = root(add(mul(d, d), number(1.)));
  if (large) d = mul(d, y);
  return flipped(log1p(add(sub(d, number(1.)), y)), x.t.a);
}
Number acosh(Number x) {
  if (is_infinite(x)) return x;
  const Number d = mul(add(x, number(1.)), add(x, number(-1.)));
  return log1p(add(root(d), sub(x, number(1.))));
}
Number atanh(Number x) {
  if (x.e < 16323) return x;
  const Number y = absolute(x);
  if (compared(y, number(1.)) == 0) return number(flip(kInf, x.t.a));
  return flipped(moved(log1p(moved(quotient(y, sub(number(1.), y)), 1)), -1), x.t.a);
}
Number hypot(Number x, Number y) { return is_infinite(x) || is_infinite(y) ? number(kInf) : root(add(mul(x, x), mul(y, y))); }

Number truncated(Number x) {
  if (x.e > 17000) return x;
  Three rest = flipped(plain(x), x.t.a), t;
  double n = __builtin_trunc(rest.a);
  t = {n, 0, 0}, rest = add(-n, rest);
  n = __builtin_trunc(rest.a), t = add(n, t), rest = add(-n, rest);
  n = __builtin_trunc(rest.a), t = add(n, t), rest = add(-n, rest);
  if (rest.a < 0) t = add(-1, t);
  return x.e < 16300 || t.a == 0 ? number(flip(0, x.t.a)) : exactly(flipped(t, x.t.a));
}
Number nearest(Number x) {
  if (x.e > 17000) return x;
  Three rest = plain(x), t;
  double n = __builtin_rint(rest.a);
  t = {n, 0, 0}, rest = add(-n, rest);
  n = __builtin_rint(rest.a), t = add(n, t), rest = add(-n, rest);
  n = __builtin_rint(rest.a), t = add(n, t);
  return x.e < 16300 || t.a == 0 ? number(flip(0, x.t.a)) : exactly(t);
}
// The quotient comes in parts of 45 bits, from a reciprocal of as many. Where the exact rest is all but y, the quotient is one too high: a GB10 then gives how far x is from that
// multiple of y, for fmod(4950, y) with y next below .125 it is 1.1e-30.
double toward_zero(double x) { return x == 0 ? 0 : real(bits(x) - 1); }
Number fmod(Number x, Number y) {
  if (is_infinite(y)) return x;
  const Number d = absolute(y);
  Number r = absolute(x), per = quotient(number(1.), d);
  per.t = {cleared(toward_zero(per.t.a), 8), 0, 0};
  for (int i = 0; i < 800; i++) {
    Number q = mul(r, per);
    q.t = {cleared(toward_zero(q.t.a), 8), 0, 0};
    q = truncated(q);
    const int c = compared(r, d);
    if (compared(mul(d, number(3.)), r) > 0 && c > 0) q = number(2.);
    if (compared(mul(d, number(2.)), r) > 0 && c > 0) q = number(1.);
    if (c == 0) q = number(1.);
    r = sub(r, mul(q, d));
    if (compared(r, d) < 0 || is_nan(r)) break;
  }
  r.t.a = __builtin_fabs(r.t.a);
  return flipped(r, x.t.a);
}
Number remainder(Number x, Number y) {
  if (is_infinite(y)) return x;
  const Number d = absolute(y);
  Number r = absolute(x), per = quotient(number(1.), d);
  per.t = {cleared(per.t.a, 8), 0, 0};
  bool odd = false;
  for (int i = 0; i < 800; i++) {
    Number q = mul(r, per);
    q.t = {cleared(q.t.a, 8), 0, 0};
    q = nearest(q);
    if (compared(absolute(r), mul(d, number(1.5))) < 0) q = number(flip(1, r.t.a));
    const int c = compared(absolute(r), mul(d, number(.5)));
    if (c < 0 || (c == 0 && !odd)) q = number(0.);
    if (is_zero(q) || is_nan(q)) break;
    odd = odd != !is_whole({q.e - 1, q.t});
    r = sub(r, mul(q, d));
  }
  if (r.t.a == 0) r.t.a = 0;
  return flipped(r, x.t.a);
}

u128 made_nan(bool minus) { return minus ? ~u128(0) : ~kSign; }  // what the functions of three doubles have for a NaN
bool below_zero(u128 x) { return x >> 127 && size(x); }
constexpr u128 kOneWord = u128(16383) << 112;
}  // namespace

#define CUDA_EMU_FP128(name, nan, minus)                    \
  Words fp128_##name(Words w) {                             \
    const u128 x = of(w);                                   \
    if (is_nan(x) || (nan)) return words(made_nan(minus));  \
    return words(rounded(name(number(x))));                 \
  }
CUDA_EMU_FP128(sin, is_infinite(x), is_infinite(x) || x >> 127)
CUDA_EMU_FP128(cos, is_infinite(x), is_infinite(x) || x >> 127)
CUDA_EMU_FP128(tan, is_infinite(x), is_infinite(x) || x >> 127)
CUDA_EMU_FP128(asin, size(x) > kOneWord, !is_nan(x) && !is_infinite(x) && !(x >> 127))
CUDA_EMU_FP128(acos, size(x) > kOneWord, !is_nan(x) || x >> 127)
CUDA_EMU_FP128(atan, false, x >> 127)
CUDA_EMU_FP128(exp, false, x >> 127)
CUDA_EMU_FP128(exp2, false, x >> 127)
CUDA_EMU_FP128(exp10, false, x >> 127)
CUDA_EMU_FP128(expm1, false, x >> 127)
CUDA_EMU_FP128(log, below_zero(x), false)
CUDA_EMU_FP128(log2, below_zero(x), false)
CUDA_EMU_FP128(log10, below_zero(x), false)
CUDA_EMU_FP128(log1p, x >> 127 && size(x) > kOneWord, false)
CUDA_EMU_FP128(sinh, false, false)
CUDA_EMU_FP128(cosh, false, false)
CUDA_EMU_FP128(tanh, false, false)
CUDA_EMU_FP128(asinh, false, x >> 127)
CUDA_EMU_FP128(acosh, x >> 127 || x < kOneWord, false)
CUDA_EMU_FP128(atanh, size(x) > kOneWord, x >> 127)
#undef CUDA_EMU_FP128
Words fp128_pow(Words v, Words w) {
  const u128 x = of(v), y = of(w);
  if (!size(y) || x == kOneWord) return words(kOneWord);
  if (is_nan(x) || is_nan(y)) return words(made_nan(false));
  const Number r = pow(number(x), number(y));
  return words(is_nan(r) ? made_nan(false) : rounded(r));
}
Words fp128_hypot(Words v, Words w) {
  const u128 x = of(v), y = of(w);
  if (is_infinite(x) || is_infinite(y)) return words(kInfinity);
  if (is_nan(x) || is_nan(y)) return words(made_nan((is_nan(x) ? x : y) >> 127));
  return words(rounded(hypot(number(x), number(y))));
}
Words fp128_fmod(Words v, Words w) {
  const u128 x = of(v), y = of(w);
  if (is_nan(x) || is_nan(y) || is_infinite(x) || !size(y)) return words(made_nan(is_nan(x) && x >> 127 && !is_nan(y) && size(y)));
  return words(rounded(fmod(number(x), number(y))));
}
Words fp128_remainder(Words v, Words w) {
  const u128 x = of(v), y = of(w);
  if (is_nan(x) || is_nan(y) || is_infinite(x) || !size(y)) return words(made_nan(is_nan(x) && x >> 127 && is_infinite(y)));
  return words(rounded(remainder(number(x), number(y))));
}
Words fp128_ldexp(Words w, int n) {
  const u128 x = of(w);
  if (is_nan(x)) return words(made_nan(x >> 127));
  Number r = number(x);
  if (r.t.a != 0) r.e += n;
  return words(rounded(r));
}
Words fp128_sqrt(Words x) { return words(root(of(x))); }
Words fp128_add(Words x, Words y) { return words(add(of(x), of(y))); }
Words fp128_sub(Words x, Words y) { return words(is_nan(of(y)) ? add(of(x), of(y)) : add(of(x), of(y) ^ kSign)); }
Words fp128_mul(Words x, Words y) { return words(mul(of(x), of(y))); }
Words fp128_div(Words x, Words y) { return words(divided(of(x), of(y))); }
Words fp128_fma(Words x, Words y, Words z) { return words(fused(of(x), of(y), of(z))); }
Words fp128_trunc(Words x) { return words(whole(of(x), Way::kZero)); }
Words fp128_floor(Words x) { return words(whole(of(x), Way::kDown)); }
Words fp128_ceil(Words x) { return words(whole(of(x), Way::kUp)); }
Words fp128_round(Words x) { return words(whole(of(x), Way::kAway)); }
Words fp128_rint(Words x) { return words(whole(of(x), Way::kEven)); }
Words fp128_fabs(Words x) { return words(size(of(x))); }
Words fp128_copysign(Words x, Words y) { return words(size(of(x)) | (of(y) & kSign)); }
namespace {
u128 order(u128 x) { return x >> 127 ? ~x : x | kSign; }  // unsigned, and -0 is below 0
u128 one_of(u128 x, u128 y, bool largest) {
  if (is_nan(x)) return is_nan(y) ? kInfinity | kQuiet : y;
  if (is_nan(y)) return x;
  return (order(x) > order(y)) == largest ? x : y;
}
}  // namespace
Words fp128_fmax(Words x, Words y) { return words(one_of(of(x), of(y), true)); }
Words fp128_fmin(Words x, Words y) { return words(one_of(of(x), of(y), false)); }
Words fp128_fdim(Words v, Words w) {
  const u128 x = of(v), y = of(w);
  if (is_nan(x) || is_nan(y)) return words(kInfinity | kQuiet);
  if (order(x) <= order(y) || !(size(x) | size(y))) return words(0);
  return words(add(x, y ^ kSign));
}
Words fp128_frexp(Words w, int* e) {
  const u128 x = of(w);
  *e = 0;
  if (is_nan(x)) return words((x & kSign) | kInfinity | kQuiet);
  if (is_infinite(x) || !size(x)) return w;
  const Finite f = finite(x);
  *e = f.power + 113;
  return words((x & kSign) | u128(16382) << 112 | (f.fraction & (kOne - 1)));
}
Words fp128_modf(Words w, Words* whole_part) {
  const u128 x = of(w);
  if (is_nan(x)) return *whole_part = words(kInfinity | kQuiet);
  const u128 n = whole(x, Way::kZero);
  *whole_part = words(n);
  return words(is_infinite(x) || n == x ? x & kSign : (x & kSign) | size(add(x, n ^ kSign)));
}
int fp128_ilogb(Words w) {
  const u128 x = of(w);
  if (is_nan(x) || !size(x)) return -2147483647 - 1;
  return is_infinite(x) ? 2147483647 : finite(x).power + 112;
}
int fp128_isnan(Words x) { return is_nan(of(x)); }
int fp128_isunordered(Words x, Words y) { return is_nan(of(x)) || is_nan(of(y)); }
}  // namespace fp128
}  // namespace emu
