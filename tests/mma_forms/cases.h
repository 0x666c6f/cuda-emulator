// SPDX-License-Identifier: Apache-2.0
// The operands of the matrix products: for a form and a number of a case, the registers of the 32 lanes. Whole numbers only, so a GB10's host and a CPU
// have the same ones. capture.cu runs them on a GB10 and check.cpp on the emulator.
//   0 and up           sixteen kinds in turn
//   kPairs and up      512 cases with every pair of elements of 8 bits, one product at a time
//   kScalePairs and up 512 cases with every pair of scales, one product at a time
#ifndef MMA_FORMS_CASES_H
#define MMA_FORMS_CASES_H

#include <stdint.h>
#include <string.h>

#include "mma_forms.h"

namespace cases {

using emu::mma::Form;
using emu::mma::Type;

constexpr uint32_t kPairs = 1u << 20, kScalePairs = 2u << 20;

struct alignas(16) Lane {
  uint32_t a[16], b[8], c[8], metadata, scale_a, scale_b;
  uint8_t pick[4];  // {byte, thread} of scale_a and of scale_b
};
static_assert(sizeof(Lane) == 144);

struct Random {
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15u);
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9u;
    z = (z ^ z >> 27) * 0x94D049BB133111EBu;
    return z ^ z >> 31;
  }
  int below(int n) { return int((next() >> 32) * uint64_t(n) >> 32); }
  bool one_in(int n) { return below(n) == 0; }
  int between(int low, int high) { return low + below(high - low + 1); }
};

struct Format {
  int e, m, offset;
};
inline Format format(const Form& f, Type t) {
  switch (t) {
    case Type::f64: return {11, 52, 0};
    case Type::f32: return {8, 23, 0};
    case Type::f16: return {5, 10, 0};
    case Type::bf16: return {8, 7, 0};
    case Type::tf32: return {8, 10, 13};
    case Type::e4m3: case Type::ue4m3: return {4, 3, 0};
    case Type::e5m2: return {5, 2, 0};
    case Type::e3m2: return {3, 2, 0};
    case Type::e2m3: return {2, 3, 0};
    default: return {2, 1, f.nibbles ? 0 : 2};
  }
}

typedef __int128 Long;
struct Number {
  Long m;
  int q;  // m * 2^q
  int length() const {  // of m, in bits
    const unsigned __int128 v = m < 0 ? -m : m;
    const uint64_t high = uint64_t(v >> 64), low = uint64_t(v);
    return high ? 128 - __builtin_clzll(high) : low ? 64 - __builtin_clzll(low) : 0;
  }
};

class Maker {
  const Form& f;
  Random& r;
  const int style;
  const bool sparse, wide;
  const int ka, cut;  // columns of A as stored, and how far below the largest addend a GB10 cuts
  // A packed column of a sparse A stands for one of `rows` columns, and `per` packed ones share them.
  const int per, rows;

 public:
  static constexpr int kStyles = 16;
  uint64_t a[16][256] = {}, b[256][8] = {}, c[16][8] = {};
  uint32_t scale_a[32] = {}, scale_b[32] = {};
  uint8_t pick[4] = {};
  Maker(const Form& form, Random& random, uint32_t number)
      : f(form), r(random), style(number < kPairs ? int(number % kStyles) : 15), sparse(f.sparse != Form::dense), wide(format(f, f.a).e >= 8), ka(sparse ? f.k / 2 : f.k),
        cut(f.nibbles ? 35 : f.a == Type::f64 ? 53 : 25), per(!sparse || f.a == Type::tf32 ? 1 : f.nibbles ? 4 : 2), rows(sparse ? 2 * per : 1) {
    if (f.scales) scales(number);
    if (number >= kPairs) pairs(number % kPairs, number >= kScalePairs);
    else if (f.d == Type::s32) whole();
    else if (!f.four()) style < 12 ? floating() : aimed();
  }

  int top(Type t) const { return (1 << format(f, t).e) - (t >= Type::e3m2 && t <= Type::e2m1 ? 1 : 2) - bias(t); }  // the largest exponent
  int bias(Type t) const { return (1 << (format(f, t).e - 1)) - 1; }
  int exponent(Type t, int e) const { return e < 1 - bias(t) ? 1 - bias(t) : e > top(t) ? top(t) : e; }  // the one that number() gives

  // The number with this exponent, without its bias; past the ends of the type, its largest and smallest ones.
  uint64_t number(Type t, int e, bool power = false) {
    const Format x = format(f, t);
    const uint64_t field = uint64_t(e < 1 - bias(t) ? 0 : exponent(t, e) + bias(t)), ones = (uint64_t(1) << x.m) - 1;
    const uint64_t low = power ? 0 : r.one_in(4) ? ones : r.next() & ones;
    return ((r.next() & 1) << (x.e + x.m) | field << x.m | low) << x.offset;
  }
  uint64_t sign(Type t) const { return uint64_t(1) << (format(f, t).e + format(f, t).m + format(f, t).offset); }
  uint64_t zero(Type t) { return r.one_in(2) ? sign(t) : 0; }
  uint64_t any(Type t) { return r.next() & (f.bits(t) == 64 ? ~uint64_t(0) : (uint64_t(1) << f.bits(t)) - 1); }
  // Zeros, the ends of the subnormal and of the normal numbers, 1 and its neighbours, infinity and NaNs with several mantissas, both signs.
  uint64_t special(Type t) {
    const Format x = format(f, t);
    const uint64_t one = uint64_t(1) << x.m, unity = uint64_t(bias(t)) << x.m, last = uint64_t((1 << x.e) - 1) << x.m, half = one >> 1;
    const uint64_t list[] = {0, 1, one - 1, one, one + 1, 2 * one - 1, unity, unity + 1, unity - 1, last - one, last - 1, last, last + 1, last + half, last | half | 1, last + one - 1};
    const uint64_t code = list[r.below(r.one_in(3) ? 16 : 11)];
    return ((r.next() & 1) << (x.e + x.m) | code) << x.offset;
  }

 private:
  template <class A, class B, class C>
  void each(A&& of_a, B&& of_b, C&& of_c) {
    for (int m = 0; m < f.m; m++) for (int k = 0; k < ka; k++) a[m][k] = of_a(m, k);
    for (int k = 0; k < f.k; k++) for (int n = 0; n < f.n; n++) b[k][n] = of_b(k, n);
    for (int m = 0; m < f.m; m++) for (int n = 0; n < f.n; n++) c[m][n] = of_c(m, n);
  }

  void floating() {
    const int fill = 1 << r.below(6);
    if (style < 3) {  // special values, in few places or in all
      each([&](int, int) { return r.below(fill) ? zero(f.a) : special(f.a); }, [&](int, int) { return special(f.b); }, [&](int, int) { return special(f.c); });
    } else if (style == 3) {  // one product a row, with every kind of C
      const int at = r.below(ka);
      each([&](int, int k) { return k == at ? special(f.a) : zero(f.a); }, [&](int, int) { return r.one_in(8) ? special(f.b) : number(f.b, 0); }, [&](int, int) { return special(f.c); });
    } else if (style == 4) {  // any bits, also those that an element does not use
      each([&](int, int) { return r.below(fill) ? 0 : any(f.a); }, [&](int, int) { return any(f.b); }, [&](int, int) { return r.one_in(2) ? any(f.c) : 0; });
    } else {
      // Products with chosen exponents: p for column k, which A and B share between them. `middle` moves all of them.
      int middle = 0, p[256];
      const int spread = 1 + r.below(14), kind = style - 5;
      if (wide) middle = kind == 3 ? r.between(-170, -120) : kind == 4 ? r.between(118, 250) : 0;
      if (f.a == Type::f64) middle = kind == 3 ? r.between(-1090, -1010) : kind == 4 ? r.between(1000, 1100) : 0;
      const int leader = r.below(f.k);
      for (int k = 0; k < f.k; k++) {
        const bool first = sparse ? k / 4 == leader / 4 : k == leader;
        p[k] = kind == 1 ? (first ? 0 : -r.between(cut - 4, cut + 2)) : r.between(-spread, spread);  // around the cut under one large product
        if (kind == 2) p[k] = first ? 100 : -100;  // a zero with the largest number, over small products
        p[k] += middle;
      }
      const auto of_a = [&](int, int k) -> uint64_t {
        if (kind == 2) return k == leader % ka ? zero(f.a) : number(f.a, p[(k + 4) % f.k] / 2);
        return kind != 1 && r.one_in(8) ? zero(f.a) : number(f.a, p[k % f.k] / 2);
      };
      each(of_a, [&](int k, int) { return number(f.b, p[k] - p[k] / 2); },
           [&](int, int) {
             const int e = middle + (kind == 1 ? (r.one_in(2) ? -r.between(cut - 4, cut + 2) : 0) : kind == 2 ? -100 : r.between(-2 * spread - 8, 2 * spread + 8));
             return r.one_in(3) ? zero(f.c) : number(f.c, e);
           });
      if (kind == 5) {  // what cancels: twins in B, and in A numbers with both signs
        for (int k = 0; k + 1 < f.k; k += 2) for (int n = 0; n < f.n; n++) b[k + 1][n] = b[k][n];
        for (int m = 0; m < f.m; m++) for (int k = 0; k + 1 < ka; k += 2) if (!r.one_in(8)) a[m][k + 1] = a[m][k] ^ sign(f.a);
      }
      if (kind == 6) {  // C with one product at half of its last place, and one far below: the ties of an FP16 D, and the last bits that an FP32 D loses
        const int at = r.below(ka / 2) * 2, x = r.between(-4, 4), y = r.between(-4, 4), places = f.d == Type::f16 ? 11 : r.between(cut - 3, cut + 1);
        for (int m = 0; m < f.m; m++) for (int k = 0; k < ka; k++) a[m][k] = k == at ? number(f.a, x, true) : k == at + 1 && !r.one_in(3) ? number(f.a, -100) : zero(f.a);
        for (int k = 0; k < f.k; k++) for (int n = 0; n < f.n; n++) b[k][n] = sparse || k == at ? number(f.b, y, true) : number(f.b, -100);
        for (int m = 0; m < f.m; m++) for (int n = 0; n < f.n; n++) c[m][n] = number(f.c, exponent(f.a, x) + exponent(f.b, y) + places + (r.one_in(2) ? r.between(-1, 1) : 0));
      }
    }
  }

  // 16 elements of A and 8 of B, or as many scales, with each other. Of a sparse A the rows of B that one could meet are the same.
  void pairs(uint32_t number, bool scaled) {
    const uint32_t first_a = 16 * (number % 16), first_b = 8 * (number / 16);
    const int at = r.below(ka);
    const uint64_t x = scaled ? number_of_two(f.a) : 0, y = scaled ? number_of_two(f.b) : 0;
    each([&](int m, int k) { return k != at ? 0 : scaled ? x : uint64_t(first_a + uint32_t(m)); },
         [&](int k, int n) { return k / rows != at / per ? 0 : scaled ? y : uint64_t(first_b + uint32_t(n)); }, [&](int, int) { return 0; });
    if (!scaled) return;
    const int part = at * f.scales / ka;
    const auto put_scale = [&](uint32_t& w, int byte, uint32_t v) { w = (w & ~(255u << (8 * byte))) | v << (8 * byte); };
    for (int m = 0; m < 16; m++) put_scale(scale_a[4 * (m % 8) + 2 * pick[1] + m / 8], pick[0] + part, first_a + uint32_t(m));
    for (int n = 0; n < 8; n++) put_scale(scale_b[4 * n + pick[3]], pick[2] + part, first_b + uint32_t(n));
  }
  uint64_t number_of_two(Type t) { return number(t, 1) & ~sign(t); }

  /* ---- cases that show the grid on which a GB10 adds ---- */

  Number value(Type t, uint64_t element) const {
    const Format x = format(f, t);
    const uint64_t code = element >> x.offset, low = code & ((uint64_t(1) << x.m) - 1);
    const int field = int(code >> x.m & ((1u << x.e) - 1u));
    const Long m = Long(low | uint64_t(field != 0) << x.m);
    return {code >> (x.e + x.m) & 1 ? -m : m, (field ? field : 1) - bias(t) - x.m};
  }
  Number scale(uint32_t word, int byte) const {
    const uint32_t code = word >> (8 * byte) & 255u;
    return f.scale == Type::ue8m0 ? Number{1, int(code) - 127} : value(Type::ue4m3, code & 127u);
  }
  // The product of packed column j of A. The rows of B that it could meet are the same in these cases, so the metadata does not matter.
  Number product(int m, int n, int j) const {
    const Number x = value(f.a, a[m][j]), y = value(f.b, b[j / per * rows][n]);
    if (!f.scales) return {x.m * y.m, x.q + y.q};
    const int part = j * f.scales / ka;
    const Number s = scale(scale_a[4 * (m % 8) + 2 * pick[1] + m / 8], pick[0] + part), t = scale(scale_b[4 * n + pick[3]], pick[2] + part);
    return {x.m * y.m * s.m * t.m, x.q + y.q + s.q + t.q};
  }
  // Their sum, and where its largest one ends. What is far below that goes.
  Number total(int m, int n, int& end) const {
    end = -100000;
    for (int j = 0; j < ka; j++) {
      const Number p = product(m, n, j);
      if (p.m && p.q + p.length() > end) end = p.q + p.length();
    }
    Number sum = {0, end - 118};
    for (int j = 0; j < ka; j++) {
      const Number p = product(m, n, j);
      const int by = sum.q - p.q;
      if (p.m && by < 120) sum.m += by > 0 ? p.m / (Long(1) << by) : p.m * (Long(1) << -by);
    }
    return sum;
  }
  // As a number of type t with the other sign, cut off.
  uint64_t against(Type t, const Number& s) const {
    const Format x = format(f, t);
    if (!s.m) return 0;
    const int least = 1 - bias(t) - x.m, natural = s.q + s.length() - 1 - x.m, last = natural < least ? least : natural, by = last - s.q;
    const unsigned __int128 v = s.m < 0 ? -s.m : s.m;
    const uint64_t kept = by >= 128 ? 0 : by >= 0 ? uint64_t(v >> by) : uint64_t(v << -by), most = (uint64_t((1u << x.e) - 1u) << x.m) - 1;
    const uint64_t code = last - least >= (1 << x.e) ? most : kept + (uint64_t(last - least) << x.m);
    return ((s.m > 0 ? uint64_t(1) << (x.e + x.m) : 0) | (code < most ? code : most)) << x.offset;
  }
  // A and B with a product of exponent p[j] for packed column j, or 0 where that is kNone. The numbers are powers of two where `power` says so.
  static constexpr int kNone = 1 << 20;
  void lay(const int* p, const bool* power) {
    int y[256];
    for (int j = 0; j < ka; j++) {
      const int first = j / per * per;
      int of = kNone;
      bool powers = false;
      for (int i = first; i < first + per; i++) if (p[i] != kNone) of = p[i], powers |= power[i];
      y[j] = of == kNone ? 0 : of / 2;
      y[j] = exponent(f.b, y[j]);
      for (int n = 0; n < f.n; n++) {
        if (j != first) continue;
        const uint64_t v = number(f.b, y[j], powers);
        for (int k = 0; k < rows; k++) b[first / per * rows + k][n] = v;
      }
      for (int m = 0; m < f.m; m++) a[m][j] = p[j] == kNone ? zero(f.a) : number(f.a, p[j] - y[j], power[j]);
    }
  }
  int parts[4] = {};  // of the scales: the exponent that both have together, by part. Set for the cases below
  int one = 0;        // the packed column that leads
  bool floored() const { return style == 14 && (f.a == Type::bf16 || f.a == Type::tf32 || f.scale == Type::ue8m0); }

  void aimed() {
    int p[256], end;
    bool power[256] = {};
    const int high = wide ? r.between(-20, 20) : top(f.a) + top(f.b), kind = floored() ? 14 : style == 14 ? 15 : style;
    if (!f.scales) one = r.below(ka);
    for (int j = 0; j < ka; j++) p[j] = kNone;
    if (kind == 12) {  // a few products around the cut under C. For an FP16 D another one is half of its last place
      const bool half = f.d == Type::f16;
      const int first = half ? 4 - r.below(4) : f.nibbles ? 0 : r.between(-6, 6), count = 1 + r.below(3);
      for (int i = 0; i < count; i++) {
        const int at = r.below(ka);
        p[at] = half ? first - r.between(11, 17) : first + r.below(3);
      }
      if (half) p[one] = first, power[one] = true;
      lay(p, power);
      for (int m = 0; m < f.m; m++)
        for (int n = 0; n < f.n; n++) {
          const Number s = total(m, n, end);
          const int e = half ? first + 11 : end - 1 + r.between(cut - 3, cut + 2);
          const uint64_t v = number(f.c, e, r.one_in(2)) & ~sign(f.c);
          c[m][n] = v | ((s.m > 0) != r.one_in(4) ? sign(f.c) : 0);
        }
      return;
    }
    if (kind == 13) {  // the rest around the cut under a product that is taken away again: by its twin, or by C
      const bool twin = r.one_in(2);
      for (int j = 0; j < ka; j++) p[j] = f.nibbles ? r.below(3) : r.one_in(4) ? kNone : high - r.between(cut - 6, cut + 2);
      p[one] = p[one ^ 1] = high;
      for (int j = one / per * per; j < one / per * per + per; j++) if (j != one && j != (one ^ 1)) p[j] = kNone;
      lay(p, power);
      for (int k = 0; k < rows; k++) for (int n = 0; n < f.n; n++) b[(one ^ 1) / per * rows + k][n] = b[one / per * rows + k][n];
      for (int m = 0; m < f.m; m++) a[m][one ^ 1] = twin ? a[m][one] ^ sign(f.a) : zero(f.a);
      for (int m = 0; m < f.m; m++) for (int n = 0; n < f.n; n++) c[m][n] = twin && r.one_in(2) ? zero(f.c) : against(f.c, total(m, n, end));
      return;
    }
    if (kind == 14) {  // the smallest numbers of FP32 less a product around the lowest cut, which is 2^-158, or 2^-174 for types of 4 bits
      if (f.scales && !f.nibbles) {
        for (int j = 0; j < ka; j++) if (r.one_in(8)) p[j] = high - r.between(4, 14);
        p[one] = high;
      } else if (f.nibbles) {
        for (int j = 0; j < ka; j++) if (r.one_in(8) && j * f.scales / ka != one * f.scales / ka) p[j] = 0;
        p[one] = 0;
      } else {
        for (int j = 0; j < ka; j++) if (r.one_in(4)) p[j] = -r.between(154, 162);
        p[one] = -149;
      }
      power[one] = true;
      for (int j = one / per * per; j < one / per * per + per; j++) if (j != one) p[j] = kNone;
      lay(p, power);
      for (int m = 0; m < f.m; m++) for (int j = 0; j < ka; j++) a[m][j] = (a[m][j] & ~sign(f.a)) | (j == one ? 0 : sign(f.a));
      for (int k = 0; k < f.k; k++) for (int n = 0; n < f.n; n++) b[k][n] = (b[k][n] & ~sign(f.b)) | (n % 2 ? sign(f.b) : 0);
      for (int m = 0; m < f.m; m++) for (int n = 0; n < f.n; n++) c[m][n] = zero(f.c);
      return;
    }
    // Any products, and C takes their sum away but for what it cannot hold, or its last place.
    const int spread = 1 + r.below(wide ? cut : 14);
    for (int j = 0; j < ka; j++) p[j] = r.one_in(8) ? kNone : (wide || f.scales ? 0 : high / 2) + r.between(-spread, spread);
    lay(p, power);
    for (int m = 0; m < f.m; m++)
      for (int n = 0; n < f.n; n++) {
        const uint64_t v = against(f.c, total(m, n, end));
        c[m][n] = v && r.one_in(4) ? v - 1 : v;
      }
  }

  // Scales near 1, any, or such that products are tiny or huge. In one round of three some are the ends, and a NaN is among them.
  void scales(uint32_t number) {
    const uint32_t step = f.scales, places = 4 / step, turn = number + (number >> 7);
    pick[0] = uint8_t(step * (turn % places)), pick[1] = uint8_t(turn / places % 2), pick[2] = uint8_t(step * (turn / places / 2 % places)), pick[3] = uint8_t(turn / places / 2 / places % 4);
    const int kind = int(number / kStyles % 3), middle = style == 8 ? r.between(-165, -120) : style == 9 ? r.between(110, 240) : 0;
    one = r.below(ka);
    const int lead = one * f.scales / ka;
    for (int i = 0; i < 4; i++) {
      const bool first = i % f.scales == lead;
      if (floored()) parts[i] = f.nibbles ? (first ? -149 : -174 + r.between(-4, 4)) : -149 - top(f.a) - top(f.b);
      else if (f.nibbles && style == 13) parts[i] = first ? 0 : -r.between(cut - 4, cut + 3);
      else if (f.nibbles && style > 13) parts[i] = r.between(-20, 20);
    }
    for (int l = 0; l < 32; l++)
      for (uint32_t* w : {&scale_a[l], &scale_b[l]})
        for (int i = 0; i < 4; i++) {
          int s;
          if (f.scale == Type::ue8m0) {
            const int ends[] = {0, 1, 253, 254, 255}, both = parts[i % f.scales];
            if (style >= 12) s = 127 + (w == &scale_a[l] ? both / 2 : both - both / 2) + (floored() ? 0 : r.below(2));
            else s = 127 + (middle / 2) + r.between(-6, 6);
            if (kind == 2 && style >= 5 && style < 12 && r.one_in(4)) s = r.below(256);
            if (kind == 2 && style < 5 && r.one_in(24)) s = ends[r.below(5)];
            s = s < 0 ? 0 : s > 255 ? 255 : s;
          } else {
            s = style < 12 && r.one_in(kind == 0 ? 1000 : 40) ? 127 : r.below(127);
            s |= r.below(2) << 7;
          }
          *w |= uint32_t(s) << (8 * i);
        }
  }

  void whole() {
    const uint64_t mask_a = (uint64_t(1) << f.bits(f.a)) - 1, mask_b = (uint64_t(1) << f.bits(f.b)) - 1;
    const auto one_of = [&](uint64_t mask) -> uint64_t {
      const uint64_t half = mask >> 1, list[] = {0, 1, half, half + 1, mask, mask - 1};
      return style % 4 == 0 ? r.next() & mask : style % 4 == 1 ? (r.one_in(2) ? half : half + 1) : style % 4 == 2 ? list[r.below(6)] : r.one_in(8) ? 0 : mask;
    };
    each([&](int, int) { return one_of(mask_a); }, [&](int, int) { return one_of(mask_b); },
         [&](int, int) -> uint32_t {
           const int by = r.between(8, 31);
           const uint32_t near = uint32_t(r.next() >> 32) >> by;
           return r.one_in(3) ? uint32_t(r.next()) : r.one_in(2) ? 0x7FFFFFFFu - near : 0x80000000u + near;
         });
  }
};

inline void put(uint32_t* words, int i, int bits, uint64_t v) {
  if (bits == 64) memcpy(words + 2 * i, &v, 8);
  else words[i * bits / 32] |= uint32_t(v) << (i * bits % 32);
}

// Case `number` of a form. `name` sets the numbers apart that forms with the same types would share.
inline void make(const char* name, const Form& f, uint32_t selector, uint32_t number, uint64_t seed, Lane lanes[32]) {
  uint64_t start = 0xCBF29CE484222325u ^ seed;
  for (const char* p = name; *p; p++) start = (start ^ uint8_t(*p)) * 0x100000001B3u;
  Random r = {start + 0x9E3779B97F4A7C15u * (uint64_t(number) * 4 + selector)};
  memset(lanes, 0, 32 * sizeof(Lane));
  Maker t(f, r, number);

  if (f.four()) {  // four small products: every lane by itself
    const int style = int(number % Maker::kStyles), spread = 2 * (style - 4);
    for (int l = 0; l < 32; l++) {
      const auto value = [&](Type x) {
        if (style == 3) return r.one_in(8) ? t.special(x) : t.zero(x);
        return style < 3 ? (r.one_in(4) ? t.special(x) : t.number(x, r.between(-6, 6))) : style == 4 ? t.any(x) : t.number(x, r.between(-spread, spread));
      };
      for (int i = 0; i < 4; i++) put(lanes[l].a, i, 16, value(f.a)), put(lanes[l].b, i, 16, value(f.b));
      for (int i = 0; i < 8; i++) put(lanes[l].c, i, f.bits(f.c), value(f.c));
    }
    return;
  }
  const int wa = f.bits(f.a), wb = f.bits(f.b), wc = f.bits(f.c), unit = wa == 64 ? 64 : 32, ea = unit / wa, eb = unit / wb, rows = f.m / 8;
  for (int l = 0; l < 32; l++) {
    const int g = l / 4, q = l % 4;
    for (int x = 0; x < f.a_words() * 32 / unit; x++) for (int i = 0; i < ea; i++) put(lanes[l].a, x * ea + i, wa, t.a[g + 8 * (x % rows)][ea * (4 * (x / rows) + q) + i]);
    for (int x = 0; x < f.b_words() * 32 / unit; x++) for (int i = 0; i < eb; i++) put(lanes[l].b, x * eb + i, wb, t.b[eb * (4 * x + q) + i][g]);
    for (int i = 0; i < f.m / 4; i++) put(lanes[l].c, i, wc, t.c[g + 8 * (i / 2)][2 * q + i % 2]);
    lanes[l].scale_a = t.scale_a[l], lanes[l].scale_b = t.scale_b[l];
    memcpy(lanes[l].pick, t.pick, 4);
    for (int i = 0; i < 8 && f.sparse != Form::dense; i++) {
      uint32_t x = uint32_t(r.below(4)), y = (x + 1 + uint32_t(r.below(3))) % 4;  // two different ones, in order where that is asked
      if (f.sparse == Form::ordered && x > y) x ^= y, y ^= x, x ^= y;
      lanes[l].metadata |= (f.a == Type::tf32 ? (r.one_in(2) ? 4u : 14u) : x | y << 2) << (4 * i);
    }
  }
}

}  // namespace cases
#endif
