// SPDX-License-Identifier: Apache-2.0
// Integer reference for relaxed updates, independent from the emulator.
#include "words.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
U128 mask(U width) {
  return width == 16 ? ~U128(0) : (U128(1) << (width * 8)) - 1;
}

// Exact significands align in 128 bits. If the exponent gap exceeds
// fraction bits + 2, the smaller operand cannot even reach half a step on
// the dense side of a power of two. Reverse signs may leave a subnormal.
template <U M, U E>
L sum(L a, L b, bool shared) {
  constexpr L sign = L(1) << (M + E), top = (L(1) << E) - 1;
  constexpr L frac = (L(1) << M) - 1, inf = top << M;
  constexpr L invalid = M == 23 ? 0x7fffffffull : 0xfff8000000000000ull;
  const auto flush = [=](L v) { return !shared && M == 23 && !(v & inf) ? v & sign : v; };
  a = flush(a);
  b = flush(b);
  L x = a & (sign - 1), y = b & (sign - 1);
  if (x > inf || y > inf) {
    if (M == 23) return invalid;
    if (shared) return (x > inf ? a : b) | (L(1) << 51);
    return y > inf ? b : a;
  }
  if (x == inf && y == inf && a != b) return invalid;
  if (y > x) {
    L v = a; a = b; b = v;
    v = x; x = y; y = v;
  }
  if (!y) return x ? a : a & b;
  if (x == inf) return a;
  const bool opposite = (a ^ b) & sign;
  if (x == y && opposite) return 0;
  L ex = x >> M, ey = y >> M;
  U128 hi = (x & frac) + (ex ? frac + 1 : 0);
  U128 lo = (y & frac) + (ey ? frac + 1 : 0);
  ex += !ex;
  ey += !ey;
  if (ex - ey > M + 2) return a;
  U128 v = (hi << (ex - ey)) + (opposite ? U128(0) - lo : lo);
  L exponent = ey;
  unsigned drop = 0;
  while ((v >> drop) >= (U128(2) << M)) ++drop;
  if (drop) {
    U128 retained = v >> drop;
    U128 lost = v - (retained << drop), half = U128(1) << (drop - 1);
    v = retained + (lost > half || (lost == half && (retained & 1)));
    exponent += drop;
    if (v == (U128(2) << M)) {
      v >>= 1;
      ++exponent;
    }
  } else {
    while (v <= frac && exponent > 1) {
      --exponent;
      v <<= 1;
    }
  }
  L result = exponent >= top ? inf : ((exponent - 1) << M) + L(v);
  return flush((a & sign) | result);
}

U128 selected(const char* opcode, U bytes, const Example& e, bool shared, bool wrong_sign = false) {
  const U128 keep = mask(bytes), a = e.before & keep, b = e.operand & keep;
  const char* field = std::strrchr(opcode, '.') + 1;
  if (!std::strncmp(opcode, "st.", 3) || std::strstr(opcode, ".exch.")) return b;
  if (std::strstr(opcode, ".cas.")) return a == (e.compare & keep) ? b : a;
  if (std::strstr(opcode, ".and.")) return a & b;
  if (std::strstr(opcode, ".or.")) return a | b;
  if (std::strstr(opcode, ".xor.")) return a ^ b;
  const bool sign = (*field == 's') != wrong_sign;
  const U128 bias = sign ? U128(1) << (bytes * 8 - 1) : 0;
  if (std::strstr(opcode, ".max.")) return (a ^ bias) > (b ^ bias) ? a : b;
  if (std::strstr(opcode, ".min.")) return (a ^ bias) < (b ^ bias) ? a : b;
  if (!std::strstr(opcode, ".add.")) std::exit(5);
  if (!std::strcmp(field, "f32")) return sum<23, 8>(L(a), L(b), shared);
  if (!std::strcmp(field, "f64")) return sum<52, 11>(L(a), L(b), shared);
  return (a + b) & keep;
}

struct Column { U number; char name[80]; U offset, width; };

U128 get(const unsigned char* p, U bytes) {
  U128 result = 0;
  std::memcpy(&result, p, bytes);
  return result;
}
}  // namespace

int main() {
  FILE *in = std::fopen("relaxed.in", "rb"), *out = std::fopen("relaxed.out", "rb");
  FILE *layout = std::fopen("columns.txt", "r"), *guards = std::fopen("guards.out", "rb");
  if (!(in && out && layout && guards)) return 2;
  Column cols[operations];
  U offset = 0, number = 0;
  for (auto& f : cols) {
    if (std::fscanf(layout, "%u %79s %u %u", &f.number, f.name, &f.offset, &f.width) != 4 ||
        f.number != number++ || f.offset != offset ||
        !(f.width == 2 || f.width == 4 || f.width == 8 || f.width == 16)) return 3;
    offset += !std::strncmp(f.name, "atom.", 5) ? 2 * f.width : f.width;
  }
  if (offset != stride) return 4;
  L wrong_sign = 0, half_compare = 0, wrong_fp32 = 0, wrong_fp64 = 0, late = 0;
  L seen = 0, errors[operations][2] = {};
  for (U i = 0; i != rows; ++i) {
    Trial t;
    unsigned char record[2][stride];
    U bad = 1;
    if (std::fread(&t, sizeof(t), 1, in) != 1 || std::fread(record, sizeof(record), 1, out) != 1 ||
        std::fread(&bad, sizeof(bad), 1, guards) != 1 || bad) return 6;
    auto answer = make_input(i);
    if (std::memcmp(&t, &answer, sizeof(t))) return 7;
    for (U k = 0; k < 2; ++k) {
      for (auto& f : cols) {
        const char* name = f.name;
        Example e = std::strstr(name, ".f") ? t.fp : t.word;
        if (k && std::strstr(name, ".add.") && std::strstr(name, ".f64") &&
            distinct(L(e.before), L(e.operand))) e.operand = 0x3ff0000000000000ull;
        const U128 keep = mask(f.width), before = e.before & keep;
        const unsigned char* start = record[k] + f.offset;
        bool error = false;
        const bool update = !std::strncmp(name, "atom.", 5);
        if (update || !std::strncmp(name, "ld.", 3)) {
          error = get(start, f.width) != before;
          start += f.width;
          ++seen;
        }
        if (std::strncmp(name, "ld.", 3)) {
          const U128 value = selected(name, f.width, e, k);
          error |= get(start, f.width) != value;
          ++seen;
          if (update) late += value != before;
          if (std::strstr(name, ".min.") || std::strstr(name, ".max."))
            wrong_sign += selected(name, f.width, e, k, true) != value;
          if (std::strstr(name, ".cas.") && f.width == 16)
            half_compare += value != (L(e.before) == L(e.compare) ? e.operand : e.before);
          if (std::strstr(name, ".f32")) wrong_fp32 += selected(name, f.width, e, !k) != value;
          if (std::strstr(name, ".f64")) wrong_fp64 += selected(name, f.width, e, !k) != value;
        }
        if (error) ++errors[f.number][k];
      }
    }
  }
  if (std::fgetc(in) != EOF || std::fgetc(out) != EOF || std::fgetc(guards) != EOF) return 8;
  L total = 0;
  for (auto& f : cols) {
    auto* p = errors[f.number];
    if (p[0] || p[1]) std::printf("%s global %lu shared %lu\n", f.name, p[0], p[1]);
    total += p[0] + p[1];
  }
  std::printf("%lu fields. Incorrect signed comparisons %lu, partial CAS %lu, wrong FP32 and FP64 memory paths %lu %lu, late reads %lu. Wrong instructions %lu\n",
              seen, wrong_sign, half_compare, wrong_fp32, wrong_fp64, late, total);
  return total || !(wrong_sign && half_compare && wrong_fp32 && wrong_fp64 && late);
}
