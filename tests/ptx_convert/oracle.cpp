// SPDX-License-Identifier: Apache-2.0
// Independent of the emulator and CUDA. These two input domains need only
// bit fields and integer arithmetic in units of 2^-179.
#include <cstdint>
#include <cstdio>
#include <cstdlib>

using U = uint32_t;
using L = uint64_t;

template <class T>
static T read(FILE* f) {
  T value;
  if (!f || fread(&value, sizeof(value), 1, f) != 1) std::exit(2);
  return value;
}

static void finish(FILE* f) {
  if (fgetc(f) != EOF || !feof(f) || ferror(f) || fclose(f)) std::exit(3);
}

constexpr L edge = 0x3810000000000000ull, step = 1ull << 30;
constexpr U first = 0x00800000u;

// For |x| < 2^-126, a hypothetical normal with the same exponent
// as this input has spacing half as large as a subnormal FP32.
static U below(L mag, bool neg, U mode) {
  const L count = 2 * L(first) * (step / 2) - (edge - mag);
  const U mantissa = U(count / (step / 2)), tail = U(count % (step / 2));
  const bool rn = tail > step / 4 || (tail == step / 4 && (mantissa & 1));
  const bool carry[] = {tail && !neg, tail && neg, false, rn};
  return mantissa + carry[mode] >= 2 * first ? first : 0;
}

static int runs() {
  FILE* in = fopen("sweep.in", "rb");
  FILE* out = fopen("sweep.out", "rb");
  U errors = 0;
  L kept[2][4] = {};
  for (U i = 0; i < (1u << 19); ++i) {
    const L top = read<L>(in);
    const U neg = i & 1;
    const L mag = edge - L(i >> 1) * 4096;
    if (top != ((L(neg) << 63) | mag)) return 8;
    for (U j = 0; j < 2; ++j) {
      for (U k = 0; k < 8; ++k) {
        const U mode[] = {3, 2, 1, 0};
        const U op = mode[k % 4];
        const U v = mag - j == edge ? first : below(mag - j, neg, op);
        // Rounding is monotone here. Equal endpoints bound all 4095
        // samples in the interior, checked for equality in the capture.
        if (j && v != below(mag - 4095, neg, op)) return 9;
        if (k < 4 && v) kept[neg][k] += j ? 4095 : 1;
        const U expected = neg && k >= 4 ? 0u : (neg << 31) | v;
        errors += read<U>(out) != expected;
      }
    }
    errors += read<U>(out) != 0;
  }
  finish(in);
  finish(out);
  for (U neg = 0; neg < 2; ++neg) {
    printf("sign %u retained in RN/RZ/RM/RP", neg);
    for (L n : kept[neg]) printf(" %llu", static_cast<unsigned long long>(n));
    puts("");
  }
  printf("%u errors in the encoded last gap\n", errors);
  return errors ? 10 : 0;
}

int main() {
  FILE* in = fopen("expand.in", "rb");
  FILE* out = fopen("expand.out", "rb");
  U failures = 0, old = 0;
  for (U j = 0; j < (1u << 24); ++j) {
    const U f = read<U>(in);
    if (((f >> 23) & 255u) != 255u || ((f >> 31) << 23 | (f & 0x7fffffu)) != j) return 4;
    const L inf = (L(f >> 31) << 63) | 0x7ff0000000000000ull;
    const L payload = f & 0x7fffffu;
    const L expected = payload ? inf | ((payload | 0x400000u) << 29) : inf;
    const L a = read<L>(out), b = read<L>(out);
    failures += a != (payload ? 0x7fffffffe0000000ull : inf);
    failures += b != expected;
    old += a != expected;
  }
  finish(in);
  finish(out);
  printf("all-ones exponents: %u incorrect results, %u reject preserving every payload\n", failures, old);
  U errors = 0, before = 0, after[4] = {};
  in = fopen("contract.in", "rb");
  out = fopen("contract.out", "rb");

  for (U i = 0; i < (1u << 19); ++i) {
    const L x = read<L>(in), mag = x & 0x7fffffffffffffffull;
    if (mag < edge - 4 * step || mag > edge + 4 * step) return 5;
    const bool neg = x >> 63;
    const U sign = U(neg) << 31;
    const L units = (L(first) << 30) + (mag < edge ? mag - edge : 2 * (mag - edge));
    const U low = U(units >> 30), rest = U(units % step);
    const bool up[] = {rest && !neg, rest && neg, false, rest > step / 2 || (rest == step / 2 && (low & 1))};
    for (U j = 0; j < 8; ++j) {
      const U actual = read<U>(out);
      const U rounded = low + up[j & 3];
      const U result = j < 4 && mag < edge ? below(mag, neg, j) : rounded;
      before += actual != (sign | (j < 4 && mag < edge ? 0u : rounded));
      errors += actual != (result | sign);
      if (j < 4) after[j] += actual != (sign | (rounded < first ? 0u : rounded));
    }
  }
  finish(in);
  finish(out);
  printf("smallest normal: %u incorrect results, %u/%u/%u/%u reject flushing after RP/RM/RZ/RN\n",
         errors, after[0], after[1], after[2], after[3]);
  printf("%u reject flushing before rounding\n", before);
  if (failures || errors || !old || !before || !after[0] || !after[1] || after[2] || !after[3]) return 6;
  return runs();
}
