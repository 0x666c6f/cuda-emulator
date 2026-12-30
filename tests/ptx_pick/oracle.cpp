// SPDX-License-Identifier: Apache-2.0
// Check every device or host file against integer arithmetic, independent of the translator.
#include "records.cuh"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using I = __int128;
using Wide = unsigned __int128;

template <class T>
std::vector<T> load(const char* name, size_t count) {
  std::vector<T> values(count);
  FILE* f = std::fopen(name, "rb");
  if (!f || std::fread(values.data(), sizeof(T), count, f) != count ||
      std::fgetc(f) != EOF || std::ferror(f) || std::fclose(f)) std::exit(2);
  return values;
}

L mask(U w) { return L((Wide(1) << w) - 1); }
I value(L a, U w, bool sign) {
  a &= mask(w);
  return sign && (a >> (w - 1)) ? I(a) - (I(1) << w) : I(a);
}
I pick(I x, I y, bool large) { return (large ? x >= y : x <= y) ? x : y; }

struct Errors {
  const char* name;
  U wrong = 0;
  void expect(U row, U col, L actual, L wanted) {
    if (actual != wanted && !wrong++)
      std::fprintf(stderr, "%s row %u col %u got %llx expected %llx\n", name, row, col,
                   (unsigned long long)actual, (unsigned long long)wanted);
  }
  U finish() const { std::printf("%s errors %u\n", name, wrong); return wrong; }
};

U choices(const std::vector<Input>& rows) {
  const auto data = load<U>("choose.out", total * choices_count);
  Errors errors{"choose"};
  U carry = 0, tie = 0;
  for (U i = 0; i < total; ++i) {
    const auto& t = rows[i];
    U j = 0;
    auto put = [&](U v) { errors.expect(i, j, data[i * choices_count + j], v); ++j; };
    for (bool large : {false, true}) {
      for (U w : {32u, 16u}) {
        for (bool sign : {true, false}) {
          for (U mode = 0; mode < 4; ++mode) {
            for (bool relu : {false, true}) {
              if ((relu && (!sign || !mode)) || (!relu && mode == 3)) continue;
              U word = 0, first[2]{};
              for (U part = 0; part < 32 / w; ++part) {
                const U n = part * w;
                const I a = value(t.x >> n, w, sign), b = value(t.y >> n, w, sign);
                const I c = value(t.z >> n, w, sign);
                I result = pick(a, b, large);
                first[part] = result == a;
                if (!mode) tie += a == b;
                if (mode == 1) result = pick(result, c, large);
                if (mode == 2) {
                  const I wrapped = value(L(a + b), w, sign);
                  carry += wrapped != a + b;
                  result = pick(wrapped, c, large);
                }
                if (relu && result < 0) result = 0;
                word |= (U(result) & U(mask(w))) << n;
              }
              put(word);
              if (!mode) {
                if (w == 16) put(first[1]);
                put(first[0]);
              }
            }
          }
        }
      }
    }
    if (j != choices_count) std::exit(3);
  }
  if (!carry || !tie) std::exit(4);
  std::printf("wrapped adds %u equal selection lanes %u\n", carry, tie);
  return errors.finish();
}

U packed(const std::vector<Input>& rows) {
  const auto data = load<L>("packed.out", total * lanes_count);
  Errors errors{"packed"};
  U changed_sign = 0;
  for (U i = 0; i < total; ++i) {
    const auto& t = rows[i];
    U j = 0;
    for (U w : {16u, 32u, 64u, 16u, 8u}) {
      const U size = j == 0 ? 16 : w == 64 ? 64 : 32;
      for (bool sign : {true, false}) {
        for (U mode = 0; mode < 3; ++mode) {
          const bool has_relu = sign && size == 32 && mode != 2;
          for (U spell = 0; spell < (has_relu ? 3u : 1u); ++spell) {
            L result = 0;
            for (U pos = 0; pos < size; pos += w) {
              const I a = value(t.x >> pos, w, sign), b = value(t.y >> pos, w, sign);
              I answer = mode == 2 ? a + b : pick(a, b, mode == 1);
              if (spell && answer < 0) answer = 0;
              result |= (L(answer) & mask(w)) << pos;
            }
            const L got = data[i * lanes_count + j];
            errors.expect(i, j, got, result);
            if (j == 0) changed_sign += got != data[i * lanes_count + 3];
            ++j;
          }
        }
      }
    }
    if (j != lanes_count) std::exit(5);
  }
  std::printf("signed vs unsigned min %u\n", changed_sign);
  if (!changed_sign) std::exit(6);
  return errors.finish();
}

bool combine(U op, bool test, bool pred) {
  switch (op) {
    case 0: return test;
    case 1: return test && pred;
    case 2: return test || pred;
    default: return test != pred;
  }
}
U predicates(const std::vector<Input>& rows) {
  const auto data = load<B>("compare.out", total * predicates_count);
  Errors errors{"compare"};
  L wrong_negation = 0;
  for (U i = 0; i < total; ++i) {
    const auto& t = rows[i];
    U j = 0;
    for (U w : {16u, 32u, 64u}) {
      for (U n : {2u, 6u, 10u}) {
        const I a = value(t.x, w, n == 6), b = value(t.y, w, n == 6);
        const bool rel[] = {a == b, a != b, a < b, a <= b, a > b, a >= b, b > a, b >= a, b < a, b <= a};
        for (U cmp = 0; cmp < n; ++cmp) {
          for (U op = 0; op < 4; ++op) {
            const bool c = bool(t.z & 1) != (j % 3 == 0);
            const bool p = combine(op, rel[cmp], c), q = combine(op, !rel[cmp], c);
            const U expected = (p ? 15 : 0) + (q ? 16 : 0);
            const U got = data[i * predicates_count + j];
            errors.expect(i, j, got, expected);
            wrong_negation += expected != (p ? 15u : 16u);
            ++j;
          }
        }
      }
    }
    if (j != predicates_count) std::exit(7);
  }
  std::printf("wrong complement %llu\n", (unsigned long long)wrong_negation);
  if (!wrong_negation) std::exit(8);
  return errors.finish();
}

U moves(const std::vector<Input>& rows) {
  const auto data = load<L>("unpack.out", total * 57);
  const auto pair = [](U a, U b) -> L { return a + L(b) * 4294967296ULL; };
  Errors errors{"unpack"};
  U high_first = 0;
  for (U i = 0; i < total; ++i) {
    const auto& t = rows[i];
    const L x = t.x, y = t.y;
    const U a = U(x), b = U(y), c = t.z, d = U(x >> 32);
    const H u = H(a), v = H(b);
    const bool pick_a = (c % 2) != 0;
    const L perm = L(b >> 24) + (b & 0xff00u) + ((b & 255) << 16) + ((b & 0xff0000u) << 8);
    const L swapped = H(x >> 16) + L(H(x)) * 65536 + (L(H(x >> 48)) << 32) + (L(H(x >> 32)) << 48);
    const L want[] = {
        u, v, u, a, b, c, x, y, x, a, y, a, b, y, x, L(u % 256 * 256 + u / 256),
        perm, (c >> 16) % 256, u + L(v) * 65536, L(v) * 65536, v, c >> 16,
        swapped, pair(a, b), pair(b, c), a, d, b, y >> 32, pair(a, b), pair(c, d),
        b, a, x, 0x80000000u, 0x7ff0000000000001ULL, 0x1870a21, ~0u, U(-43), pick_a, b,
        pick_a ? u : v, pick_a ? v : u, pick_a ? u : v, pick_a ? a : b, pick_a ? b : a,
        pick_a ? a : b, pick_a ? x : y, pick_a ? y : x, pick_a ? x : y, pick_a ? b : a,
        pick_a ? y : x, a < b, value(a, 32, true) < value(b, 32, true),
        pair(a, a), v & 0xff00u, 57};
    static_assert(std::size(want) == 57);
    for (U j = 0; j < std::size(want); ++j) errors.expect(i, j, data[i * 57 + j], want[j]);
    high_first += data[i * 57 + 23] != pair(b, a);
  }
  std::printf("high word first %u\n", high_first);
  if (!high_first) std::exit(9);
  return errors.finish();
}
U shuffles(const std::vector<Input>& rows) {
  const auto data = load<L>("exchange.out", 2 * total);
  Errors errors{"exchange"};
  U unchanged = 0;
  for (U i = 0; i < total; ++i) {
    if (rows[i].guard != 0x4837429bu) std::exit(10);
    const L expected = rows[i ^ (i / 32 % 32)].x;
    for (U j = 0; j < 2; ++j) errors.expect(i, j, data[2 * i + j], expected);
    unchanged += expected == rows[i].x;
  }
  if (unchanged < total / 32 || unchanged == total) std::exit(11);
  return errors.finish();
}
}  // namespace

int main() {
  const auto rows = load<Input>("pick.in", total);
  const U failures = choices(rows) + packed(rows) + predicates(rows) + moves(rows) + shuffles(rows);
  return failures != 0;
}
