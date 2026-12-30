// SPDX-License-Identifier: Apache-2.0
// Standalone bit-by-bit descriptions. This translation unit has no emulator includes.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include "count.h"

namespace {
using U = uint32_t;
using L = uint64_t;
struct Input {
  L x, y;
  U c, p, n, j, e, guard;
};
const char* const names[] = {
#include "names.inc"
  "__brev", "__brevll", "__popc", "__popcll", "__clz", "__clzll", "__fns", "__byte_perm",
  "__funnelshift_l", "__funnelshift_lc", "__funnelshift_r", "__funnelshift_rc",
  "__dp4a/s", "__dp4a/u", "__dp2a_lo/s", "__dp2a_lo/u", "__dp2a_hi/s", "__dp2a_hi/u", "__ffs", "__ffsll",
  "and.pred", "or.pred", "xor.pred", "not.pred", "offset -1", "offset -2", "offset INT_MIN",
  "lop3.or word", "lop3.or pred", "lop3.and pred", "bfi 7:9", "lop3 select"
};
static_assert(std::size(names) == cases + 32 && sizeof(Input) == 40);
struct Reader {
  FILE* f;
  explicit Reader(const char* path) : f(std::fopen(path, "rb")) {
    if (!f) std::exit(5);
  }
  template <class T>
  void take(T& x) {
    if (std::fread(&x, sizeof(x), 1, f) != 1) std::exit(6);
  }
  ~Reader() {
    if (std::fgetc(f) != EOF || std::ferror(f) || std::fclose(f)) std::exit(7);
  }
};

// Independent literal source-byte indices in increasing output order.
constexpr int perms[][4][4] = {
    {{0,1,2,3}, {1,2,3,4}, {2,3,4,5}, {3,4,5,6}},
    {{0,7,6,5}, {1,0,7,6}, {2,1,0,7}, {3,2,1,0}},
    {{0,0,0,0}, {1,1,1,1}, {2,2,2,2}, {3,3,3,3}},
    {{0,1,0,1}, {2,3,2,3}, {0,1,0,1}, {2,3,2,3}},
    {{0,1,2,3}, {1,1,2,3}, {2,2,2,3}, {3,3,3,3}},
    {{0,0,0,0}, {0,1,1,1}, {0,1,2,2}, {0,1,2,3}}};
U permute(U a, U b, U c, int mode) {
  U out = 0;
  for (int i = 3; i >= 0; --i) {
    const U sel = mode < 0 ? (c >> (4 * i)) & 15 : perms[mode][c % 4][i];
    U byte = ((sel & 4 ? b : a) >> (8 * (sel % 4))) & 255;
    if (mode == -1 && sel >= 8) byte = byte >= 128 ? 255 : 0;
    out = out * 256 + byte;
  }
  return out;
}
int digit(U value, U width, U i, bool sg) {
  const int base = 1 << width, raw = int((value >> (i * width)) % base);
  return sg && raw >= base / 2 ? raw - base : raw;
}
U dot(U a, U b, U c, U mode, bool sa, bool sb) {
  int64_t acc = c;
  const U w = mode ? 16 : 8;
  for (U i = 0; i < 32 / w; ++i)
    acc += digit(a, w, i, sa) * digit(b, 8, i + (mode == 2 ? 2 : 0), sb);
  return U(acc);
}
U nth(U a, U j, U e) {
  if (!e) return (a >> j) & 1 ? j : ~0u;
  // Build an ordered list first, then select the (absolute) rank.
  U which[32], size = 0;
  for (int i = 0; i != 32; ++i) {
    const int pos = e > 0x7fffffffu ? int(j) - i : int(j) + i;
    if (pos >= 0 && pos < 32 && ((a >> pos) & 1)) which[size++] = U(pos);
  }
  const U rank = e > 0x7fffffffu ? ~e + 1 : e;
  return rank <= size ? which[rank - 1] : ~0u;
}

struct Ref {
  L z[cases + 32]{};
  U next = 0;
  void add(L a) { z[next++] = a; }
  static U first(L a) {
    U n = 0;
    if (a) {
      n = 1;
      while (!(a & 1)) { ++n; a /= 2; }
    }
    return n;
  }
  explicit Ref(const Input& r) {
    const U a = U(r.x), b = U(r.y), p = r.p % 256, n = r.n % 256;
    for (U w : {32u, 64u}) {
      L rev = 0, insert = 0;
      U last = ~0u, total = 0;
      for (U i = 0; i < w; ++i) {
        const U one = (r.x >> i) & 1;
        if (one) last = i;
        total += one;
        rev = rev * 2 + one;
        const L patch = i >= p && i < p + n ? r.x >> (i - p) : r.y >> i;
        insert |= (patch & 1) << i;
      }
      add(last == ~0u ? w : w - last - 1);
      add(total);
      add(rev);
      for (bool sg : {true, false}) {
        U top = ~0u;
        const U sign = sg && ((r.x >> (w - 1)) & 1);
        for (U i = 0; i < w; ++i) if (((r.x >> i) & 1) != sign) top = i;
        add(top);
        add(top == ~0u ? top : w - top - 1);
        const U pad = sg && n && (p + n > w ? sign : ((r.x >> (p + n - 1)) & 1));
        L field = 0;
        for (U i = 0; i < w; ++i) {
          const L bit = i < n && p + i < w ? (r.x >> (p + i)) & 1 : pad;
          field |= bit << i;
        }
        add(field);
      }
      add(insert);
    }
    // Hardware observation for the most negative s32. See offset.cu.
    add(r.e == 0x80000000u ? 0u : nth(a, r.j, r.e));
    for (bool clamp : {false, true}) {
      const U pos = clamp ? r.p : r.p % 32, len = clamp ? r.n : r.n % 32;
      U mask = 0, sx = 0, zx = 0, left = 0, right = 0;
      const U amount = len > 32 ? 32 : len;
      const L pair = L(b) * 4294967296ULL + a;
      for (U i = 0; i < 32; ++i) {
        if (i >= pos && i - pos < len) mask |= 1u << i;
        if (i < len) zx |= a & (1u << i);
        if (len && i >= len && (a >> (len - 1) & 1)) sx |= 1u << i;
        if ((pair >> (32 + i - amount)) & 1) left |= 1u << i;
        if ((pair >> (i + amount)) & 1) right |= 1u << i;
      }
      add(mask); add(sx | zx); add(zx); add(left); add(right);
    }
    for (int mode = -1; mode < 6; ++mode) add(permute(a, b, r.c, mode));
    for (U w : {16u, 32u, 64u}) {
      L ans[9]{};
      ans[4] = 1;
      for (U i = 0; i < w; ++i) {
        bool lhs = (r.x >> i) & 1, rhs = (r.y >> i) & 1;
        if (lhs && rhs) ans[0] |= L(1) << i;
        if (lhs || rhs) ans[1] |= L(1) << i;
        if (lhs != rhs) ans[2] |= L(1) << i;
        if (!lhs) ans[3] |= L(1) << i;
        if (lhs) ans[4] = 0;
        if (r.n <= i && ((r.x >> (i - r.n)) & 1)) ans[5] |= L(1) << i;
        if (r.n < w - i) {
          if ((r.x >> (i + r.n)) & 1) ans[6] |= L(1) << i;
        } else if ((r.x >> (w - 1)) & 1) ans[7] |= L(1) << i;
      }
      ans[7] |= ans[6];
      ans[8] = ans[6];
      for (L v : ans) add(v);
    }
    for (U mode : {0u, 1u, 2u})
      for (bool sa : {true, false})
        for (bool sb : {true, false}) add(dot(a, b, r.c, mode, sa, sb));
    if (next != cases) std::exit(8);
    for (U i : {2,12,1,11,0,10}) add(z[i]);
    add(nth(a, r.j, r.c % 71u - 35u));
    add(permute(a, b, r.c, -2));
    for (U i : {24,29,25,30,65,68,69,72,73,76}) add(z[i]);
    add(first(a)); add(first(r.x));
    const bool lhs = a & 1, rhs = b & 1;
    add(lhs && rhs); add(lhs || rhs); add(lhs != rhs); add(!lhs);
    add(nth(a, r.j, -1u)); add(nth(a, r.j, -2u)); add(0);
    add(~(a ^ b)); add((~(a ^ b) != 0) || (r.c & 1)); add((a & b) && (r.c & 1));
    add((b & ~0xff80u) | ((a & 511u) << 7));
    add((a & b) | (~a & r.c));
  }
};
}  // namespace

int main() {
  Reader input("fields.in"), words("fields.out"), args("truths.in"), tables("truths.out");
  U bad[cases + 32]{}, total = 0, sign_control = 0, swap_control = 0, lut_control = 0;
  for (U i = 0; i < 196608; ++i) {
    Input t;
    L got[cases + 32];
    input.take(t);
    words.take(got);
    const Ref ref(t);
    if (ref.next != std::size(got) || t.guard != 0x13ae99d7u) return 9;
    for (U k = 0; k < std::size(got); ++k) {
      if (got[k] == ref.z[k]) continue;
      if (!bad[k]++) std::fprintf(stderr, "%s row %u a=%llx b=%llx c=%x p=%x n=%x j=%u e=%x got=%llx expected=%llx\n",
          names[k], i, (unsigned long long)t.x, (unsigned long long)t.y, t.c, t.p, t.n, t.j, t.e,
          (unsigned long long)got[k], (unsigned long long)ref.z[k]);
      ++total;
    }
    sign_control += got[31] != ref.z[cases + 7];
    swap_control += got[24] != ref.z[25];
  }
  for (U k = 0; k < std::size(bad); ++k)
    if (bad[k]) std::printf("%s wrong %u\n", names[k], bad[k]);
  Input combos[512];
  args.take(combos);
  for (U lut = 0; lut < 256; ++lut) {
    for (const Input& t : combos) {
      U got[4], truth = 0;
      tables.take(got);
      for (U i = 0; i < 32; ++i) {
        const U index = 4 * (t.x >> i & 1) + 2 * (t.y >> i & 1) + (t.c >> i & 1);
        truth |= ((lut >> index) & 1) << i;
      }
      const U q = t.j & 1;
      const U expected[] = {truth, truth, truth && q, truth || q};
      for (U i = 0; i < 4; ++i) total += got[i] != expected[i];
      lut_control += got[2] != expected[3];
    }
  }
  std::printf("196608 x %zu fields, 131072 x 4 logic, wrong %u. Controls sign %u swap %u predicate %u\n",
              std::size(names), total, sign_control, swap_control, lut_control);
  return total || !sign_control || !swap_control || !lut_control;
}
