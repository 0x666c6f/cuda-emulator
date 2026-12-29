// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include "api.h"
#include "cuda_builtins.h"
#include "mxf4_emu.h"
#include "ue8m0x2.h"
#include "vectors.h"

thread_local int p1::emu_rounding = 0;

namespace {
using U = uint32_t;
using Pair = uint16_t;
static_assert(sizeof(float) == 4 && CUDA_EMULATOR_API == 1 && CUDA_EMULATOR_ABI == 2);

// Index bits: 1 for upward, 2 for finite saturation.
constexpr Pair (*fp[])(U, U) = {
    emu::cvt_rz_ue8m0x2_f32, emu::cvt_rp_ue8m0x2_f32,
    emu::cvt_rz_satfinite_ue8m0x2_f32, emu::cvt_rp_satfinite_ue8m0x2_f32};
constexpr Pair (*bf[])(U) = {
    emu::cvt_rz_ue8m0x2_bf16x2, emu::cvt_rp_ue8m0x2_bf16x2,
    emu::cvt_rz_satfinite_ue8m0x2_bf16x2, emu::cvt_rp_satfinite_ue8m0x2_bf16x2};
static_assert(fp[1](0xbf800001, 0x00400001) == 0x8001);
static_assert(fp[0](0xbf800001, 0x00400001) == 0x7f00);
static_assert(fp[0](0x7f000001, 0xff800000) == 0xfeff);
static_assert(fp[1](0x7f000001, 0xff800000) == 0xffff);
static_assert(fp[3](0x7f000001, 0xff800000) == 0xfefe);
static_assert(bf[3](0xff80ff81) == 0xfeff);
static_assert(emu::cvt_rn_bf16x2_ue8m0x2(0xff00) == 0x7fff0040);

void equal(const char* label, U input, U variant, U got, U want) {
  if (got == want) return;
  std::fprintf(stderr, "%s input=%08x variant=%u got=%08x expected=%08x\n", label, input, variant, got, want);
  std::exit(1);
}

// Positive binary32 powers, in order. Search the lattice instead of
// extracting the input exponent or inspecting its trailing bits.
U powers[255];
U oracle(U raw, int variant) {
  const U x = raw & 0x7fffffffu;
  if (x > 0x7f800000u) return 255;
  if (x == 0x7f800000u) return variant & 2 ? 254 : 255;
  const U* p = std::lower_bound(powers, powers + 255, x);
  int pos = int(p - powers);
  if (!(variant & 1) && pos && (pos == 255 || *p != x)) --pos;
  return U(std::min(pos, variant & 2 ? 254 : 255));
}

struct Sweep {
  U total = 0, directed = 0, directed_sat = 0, clip_z = 0, clip_p = 0, nan = 0;
  U trunc_rp = 0, trunc_sat = 0;
  void sample(U raw, bool short_input) {
    U observed[4]{};
    for (int v = 0; v < 4; ++v) {
      const U want = oracle(raw, v);
      for (U other : {0xbf800000u, 0x40000000u}) {
        const U anchor = other == 0xbf800000u ? 127 : 128;
        const U hi = short_input ? bf[v]((raw & 0xffff0000u) | (other >> 16)) : fp[v](raw, other);
        const U lo = short_input ? bf[v]((other & 0xffff0000u) | (raw >> 16)) : fp[v](other, raw);
        equal(short_input ? "BF high" : "FP high", raw, v, hi, want * 256 + anchor);
        equal(short_input ? "BF low" : "FP low", raw, v, lo, anchor * 256 + want);
        observed[v] = lo & 255;
      }
    }
    if (!short_input) {
      // Bad shortcut: truncate FP32 to BF16 before rounding upward.
      trunc_rp += (bf[1](raw >> 16) & 255) != observed[1];
      trunc_sat += (bf[3](raw >> 16) & 255) != observed[3];
    }
    ++total;
    directed += observed[0] != observed[1];
    directed_sat += observed[2] != observed[3];
    clip_z += observed[0] != observed[2];
    clip_p += observed[1] != observed[3];
    nan += observed[3] == 255;
  }
};

void conversions() {
  powers[0] = 0x00400000;
  powers[1] = 0x00800000;
  for (int i = 2; i < 255; ++i) powers[i] = powers[i - 1] + 0x00800000;
  Sweep f, b;
  for (U sign : {0u, 0x80000000u}) {
    for (U x : powers) {
      f.sample(sign | (x - 1), false);
      f.sample(sign | x, false);
      f.sample(sign | (x + 1), false);
    }
    for (U x : {0u, 1u, 0x00401234u, 0x3fc00000u, 0x7f400000u, 0x7f7fffffu,
                0x7f800000u, 0x7f800001u, 0x7fc12345u, 0x7fffffffu})
      f.sample(sign | x, false);
  }
  for (U x = 0; x < 65536; ++x) b.sample(x << 16, true);
  auto totals = [](const Sweep& s, U n, U up, U up_sat, U z, U p, U nan) {
    equal("samples", n, 0, s.total, n);
    equal("RZ vs RP", n, 0, s.directed, up);
    equal("RZ vs RP sat", n, 0, s.directed_sat, up_sat);
    equal("RZ clipping", n, 0, s.clip_z, z);
    equal("RP clipping", n, 0, s.clip_p, p);
    equal("NaN vs finite clamp", n, 0, s.nan, nan);
  };
  totals(f, 1550, 1026, 1020, 2, 8, 6);
  equal("premature BF16 truncation", f.total, 1, f.trunc_rp, 512);
  equal("premature BF16 truncation", f.total, 3, f.trunc_sat, 512);
  totals(b, 65536, 64642, 64388, 2, 256, 254);

  auto expand = [](U x) { return x == 255 ? 0x7fffu : powers[x] / 65536; };
  U swaps = 0, zero = 0, special = 0;
  for (U x = 0; x < 65536; ++x) {
    const U hi = x / 256, lo = x % 256;
    const U got = emu::cvt_rn_bf16x2_ue8m0x2(Pair(x));
    equal("expand", x, 0, got, expand(hi) * 65536 + expand(lo));
    for (int v = 0; v < 4; ++v) equal("return", x, v, bf[v](got), x);
    swaps += got != expand(lo) * 65536 + expand(hi);
    const U bad_zero = (hi ? expand(hi) : 0) * 65536 + (lo ? expand(lo) : 0);
    const U bad_inf = (hi == 255 ? 0x7f80 : expand(hi)) * 65536 + (lo == 255 ? 0x7f80 : expand(lo));
    zero += got != bad_zero;
    special += got != bad_inf;
  }
  equal("reversed unpack", 65536, 0, swaps, 65280);
  equal("zero instead of minimum", 65536, 0, zero, 511);
  equal("infinity instead of NaN", 65536, 0, special, 511);
}

alignas(128) U guard[1024];
enum Trial { clean, reverse_a, reverse_b, poison, limits };
struct Frame {
  U a[32], b[32], d[32][4];
};

U insert(Pair pair, bool high) {
  return high ? (U(pair) << 16) | 0xffffu : 0xffff0000u | pair;
}

Frame run(int v, bool high, Trial trial) {
  Frame out{};
  emu::run_grid(1, 32, 0, [&] {
    const int t = threadIdx.x, q = t / 4, s = t % 4;
    // Both row bands. Only K=0 and K=63 contribute, with products 1 and 2.
    const U first = s == 0 ? 2 : 0;
    const U last = s == 3 ? 0x40000000u : 0;
    const U a[] = {first, first, last, last};
    const U b[] = {first, last >> 1};
    U sa = ~U{0}, sb = ~U{0};
    if (s / 2 == int(high)) {
      const int i = q + 8 * (s & 1);
      const U step = U(i % 2) << 23;
      U lo = 0xbf800001u + step, hi = 0x40800000u + step;
      if (trial == poison && i == 0) lo = 0xff800001u;
      if (trial == limits) lo = 0x80000000u;
      sa = insert(trial == reverse_a ? fp[v](lo, hi) : fp[v](hi, lo), high);
    }
    if (s == (high ? 3 : 0)) {
      const U step = U(q % 2) << 7;
      U lo = 0x4080u + step, hi = 0xbf01u + step;
      if (trial == poison && q == 0) hi = 0x7fc1u;
      if (trial == limits) lo = 0xff80u;
      sb = insert(bf[v](trial == reverse_b ? (lo << 16) | hi : (hi << 16) | lo), high);
    }
    out.a[t] = sa;
    out.b[t] = sb;
    float acc[] = {float(2 * t + 1), float(2 * t + 2), float(2 * t + 65), float(2 * t + 66)};
    if (high) p1::mma_mxf4_fragments<2, 1, 2, 3>(acc, a, b, sa, sb);
    else p1::mma_mxf4_fragments<0, 0, 0, 0>(acc, a, b, sa, sb);
    std::memcpy(out.d[t], acc, sizeof acc);
  });
  return out;
}

// Expected scale bytes by logical supplier, including every unused byte.
U scale(bool right, int index, int v, Trial trial) {
  const U odd = index % 2, up = v & 1;
  U lo = (right ? 129 : 127 + up) + odd;
  U hi = (right ? 126 + up : 129) + odd;
  if (trial == poison && !index) (right ? hi : lo) = 255;
  if (trial == limits) lo = right ? (v & 2 ? 254 : 255) : 0;
  return trial == (right ? reverse_b : reverse_a) ? hi + 256 * lo : lo + 256 * hi;
}

U result(int i, int j, int v, Trial trial) {
  if ((trial == poison && (!i || !j)) || (trial == limits && !(v & 2))) return 0x7fffffffu;
  // Twice the unscaled dot, before per-row and per-column powers.
  const bool up = v & 1;
  const int factor = 1 << (i % 2 + j % 2);
  int dot = (up ? 32 : 16) * factor;
  if (trial == reverse_a) dot = (up ? 40 : 34) * factor;
  if (trial == reverse_b) dot = (up ? 68 : 65) * factor;
  if (trial == limits) dot = 2 + (up ? 16 : 8) * factor;
  const int n = 2 * (8 * i + j + 1) + dot;
  U e = 126, base = 1;
  while (base * 2 <= U(n)) { base *= 2; ++e; }
  return (e << 23) + (U(n) - base) * ((1u << 23) / base);
}

void composition() {
  emu::shared_region(guard, sizeof guard);
  U changed = 0, nan = 0;
  for (int mode : {0, 1}) {
    p1::emu_rounding = mode;
    for (bool high : {false, true}) {
      for (int v = 0; v < 4; ++v) {
        for (Trial trial : {clean, reverse_a, reverse_b, poison, limits}) {
          const Frame f = run(v, high, trial);
          const U id = ((mode * 2 + int(high)) * 4 + v) * 5 + trial;
          constexpr U first[][2] = {{0x41100000, 0x41880000}, {0x41900000, 0x41a80000},
                                    {0x42060000, 0x420c0000}, {0x7fffffff, 0x7fffffff},
                                    {0x40c00000, 0x41200000}};
          const bool invalid = trial == limits && !(v & 2);
          equal("D00", 0, id, f.d[0][0], invalid ? 0x7fffffffu : first[trial][v & 1]);
          U a[32], b[32];
          for (int t = 0; t < 32; ++t) a[t] = b[t] = ~U{0};
          auto store = [high](U pair) {
            return high ? pair * 65536 + 65535 : pair + 0xffff0000u;
          };
          for (int i = 0; i < 16; ++i)
            a[4 * (i % 8) + i / 8 + (high ? 2 : 0)] = store(scale(false, i, v, trial));
          for (int j = 0; j < 8; ++j)
            b[4 * j + (high ? 3 : 0)] = store(scale(true, j, v, trial));
          for (int t = 0; t < 32; ++t) {
            equal("SA", t, id, f.a[t], a[t]);
            equal("SB", t, id, f.b[t], b[t]);
          }
          for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 8; ++j) {
              const U d = f.d[4 * (i % 8) + j / 2][2 * (i / 8) + j % 2];
              equal("D", 8 * i + j, id, d, result(i, j, v, trial));
              changed += d != result(i, j, v, clean);
              nan += d == 0x7fffffffu;
            }
          }
        }
      }
    }
  }
  equal("launches", 0, 0, U(emu::launch_count()), 80);
  equal("changed D", 0, 0, changed, 6512);
  equal("NaN D", 0, 0, nan, 1392);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && !std::strcmp(argv[1], "--words")) {
    auto in = scales::inputs();
    if (in.size() != scales::floats + scales::halves + scales::pairs) return 2;
    std::vector<scales::Output> out;
    for (U i = 0; i < in.size(); ++i) {
      const auto [a, b] = in[i];
      if (i < scales::floats) {
        out.push_back({fp[0](a, b), fp[1](a, b), fp[2](a, b), fp[3](a, b)});
      } else if (i < scales::floats + scales::halves) {
        const U x = (a & 0xffff0000u) | (b >> 16);
        out.push_back({bf[0](x), bf[1](x), bf[2](x), bf[3](x)});
      } else {
        out.push_back({emu::cvt_rn_bf16x2_ue8m0x2(Pair(a)), 0, 0, 0});
      }
    }
    return scales::emit(out);
  }
  if (argc != 1) return 2;
  emu::require_build();
  conversions();
  composition();
  std::puts("24800 FP32 pairs, 1048576 BF16 pairs, 65536 expansions, 262144 round trips");
  std::puts("80 MXFP4 warps, 5120 scales, 10240 outputs, 6512 changed, 1392 NaN");
}
