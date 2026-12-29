// SPDX-License-Identifier: Apache-2.0
// Conversion happens in the lane. Check its fragments even when two layout errors cancel in D.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include "api.h"
#include "cuda_builtins.h"
#include "e2m1x2.h"
#include "mxf4_emu.h"

thread_local int p1::emu_rounding = 0;

namespace {
using U = uint32_t;
static_assert(sizeof(float) == 4 && CUDA_EMULATOR_API == 1 && CUDA_EMULATOR_ABI == 2);
alignas(128) U guard[1024];

struct Lane {
  U a[4], b[2], sa, sb, c[4], d[4];
};
struct Warp {
  Lane lane[32];
};

enum Change { direct, via_half, swap_pair, swap_group, swap_scale, swap_lane, relabel };
struct Case {
  Change a, b;
  int aw, bw, sa, sb, dw;  // changed words relative to direct
  U first_d;              // first different D, or D[0,0] if identical
};
constexpr Case cases[] = {
    {direct, direct, 0, 0, 0, 0, 0, 0x42da0000},
    {via_half, direct, 128, 0, 0, 0, 128, 0x41500000},
    {direct, via_half, 0, 64, 0, 0, 128, 0x42aa0000},
    {via_half, via_half, 128, 64, 0, 0, 128, 0x41c80000},
    {swap_pair, direct, 128, 0, 0, 0, 128, 0xc20c0000},
    {direct, swap_pair, 0, 64, 0, 0, 128, 0xc20c0000},
    {swap_pair, swap_pair, 128, 64, 0, 0, 0, 0x42da0000},
    {swap_group, direct, 128, 0, 0, 0, 128, 0x43a58000},
    {direct, swap_group, 0, 64, 0, 0, 128, 0x432f0000},
    {swap_scale, direct, 0, 0, 16, 0, 128, 0x42a40000},
    {direct, swap_scale, 0, 0, 0, 8, 128, 0x43b6c000},
    {relabel, relabel, 128, 64, 16, 8, 0, 0x42da0000},
    {swap_lane, direct, 64, 0, 0, 0, 16, 0x43dd0000},
    {direct, swap_lane, 0, 32, 0, 0, 16, 0x43dd0000},
    {swap_lane, swap_lane, 64, 32, 0, 0, 0, 0x42da0000},
};

static_assert(sizeof cases / sizeof cases[0] == 15);

// Actual path. Even K goes in the low nibble, so supply the odd word first.
// All inputs lie one binary32 step from exactly representable binary16 midpoints.
U pack(bool right, int index, int group, int slot, Change change) {
  constexpr U raw[2][2][2] = {
      {{0xbf3fffff, 0x3e800001}, {0xc05fffff, 0x40a00001}},
      {{0x3fa00001, 0x40200001}, {0x3e800001, 0x3fa00001}}};
  if (change == swap_group || change == relabel) group ^= 1;
  if (change == swap_lane) slot ^= 1;
  const int mark = right ? 2 * index + 1 : (index + 2) % 16;
  U out = 0;
  for (int j = 0; j < 4; ++j) {
    const U sign = 4 * slot + j == mark ? 0x80000000u : 0u;
    const U lo = raw[right][group][0] ^ sign, hi = raw[right][group][1] ^ sign;
    U byte;
    if (change == via_half) {
      // Only for these normal inputs, away from binary16 ties. Drop the low 13
      // bits after rounding and rebase the exponent. Keep both signs, even on zero.
      auto half = [](U x) {
        return ((x >> 16) & 0x8000u) | (((x & 0x7fffffffu) + 4096u - (112u << 23)) >> 13);
      };
      byte = emu::cvt_rn_satfinite_e2m1x2_f16x2((half(hi) << 16) | half(lo));
    } else if (change == swap_pair) {
      byte = emu::cvt_rn_satfinite_e2m1x2_f32(lo, hi);
    } else {
      byte = emu::cvt_rn_satfinite_e2m1x2_f32(hi, lo);
    }
    out |= byte << (8 * j);
  }
  return out;
}

U scales(bool right, int index, bool high, Change change) {
  const U base = 127 + (right ? index % 2 : index % 3);
  U lo = right ? base + 1 : base, hi = right ? base - 1 : base + 1;
  const U pair = change == swap_scale || change == relabel ? (lo << 8) | hi : (hi << 8) | lo;
  return high ? (pair << 16) | 0xffffu : 0xffff0000u | pair;
}

Warp run(bool high, Case c) {
  Warp out{};
  emu::run_grid(1, 32, 0, [&] {
    const int t = threadIdx.x, q = t / 4, s = t % 4;
    Lane& v = out.lane[t];
    for (int h = 0; h < 2; ++h) {
      v.a[2 * h] = pack(false, q, h, s, c.a);
      v.a[2 * h + 1] = pack(false, q + 8, h, s, c.a);
      v.b[h] = pack(true, q, h, s, c.b);
    }
    v.sa = s / 2 == int(high) ? scales(false, q + 8 * (s % 2), high, c.a) : ~U{0};
    v.sb = s == (high ? 3 : 0) ? scales(true, q, high, c.b) : ~U{0};
    float acc[4];
    for (int r = 0; r < 4; ++r) acc[r] = float(2 * t + 1 + 64 * (r / 2) + r % 2);
    std::memcpy(v.c, acc, sizeof acc);
    if (high) p1::mma_mxf4_fragments<2, 1, 2, 3>(acc, v.a, v.b, v.sa, v.sb);
    else p1::mma_mxf4_fragments<0, 0, 0, 0>(acc, v.a, v.b, v.sa, v.sb);
    std::memcpy(v.d, acc, sizeof acc);
  });
  return out;
}

// Reference. Logical row-major A[16][64], B[64][8]. Codes are hand predictions,
// including the sign of a rounded zero. No conversion, unpacker or warp helpers.
int code(bool right, int index, int k, Change change) {
  constexpr int a[] = {9, 1, 13, 7}, b[] = {3, 5, 1, 3};
  constexpr int via_a[] = {10, 0, 14, 6}, via_b[] = {2, 4, 0, 2};
  if (change == swap_pair) k ^= 1;
  if (change == swap_group || change == relabel) k ^= 32;
  if (change == swap_lane) k ^= 8;
  const int pos = 2 * (k / 32) + k % 2;
  const int value = change == via_half ? (right ? via_b[pos] : via_a[pos]) : (right ? b[pos] : a[pos]);
  const int pair = k % 32 / 2;
  const bool negate = right ? pair == index + index + 1 : (pair + 14) % 16 == index;
  return value ^ (negate ? 8 : 0);
}

int exponent(bool right, int index, int h, Change change) {
  if (change == swap_scale || change == relabel) h = 1 - h;
  return right ? index % 2 + 1 - 2 * h : index % 3 + h;
}

int twice(int x) {
  constexpr int mag[] = {0, 1, 2, 3, 4, 6, 8, 12};
  return (x < 8 ? 1 : -1) * mag[x % 8];
}

// Encode an exact integer multiple of 1/8 directly as binary32.
U bits(int n) {
  if (!n) return 0;
  U v = U(n < 0 ? -n : n), e = 147;
  if (v >= (1u << 24)) std::abort();
  while (v < (1u << 23)) { v *= 2; --e; }
  return (n < 0 ? 0x80000000u : 0u) | (e << 23) | (v & 0x7fffffu);
}

Warp reference(bool high, Case c) {
  Warp out{};
  int a[16][64], b[64][8];
  for (Lane& v : out.lane) v.sa = v.sb = ~U{0};
  for (int side = 0; side < 2; ++side) {
    for (int i = 0; i < (side ? 8 : 16); ++i) {
      const int supplier = side ? 4 * i + (high ? 3 : 0) : 4 * (i % 8) + i / 8 + (high ? 2 : 0);
      U& scale = side ? out.lane[supplier].sb : out.lane[supplier].sa;
      for (int h = 0; h < 2; ++h) {
        const int shift = 8 * h + (high ? 16 : 0);
        const U value = U(127 + exponent(side, i, h, side ? c.b : c.a));
        scale = (scale & ~(255u << shift)) | (value << shift);
      }
      for (int k = 0; k < 64; ++k) {
        const int x = code(side, i, k, side ? c.b : c.a);
        Lane& v = out.lane[4 * (i % 8) + k % 32 / 8];
        if (side) {
          b[k][i] = twice(x);
          v.b[k / 32] |= U(x) << (4 * (k % 8));
        } else {
          a[i][k] = twice(x);
          v.a[i / 8 + 2 * (k / 32)] |= U(x) << (4 * (k % 8));
        }
      }
    }
  }
  for (int i = 0; i < 16; ++i) {
    for (int j = 0; j < 8; ++j) {
      Lane& v = out.lane[4 * (i % 8) + j / 2];
      const int r = 2 * (i / 8) + j % 2;
      int sum = 8 * (8 * i + j + 1);
      v.c[r] = bits(sum);
      for (int k = 0; k < 64; ++k) {
        const int shift = 1 + exponent(false, i, k / 32, c.a) + exponent(true, j, k / 32, c.b);
        sum += a[i][k] * b[k][j] * (1 << shift);
      }
      v.d[r] = bits(sum);
    }
  }
  return out;
}

void check(bool high, int id, const Warp& clean) {
  const Case c = cases[id];
  const Warp predicted = reference(high, c), actual = run(high, c);
  int aw = 0, bw = 0, sa = 0, sb = 0, dw = 0, first = -1;
  U witness = actual.lane[0].d[0];
  for (int t = 0; t < 32; ++t) {
    const Lane& v = actual.lane[t];
    const Lane& p = predicted.lane[t];
    const Lane& base = clean.lane[t];
    auto match = [&](const char* field, int r, U got, U want) {
      if (got != want) {
        std::fprintf(stderr, "mode=%d high=%d case=%d lane=%d %s%d got=%08x want=%08x\n",
                     p1::emu_rounding, int(high), id, t, field, r, got, want);
        std::exit(1);
      }
    };
    match("SA", 0, v.sa, p.sa);
    match("SB", 0, v.sb, p.sb);
    sa += v.sa != base.sa;
    sb += v.sb != base.sb;
    for (int r = 0; r < 4; ++r) {
      match("A", r, v.a[r], p.a[r]);
      aw += v.a[r] != base.a[r];
      if (r < 2) {
        match("B", r, v.b[r], p.b[r]);
        bw += v.b[r] != base.b[r];
      }
      match("C", r, v.c[r], p.c[r]);
      match("D", r, v.d[r], p.d[r]);
      if (v.d[r] != base.d[r]) {
        if (dw == 0) {
          witness = v.d[r];
          first = 4 * t + r;
        }
        ++dw;
      }
    }
  }
  const int expected_first = !c.dw ? -1 : c.dw == 16 ? 17 : 0;
  if (aw != c.aw || bw != c.bw || sa != c.sa || sb != c.sb || dw != c.dw ||
      first != expected_first || witness != c.first_d) {
    std::fprintf(stderr, "case=%d A/B/SA/SB/D=%d/%d/%d/%d/%d first=%d word=%08x\n",
                 id, aw, bw, sa, sb, dw, first, witness);
    std::exit(2);
  }
}
}  // namespace

int main() {
  emu::require_build();
  emu::shared_region(guard, sizeof guard);
  for (int mode : {0, 1}) {
    p1::emu_rounding = mode;
    for (bool high : {false, true}) {
      const Warp clean = reference(high, cases[0]);
      if (clean.lane[0].a[0] != 0x19911919 || clean.lane[0].b[0] != 0x5353db53 ||
          clean.lane[4].d[1] != 0x44128000) return 4;
      for (int i = 0; i < 15; ++i) check(high, i, clean);
    }
  }
  if (emu::launch_count() != 60) return 3;
  std::puts("60 warps, 11520 packed words, 3840 scale words, 7680 C and 7680 D words");
}
