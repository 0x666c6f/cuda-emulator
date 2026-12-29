// SPDX-License-Identifier: Apache-2.0
#include <charconv>
#include <fstream>
#include <string>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "e4m3x2.h"
#include "api.h"
#include "cuda_builtins.h"
#include "mma_gb10.h"
#include "inputs.h"

namespace {
alignas(128) thread_local uint8_t guard[4096];

void check(const char* label, U i, U j, U got, U want) {
  if (got == want) return;
  std::fprintf(stderr, "%s [%u,%u] got=%08x want=%08x\n", label, i, j, got, want);
  std::exit(1);
}

struct Matrix {
  Element a[16][32], b[8][32];
  U expected[32][6] = {};
  Matrix(bool half, bool special, U flip = 0) {
    // Scatter by matrix coordinates, independently of the lane-side gather.
    for (U i = 0; i < 24; ++i)
      for (U k = 0; k < 32; ++k) {
        const U g = i % 8, lane = g * 4 + k / 4 % 4;
        const U reg = i < 16 ? i / 8 + 2 * (k / 16) : 4 + k / 16;
        const Element x = element(i < 16, i < 16 ? i : g, k ^ flip, half, special);
        (i < 16 ? a[i][k] : b[g][k]) = x;
        expected[lane][reg] |= x.code << (8 * (k % 4));
      }
  }
};

// All nonzero finite results here have at most 24 significant bits.
// Encode signed multiples of 2^-20 exactly, refusing any discarded one.
U encode(int64_t n) {
  if (n == 0) return 0;
  const U sign = n < 0 ? 0x80000000u : 0;
  uint64_t m = uint64_t(n < 0 ? -n : n);
  U e = 127 - 20 + 23;
  while (m >= (1u << 24)) {
    if (m & 1) std::abort();
    m /= 2;
    ++e;
  }
  while (m < (1u << 23)) {
    m *= 2;
    --e;
  }
  return sign | ((e - 1) * 0x800000u + U(m));
}

U reference(const Matrix& m, U row, U col, U flip_a = 0, U flip_b = 0, U extra = 0) {
  int64_t dot = 0;
  for (U k = 0; k < 32; ++k) {
    const Element& a = m.a[row][k ^ flip_a];
    const Element& b = m.b[col][k ^ flip_b];
    if (a.code == 127 || b.code == 127) return 0x7fffffffu;
    dot += int64_t(a.units) * b.units;
  }
  // 2^-18 per product, minimum combined scale 2^-2.
  return encode(dot * (1LL << (row % 3 + col % 3 + extra)) + ((8 * row + col + 1) << 20));
}

U pack(const Element* p, bool half) {
  auto pair = [half](U lo, U hi) -> U {
    return half ? emu::cvt_rn_satfinite_e4m3x2_f16x2((hi << 16) | lo)
                : emu::cvt_rn_satfinite_e4m3x2_f32(hi, lo);
  };
  return pair(p[0].raw, p[1].raw) | (pair(p[2].raw, p[3].raw) << 16);
}

U scale(U byte, U value) {
  return 0xffffffffu ^ ((255u ^ value) << (byte * 8));
}

// Device file order is case, lane, A0..3, B0..1, D0..3.
using Capture = U[6][32][10];

bool load(const char* path, Capture& data) {
  std::ifstream input(path);
  std::string word;
  for (auto& tile : data)
    for (auto& lane : tile)
      for (U& x : lane) {
        if (!(input >> word) || word.size() != 8) return false;
        const char* end = word.data() + word.size();
        const auto result = std::from_chars(word.data(), end, x, 16);
        if (result.ec != std::errc{} || result.ptr != end) return false;
      }
  return !(input >> word) && input.eof() && !input.bad();
}

struct Comparison {
  U words = 0, mismatches = 0, nans = 0, class_errors = 0, nan_bits = 0;

  void compare(U id, U lane, U r, U cpu, U gpu) {
    ++words;
    const bool output = r >= 6;
    const U mask = output ? 0x7fffffffu : 0x7fu;
    const U limit = output ? 0x7f800000u : 0x7eu;
    U x = cpu, y = gpu;
    for (U j = 0; j < (output ? 1u : 4u); ++j) {
      const bool a = (x & mask) > limit, b = (y & mask) > limit;
      nans += b;
      class_errors += a != b;
      nan_bits += a && b && ((x ^ y) & (output ? ~0u : 255u)) != 0;
      x >>= 8;
      y >>= 8;
    }
    if (cpu != gpu && mismatches++ == 0)
      std::fprintf(stderr, "case=%u lane=%u %c%u cpu=%08x gb10=%08x\n",
                   id, lane, r < 4 ? 'A' : output ? 'D' : 'B', r < 4 ? r : r - (output ? 6 : 4), cpu, gpu);
  }

  bool report(const char* group, U count, U expected_nan) const {
    std::printf("%s words=%u raw_errors=%u NaNs=%u class_errors=%u NaN_bit_errors=%u\n",
                group, words, mismatches, nans, class_errors, nan_bits);
    return words == count && nans == expected_nan && !mismatches && !class_errors && !nan_bits;
  }
};

Comparison stats[3];

template <U BA, U TA, U BB, U TB>
void warp(const Matrix& m, bool half, bool special, const Capture& device, U id) {
  U packed[32][6] = {}, out[32][4] = {};
  emu::run_grid(1, 32, 0, [&] {
    const U lane = threadIdx.x, g = lane / 4, t = lane % 4;
    U x[4], y[2];
    float c[4];
    for (U r = 0; r < 4; ++r) {
      x[r] = pack(&m.a[g + 8 * (r % 2)][16 * (r / 2) + 4 * t], half);
      packed[lane][r] = x[r];
      c[r] = float(8 * (g + 8 * (r / 2)) + 2 * t + r % 2 + 1);
    }
    for (U r = 0; r < 2; ++r) {
      y[r] = pack(&m.b[g][16 * r + 4 * t], half);
      packed[lane][4 + r] = y[r];
    }
    const U sa = t / 2 == TA ? scale(BA, 126 + (g + 8 * (t % 2)) % 3) : 0xffffffffu;
    const U sb = t == TB ? scale(BB, 126 + g % 3) : 0xffffffffu;
    emu::mma_gb10::e4m3<BA, TA, BB, TB>(c, x, y, sa, sb);
    for (U r = 0; r < 4; ++r) out[lane][r] = emu::bits<U>(c[r]);
  });
  if (id < 6)
    for (U lane = 0; lane < 32; ++lane)
      for (U r = 0; r < 10; ++r) {
        const U cpu = r < 6 ? packed[lane][r] : out[lane][r - 6];
        stats[r < 4 ? 0 : r < 6 ? 1 : 2].compare(id, lane, r, cpu, device[id][lane][r]);
      }

  for (U lane = 0; lane < 32; ++lane)
    for (U reg = 0; reg < 6; ++reg)
      check("fragment", lane, reg, packed[lane][reg], m.expected[lane][reg]);

  U nans = 0;
  for (U row = 0; row < 16; ++row)
    for (U col = 0; col < 8; ++col) {
      const U actual = out[4 * (row % 8) + col / 2][2 * (row / 8) + col % 2];
      const bool nan = (actual & 0x7fffffffu) > 0x7f800000u;
      check("NaN mask", row, col, nan, special && (row == 5 || col == 6));
      check("D", row, col, actual, reference(m, row, col));
      nans += nan;
    }
  check("NaN count", BA, TB, nans, special ? 23 : 0);
}

// Wrong mappings use only the independent dense data. Applying the same
// transposition to both operands changes every packed word but no dot.
void controls(const Matrix& direct, const Matrix& via) {
  U differences = 0;
  for (U row = 0; row < 16; ++row)
    for (U col = 0; col < 8; ++col) {
      const U d = reference(direct, row, col);
      differences += d != reference(via, row, col);
      check("A byte swap", row, col, reference(direct, row, col, 1, 0) != d, 1);
      check("B byte swap", row, col, reference(direct, row, col, 0, 1) != d, 1);
      check("both swaps", row, col, reference(direct, row, col, 1, 1), d);
      check("A group", row, col, reference(direct, row, col, 16, 0) != d, 1);
      check("B group", row, col, reference(direct, row, col, 0, 16) != d, 1);
      check("double scale", row, col, reference(direct, row, col, 0, 0, 1) != d, 1);
    }
  for (U lane = 0; lane < 32; ++lane)
    for (U r = 0; r < 6; ++r) {
      const U w = direct.expected[lane][r];
      const U swapped = ((w & 0xff00ffu) << 8) | ((w >> 8) & 0xff00ffu);
      check("word swap", lane, r, swapped != w, 1);
    }
  check("direct A0", 0, 0, direct.expected[0][0], 0xb040b939);
  check("direct B0", 0, 0, direct.expected[0][4], 0x403c38b9);
  check("via differences", 0, 0, differences, 126);
  check("swap D", 0, 0, reference(direct, 0, 0, 1, 0), 0x40968000);
  check("group D", 0, 0, reference(direct, 0, 0, 0, 16), 0x3f630000);
  check("scale D", 0, 0, reference(direct, 0, 0, 0, 0, 1), 0x3fef0000);
  check("direct D", 0, 0, reference(direct, 0, 0), 0x3fb78000);
  check("via D", 0, 0, reference(via, 0, 0), 0x3fb40000);
}

void cases(bool special, const Capture& device) {
  const Matrix direct(false, special), via(true, special);
  if (!special) controls(direct, via);
  warp<0, 0, 0, 0>(direct, false, special, device, special ? 2 : 0);
  warp<3, 1, 3, 3>(direct, false, special, device, special ? 3 : 1);
  // Only low-selector dense via-half was measured. Keep the other CPU checks.
  constexpr U cpu_only = 6;
  warp<0, 0, 0, 0>(via, true, special, device, special ? cpu_only : 4);
  warp<3, 1, 3, 3>(via, true, special, device, cpu_only);
  if (!special) warp<0, 0, 0, 0>(Matrix(false, false, 1), false, false, device, 5);
}
}  // namespace

int main(int argc, char** argv) {
  Capture device{};
  if (argc != 2 || !load(argv[1], device)) {
    std::fputs("expected a six-warp GB10 fixture\n", stderr);
    return 2;
  }
  emu::require_build();
  emu::shared_region(guard, sizeof guard);
  cases(false, device);
  cases(true, device);
  std::puts("9 CPU warps, 1728 fragment words, 1152 D words, 92 NaN outputs. GB10 subset:");
  const bool a = stats[0].report("A", 768, 2);
  const bool b = stats[1].report("B", 384, 2);
  const bool d = stats[2].report("D", 768, 46);
  return a && b && d ? 0 : 1;
}
