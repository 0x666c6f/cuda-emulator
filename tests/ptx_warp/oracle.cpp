// SPDX-License-Identifier: Apache-2.0
// Independent lane equations on the input and result files. No emulator code.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using U = uint32_t;
template <size_t N> using Row = std::array<U, N>;

template <size_t N>
std::vector<Row<N>> read(const char* name, size_t count) {
  std::vector<Row<N>> v(count);
  static_assert(sizeof(Row<N>) == 4 * N);
  FILE* f = fopen(name, "rb");
  if (!f || fread(v.data(), sizeof(Row<N>), count, f) != count ||
      fgetc(f) != EOF || !feof(f) || ferror(f) || fclose(f)) std::exit(2);
  return v;
}

U shuffle() {
  constexpr U rows = 1u << 20;
  const auto src = read<3>("shuffle.in", rows);
  const auto out = read<8>("shuffle.out", rows);
  U errors = 0, wrong = 0;
  U failed[4] = {}, rejected[4] = {};
  for (int i = 0; i < int(rows); ++i) {
    const int lane = i % 32, selector = i / 32 % 32, edge = i / 1024 % 32, mask = i / 32768;
    if (U(lane) != src[i][0] % 32 || U(selector) != src[i][1] % 32 ||
        U(edge) != src[i][2] % 32 || U(mask) != src[i][2] / 256 % 32) std::exit(3);
    const int bound = edge ^ ((lane ^ edge) & mask);
    const int from[4] = {selector ^ ((selector ^ lane) & mask), lane - selector, lane + selector, lane ^ selector};
    for (U j = 0; j < 4; ++j) {
      const bool valid = j == 1 ? from[j] >= bound : from[j] <= bound;
      const U selected = src[i - lane + (valid ? from[j] : lane)][0];
      if (out[i][j] != selected || out[i][4+j] != U(valid)) {
        if (failed[j] < 2)
          printf("shuffle %u lane %d selector %d edge %d mask %d expected %x|%d got %x|%u\n",
                 j, lane, selector, edge, mask, selected, valid, out[i][j], out[i][4+j]);
        ++failed[j];
      }
      rejected[j] += !valid;
    }
    wrong += (from[1] >= (lane & mask)) != out[i][5];
  }
  for (U j = 0; j < 4; ++j) {
    printf("shuffle %u mismatches %u clamped %u\n", j, failed[j], rejected[j]);
    errors += failed[j];
    if (!rejected[j] || rejected[j] == rows) std::exit(4);
  }
  printf("ignoring the up clamp would change %u predicates\n", wrong);
  if (!wrong) std::exit(5);
  return errors;
}

U groups() {
  constexpr U rows = 65536;
  const auto src = read<5>("groups.in", rows);
  const auto out = read<44>("groups.out", rows);
  U errors = 0, partial = 0, different = 0, unanimous_zero = 0;
  for (U i = 0; i < rows; ++i) {
    const U lane = i % 32, base = i - lane, mask = src[i][3], target = src[i][4], bit = 1u << lane;
    if (target >= 32 || !(mask & bit) || !(mask & (1u << target))) std::exit(6);
    U yes = 0, match = 0, both = 0, sum = 0, band = ~0u, bor = 0, bxor = 0;
    U lo = ~0u, hi = 0, lsign = ~0u, hsign = 0;
    constexpr U sign = 1u << 31;
    for (U j = 0; j < 32; ++j) {
      if (!(mask & (1u << j))) continue;
      const auto& y = src[base+j];
      if (y[3] != mask) std::exit(7);
      if (y[2]) yes |= 1u << j;
      if (src[i][0] == y[0]) {
        match |= 1u << j;
        if (src[i][1] == y[1]) both |= 1u << j;
      }
      sum += y[0];
      band &= y[0];
      bor |= y[0];
      bxor ^= y[0];
      lo = std::min(lo, y[0]);
      hi = std::max(hi, y[0]);
      lsign = std::min(lsign, y[0] ^ sign);
      hsign = std::max(hsign, y[0] ^ sign);
    }
    const U read = src[base + target][0];
    const Row<44> expected = {
      ~0u, lane, bit, bit-1, bit | (bit-1), ~(bit-1), ~(bit | (bit-1)),
      i % 128, 0, 0, i / 128 % 16, i / 2048 % 8, i / 16384, 128, 1, 1, 16, 8, 4,
      yes, yes == mask, yes != 0, yes == mask || yes == 0, mask ^ yes,
      match, match == mask ? mask : 0, match == mask, both, both == mask ? mask : 0, both == mask,
      sum, sum, lo, lsign ^ sign, hi, hsign ^ sign, band, bor, bxor,
      read, target <= lane ? read : src[i][0], target >= lane ? read : src[i][0], read,
      read ^ (target * 0x9e3779b9u)
    };
    for (U j = 0; j < expected.size(); ++j) {
      if (out[i][j] == expected[j]) continue;
      if (errors < 3) printf("group lane %u column %u expected %x got %x\n", i, j, expected[j], out[i][j]);
      ++errors;
    }
    partial += mask != ~0u;
    different += match != both;
    unanimous_zero += yes == 0;
  }
  printf("groups mismatches %u, partial participations %u, 32/64 differences %u, uniformly false %u\n",
         errors, partial, different, unanimous_zero);
  if (!partial || !different || !unanimous_zero) std::exit(8);
  return errors;
}

int main() {
  const U failures = shuffle() + groups();
  return failures != 0;
}
