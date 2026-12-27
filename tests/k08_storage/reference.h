// SPDX-License-Identifier: Apache-2.0
// Scalar definition from tests/columns.rs. No kernel layout constants or emulator calls.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ref {
using Bytes = std::vector<uint8_t>;
constexpr unsigned experts = 12, cols = 4096, rows = 768, groups = 128;
constexpr unsigned codes = cols * rows / 2, matrix = codes + rows * groups, stride = matrix * 2;

inline uint64_t hash(uint64_t i) {
  uint64_t x = i + 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline Bytes records(bool many) {
  Bytes data(experts * stride);
  for (size_t i = 0; i < data.size() / 8; ++i) {
    uint64_t word = hash(i);
    memcpy(data.data() + 8 * i, &word, 8);
  }
  constexpr unsigned rate[] = {0, 4, 33, 100};
  for (unsigned e = 0; e < experts; ++e) {
    auto rec = data.data() + e * stride;
    for (unsigned i = 0; i < codes; i += rows / 2) rec[i] |= 15;
    for (unsigned i = codes; i < matrix; ++i) rec[i] = 116 + rec[i] % 4;
    for (unsigned r = 0; r < rows; ++r) {
      auto x = rec + matrix + codes + r * groups;
      uint64_t seed = e * 1000003 + r;
      unsigned low = 112 + hash(seed) % 6;
      bool far = hash(seed ^ 0xfa5) % 100 < rate[e % (many ? 4 : 2)];
      unsigned span = far ? 4 + hash(seed ^ 0x51) % 5 : hash(seed ^ 0x52) % 4;
      for (uint64_t g = 0; g < groups; ++g) x[g] = low + hash(seed ^ ((g + 1) << 40)) % (span + 1);
      x[0] = low;
      x[1] = low + span;
    }
  }
  return data;
}

struct Expected {
  Bytes data;
  unsigned far = 0, crowded = 0, invalid = 0;

  explicit Expected(const Bytes& input) : data(input) {
    for (unsigned e = 0; e < experts; ++e) {
      auto src = input.data() + e * stride + matrix;
      auto dst = data.data() + e * stride + matrix;
      memset(dst, 0, matrix);
      for (unsigned c = 0; c < cols; ++c)
        for (unsigned r = 0; r < rows; ++r) {
          unsigned nibble = (src[r * (cols / 2) + c / 2] >> (4 * (c % 2))) & 15;
          dst[c * (rows / 2) + r / 2] |= nibble << (4 * (r % 2));
        }
      for (unsigned tile = 0; tile < 3; ++tile) {
        auto exp = src + codes + tile * 32768;
        auto out = dst + codes + tile * 32768;
        unsigned n = 0;
        int base[256];
        for (unsigned r = 0; r < 256; ++r) {
          auto x = exp + r * groups;
          auto [lo, hi] = std::minmax_element(x, x + groups);
          invalid += *lo == 0 || *hi == 255;
          base[r] = *hi - *lo > 3 ? -1 : *lo;
          n += base[r] < 0;
        }
        far += n;
        if (n > 24) {
          ++crowded;
          memcpy(out, exp, 32768);
          continue;
        }
        memset(out + 8704, 255, 128);
        unsigned place = 0;
        for (unsigned r = 0; r < 256; ++r) {
          auto x = exp + r * groups;
          if (base[r] < 0) {
            out[8192 + r] = 255;
            out[8448 + r] = place;
            memcpy(out + 8832 + groups * place++, x, groups);
          } else {
            out[8192 + r] = base[r];
            for (unsigned g = 0; g < groups; ++g)
              out[g * 64 + r / 4] |= (x[g] - base[r]) << (2 * (r % 4));
          }
        }
      }
    }
    if (invalid) data = input;
  }
};
}  // namespace ref
