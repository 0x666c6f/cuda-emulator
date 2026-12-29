// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <cstdio>
#include <vector>

namespace scales {
using U = uint32_t;
struct Input { U a, b; };
struct Output { U rz, rp, rz_sat, rp_sat; };
static_assert(sizeof(Output) == 16);
constexpr U floats = 1550 * 4, halves = 65536 * 4, pairs = 65536;

inline std::vector<Input> inputs() {
  std::vector<Input> in;
  auto add = [&](U x) {
    for (U y : {0xbf800000u, 0x40000000u}) {
      in.push_back({x, y});
      in.push_back({y, x});
    }
  };
  for (U sign : {0u, 0x80000000u}) {
    for (U e = 0; e < 255; ++e) {
      const U x = e ? e << 23 : 0x00400000u;
      add(sign | (x - 1));
      add(sign | x);
      add(sign | (x + 1));
    }
    for (U x : {0u, 1u, 0x00401234u, 0x3fc00000u, 0x7f400000u, 0x7f7fffffu,
                0x7f800000u, 0x7f800001u, 0x7fc12345u, 0x7fffffffu})
      add(sign | x);
  }
  for (U x = 0; x < 65536; ++x) add(x << 16);
  for (U x = 0; x < pairs; ++x) in.push_back({x, 0});
  return in;
}

inline int emit(const std::vector<Output>& out) {
  // Little-endian words, four per narrowing and one per expansion.
  const U one = 1;
  if (!*reinterpret_cast<const unsigned char*>(&one)) return 2;
  for (U i = 0; i < out.size(); ++i) {
    const size_t bytes = i < floats + halves ? sizeof(Output) : sizeof(U);
    if (std::fwrite(&out[i], 1, bytes, stdout) != bytes) return 3;
  }
  return std::fflush(stdout) != 0;
}
}  // namespace scales
