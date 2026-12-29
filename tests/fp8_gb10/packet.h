// SPDX-License-Identifier: Apache-2.0
#ifndef FP8_PACKET_H
#define FP8_PACKET_H

#include <cstdint>
#include <cstdio>
#include <vector>

using U = uint32_t;
struct Pair {
  U x, y;
};
static_assert(sizeof(Pair) == 8 && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
constexpr U halves = 2 * 65536, packed = 65536;

inline bool read_inputs(U& singles, std::vector<Pair>& in) {
  if (std::fread(&singles, 4, 1, stdin) != 1 || singles == 0 || singles > 65536) return false;
  in.resize(singles + halves + packed);
  return std::fread(in.data(), sizeof(Pair), in.size(), stdin) == in.size() &&
         std::getc(stdin) == EOF && !std::ferror(stdin);
}

inline int write_outputs(const std::vector<Pair>& out) {
  return std::fwrite(out.data(), sizeof(Pair), out.size(), stdout) == out.size() &&
         std::fflush(stdout) == 0 ? 0 : 1;
}
#endif
