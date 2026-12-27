// SPDX-License-Identifier: Apache-2.0
// The tiles of check.py from stdin, one warp each: the raw results to stdout.
#include <int_mma.h>

#include <vector>

namespace {
template <unsigned Bits>
int instruction(const char* mode, uint32_t tiles) {
  std::vector<uint32_t> in((size_t)tiles * 32u * 6u), out((size_t)tiles * 32u * 4u);
  if (fread(in.data(), 4u, in.size(), stdin) != in.size()) return 3;
  if (!strcmp(mode, "host")) k03_int_mma::mma<Bits>((int*)out.data(), 0, 0, 0, 0, 0, 0);
  alignas(16) static uint8_t shared[4096];
  emu::shared_region(shared, sizeof shared);
  emu::run_grid(dim3(tiles), dim3(32), 0, [&] {
    const uint32_t lane = emu::B.cur->tid.x, at = emu::B.idx.x * 32u + lane;
    if (lane == 31u && !strcmp(mode, "partial")) return;
    if (lane == 31u && !strcmp(mode, "mixed")) {
      emu::shuffle<0>(0xFFFFFFFFu, 1u, 1);
      return;
    }
    const uint32_t* w = &in[at * 6u];
    int d[4];
    if (lane == 31u && !strcmp(mode, "other")) k03_int_mma::mma<12u - Bits>(d, w[0], w[1], w[2], w[3], w[4], w[5]);
    else k03_int_mma::mma<Bits>(d, w[0], w[1], w[2], w[3], w[4], w[5]);
    memcpy(&out[at * 4u], d, sizeof d);
  });
  return fwrite(out.data(), 4u, out.size(), stdout) == out.size() ? 0 : 5;
}
} // namespace

int main(int argc, char** argv) {
  if (argc == 4 && !strcmp(argv[2], "u4s4")) return instruction<4>(argv[1], atoi(argv[3]));
  if (argc == 4 && !strcmp(argv[2], "u8s8")) return instruction<8>(argv[1], atoi(argv[3]));
  return 2;
}
