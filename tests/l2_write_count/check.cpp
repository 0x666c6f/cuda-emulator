// SPDX-License-Identifier: Apache-2.0
// Synthetic stores only. No kernel, adapter, or changes to grid traversal.
#define SPARKPLUG_EMU_ENABLE_SYNCTHREADS_OR
#include "api.h"
#include "cuda_builtins.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
constexpr unsigned rows = 72, width = 800, words = rows * width;
constexpr unsigned dst = 11 * 6 + 5;
constexpr uint32_t guard = 0xa53cc35a;
uint8_t shared[33792 + 4096];

struct Buffer {
  uint32_t left = guard;
  uint32_t data[words] = {};
  uint32_t right = guard;
  bool intact() const { return left == guard && right == guard; }
};
Buffer y, counts;

[[noreturn]] void refuse(const char* reason) {
  fprintf(stderr, "refused: %s\n", reason);
  exit(2);
}

void put(size_t byte, uint32_t bits) {
  if (byte % sizeof(uint32_t)) refuse("unaligned word");
  if (byte >= sizeof y.data) refuse("outside output");
  const size_t i = byte / sizeof(uint32_t);
  if (counts.data[i] == UINT32_MAX) refuse("count overflow");
  ++counts.data[i];
  y.data[i] = bits;
}

enum class Mode { clean, warp, repeat, omit, balanced };

void block(Mode mode, bool flipped, unsigned seed) {
  // Flip logical row labels to let the routed write hide a stray zero.
  const unsigned q = flipped ? rows - 1 - blockIdx.x : blockIdx.x;
  const unsigned base = 256 * blockIdx.y, tid = threadIdx.x;
  const bool routed = q == dst && tid == 0;
  const bool any = mode == Mode::warp ? __ballot_sync(0xffffffffu, routed) != 0
                                      : __syncthreads_or(routed) != 0;
  if (!any && tid < 256 && base + tid < width)
    put(4 * (q * width + base + tid), 0);

  if (q != 0 || tid >= 256) return;
  const unsigned col = base + 8 * (tid & 31u) + (tid >> 5);
  if (col >= width) return;
  const uint32_t bits = col == 767 ? 0x3f800000u : col == 768 ? 0x40000000u : col == 799 ? 0xc1380000u : 0;
  const size_t byte = 4 * (dst * width + col);

  // The omitted zero already has its expected value. Two faults cancel in a total count.
  const unsigned extra = 769 + seed % 29;
  if ((mode == Mode::omit && col == 799) || (mode == Mode::balanced && col == extra + 1)) return;
  put(byte, bits);
  if ((mode == Mode::repeat && col == 799) || (mode == Mode::balanced && col == extra)) put(byte, bits);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) refuse("arguments");
  if (strcmp(argv[2], "normal") && strcmp(argv[2], "flipped")) refuse("layout");
  const bool flipped = !strcmp(argv[2], "flipped");
  if (strcmp(argv[3], "17") && strcmp(argv[3], "103")) refuse("seed");
  const unsigned seed = !strcmp(argv[3], "17") ? 17 : 103;
  const char* name = argv[1];
  if (!strcmp(name, "unaligned")) put(1, 0);
  if (!strcmp(name, "past")) put(sizeof y.data, 0);
  if (!strcmp(name, "huge")) put(SIZE_MAX - 3, 0);
  if (!strcmp(name, "overflow")) {
    counts.data[0] = UINT32_MAX;
    put(0, 0);
  }
  Mode mode;
  if (!strcmp(name, "clean")) mode = Mode::clean;
  else if (!strcmp(name, "warp")) mode = Mode::warp;
  else if (!strcmp(name, "repeat")) mode = Mode::repeat;
  else if (!strcmp(name, "omit")) mode = Mode::omit;
  else if (!strcmp(name, "balanced")) mode = Mode::balanced;
  else refuse("mode");

  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  emu::B.rng = seed;
  emu::run_grid({rows, 4}, 512, 33792, [=] { block(mode, flipped, seed); });
  if (!y.intact() || !counts.intact()) refuse("guard");
  if (fwrite(y.data, sizeof y.data, 1, stdout) != 1 ||
      fwrite(counts.data, sizeof counts.data, 1, stdout) != 1 || fflush(stdout)) return 3;
  for (uint32_t count : counts.data)
    if (count != 1) return 1;
  return 0;
}
