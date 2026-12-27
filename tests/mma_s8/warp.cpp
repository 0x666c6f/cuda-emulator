#include "mma_s8.h"
#include "api.h"
#include "ptx_traps.h"

#ifdef K03_SOURCE
using emu::mma_m16n8k32_s8s8;
#include "constants.inc"
#endif

struct Tile {
  uint32_t in[32][10];
  int out[32][4];
};

int main(int argc, char** argv) {
  emu::require_build();
  alignas(16) static uint8_t sm[4096];
  emu::shared_region(sm, sizeof sm);
  if (argc != 2) return 2;
  auto mode = [&](const char* key) { return !strcmp(argv[1], key); };
  if (mode("host")) emu::mma_s8(nullptr, nullptr, nullptr, nullptr);
  uint32_t n = 2;
  const bool data = mode("dot") || mode("paired") || mode("batch");
  if (data && (fread(&n, 4, 1, stdin) != 1 || !n || n % 2 || n > 4096)) return 3;
  std::vector<Tile> tiles(n);
  for (auto& tile : tiles)
    if (data && fread(tile.in, sizeof tile.in, 1, stdin) != 1) return 4;
  emu::run_grid(dim3(n / 2), dim3(64), 0, [&] {
    const unsigned tid = emu::B.cur->tid.x, lane = tid % 32;
    auto& tile = tiles[2 * emu::B.idx.x + tid / 32];
    const auto* x = tile.in[lane];
    auto* out = tile.out[lane];
    if (mode("batch")) {
#ifdef K03_SOURCE
      const uint32_t c0 = x[0], c1 = x[1], zl = x[2], zh = x[3];
      const uint2 b{x[4], x[5]};
#include "calls.inc"
      memcpy(out, d, sizeof d);
#else
      emu::stop("batch requires --sparkplug");
#endif
      return;
    }
    if (mode("partial") && lane == 31) return;
    if (mode("mixed") && lane == 31) {
      emu::shuffle<0>(0xffffffffu, 1, 1);
      return;
    }
    if (mode("unsigned")) asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32");
    if (mode("saturate")) asm volatile("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32");
    int buf[6] = {35, 0, 0, 0, 0, 71};
    memcpy(buf + 1, x + 6, 16);
    if (mode("paired")) {
      emu::mma_m16n8k32_s8s8(out, x, x[4], x[5], buf[1], buf[3]);
      return;
    }
    const auto* a = mode("offset") ? reinterpret_cast<const uint32_t*>(
        reinterpret_cast<const uint8_t*>(x) + 1) : x;
    emu::mma_s8(mode("null-d") ? nullptr : buf + 1, mode("null-a") ? nullptr : a,
                mode("null-b") ? nullptr : x + 4, mode("null-c") ? nullptr : buf + 1);
    if (buf[0] != 35 || buf[5] != 71) emu::stop("D overrun");
    memcpy(out, buf + 1, 16);
  });
  for (const auto& tile : tiles)
    if (fwrite(tile.out, sizeof tile.out, 1, stdout) != 1) return 5;
}
