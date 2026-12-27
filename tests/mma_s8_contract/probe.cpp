// SPDX-License-Identifier: Apache-2.0
#include "mma_s8.h"
#include "api.h"
#include "cuda_builtins.h"

struct Tile {
  uint32_t in[32][10];
  int out[32][4];
};
alignas(16) thread_local uint8_t shared[4096];

template <class T>
T number(const char* text) { return T(strtoll(text, nullptr, 10)); }

// One warp in which lane `odd` of the second warp does something else than the MMA, or passes a bad pointer.
static int refuse(const char* kind, int which, int offset) {
  auto is = [&](const char* k) { return !strcmp(kind, k); };
  alignas(8) static thread_local uint32_t words[64][16];
  if (is("host")) emu::mma_m16n8k32_s8s8((int*)words[0], words[0], 0, 0, 0, 0);
  emu::run_grid(dim3(1), dim3(64), 0, [&] {
    const int tid = int(threadIdx.x);
    uint32_t* w = words[tid];
    const bool odd = tid == 32 + which;
    if (odd && is("leave")) return;
    if (odd && is("barrier")) __syncthreads();
    if (odd && is("syncwarp")) __syncwarp();
    if (odd && is("fp16")) emu::mma_fp16((float*)w, w, w + 4);
    void* p[4] = {w + 10, w, w + 4, w + 6};
    if (is("pointer")) p[which] = (char*)p[which] + offset;
    if (is("wrapper")) emu::mma_m16n8k32_s8s8((int*)((char*)w + offset), w, 0, 0, 0, 0);
    emu::mma_s8((int*)p[0], (const uint32_t*)p[1], (const uint32_t*)p[2], (const int*)p[3]);
  });
  return 0;
}

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  if (argc != 5) return 2;
  if (!strcmp(argv[1], "refuse")) return refuse(argv[2], number<int>(argv[3]), number<int>(argv[4]));
  const bool wrapper = !strcmp(argv[1], "wrapper"), alias = !strcmp(argv[1], "alias");
  const uint32_t warps = number<uint32_t>(argv[2]);
  emu::B.rng = number<uint64_t>(argv[3]);
  const int place = number<int>(argv[4]);  // D's first word, counted from A's in the row A, B, C
  uint32_t n = 0;
  if (fread(&n, 4, 1, stdin) != 1 || !n || !warps || n % warps) return 3;
  std::vector<Tile> tiles(n);
  for (auto& tile : tiles)
    if (fread(tile.in, sizeof tile.in, 1, stdin) != 1) return 4;
  uint64_t trace = 1469598103934665603u;
  emu::run_grid(dim3(n / warps), dim3(warps * 32), 0, [&] {
    const uint32_t tid = threadIdx.x;
    trace = (trace ^ (blockIdx.x * 4096u + tid)) * 1099511628211u;
    Tile& tile = tiles[blockIdx.x * warps + tid / 32];
    const uint32_t* x = tile.in[tid % 32];
    int* out = tile.out[tid % 32];
    if (wrapper) return emu::mma_m16n8k32_s8s8(out, x, x[4], x[5], int(x[6]), int(x[8]));
    if (!alias) return emu::mma_s8(out, x, x + 4, (const int*)x + 6);
    uint32_t row[20], before[20];
    for (uint32_t i = 0; i < 20; i++) row[i] = 0xA5000000u + i;
    memcpy(row + 5, x, 40);
    memcpy(before, row, sizeof row);
    int* d = (int*)row + 5 + place;
    emu::mma_s8(d, row + 5, row + 9, (const int*)row + 11);
    memcpy(out, d, 16);
    for (int i = 0; i < 20; i++)
      if ((i < 5 + place || i >= 9 + place) && row[i] != before[i]) emu::stop("a word outside D changed");
  });
  for (const auto& tile : tiles)
    if (fwrite(tile.out, sizeof tile.out, 1, stdout) != 1) return 5;
  return fwrite(&trace, 8, 1, stdout) == 1 ? 0 : 5;
}
