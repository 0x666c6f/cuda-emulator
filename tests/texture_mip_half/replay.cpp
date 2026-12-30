// The resource views of ../texture/views.cu, which read each mipmapped array at levels in steps of one half, through CUDA's own names, with the public headers of an installed emulator and no more.
// replay: the lines of views.cu. In those of reads at a half that have no filter there is more, before the last two words: a digest with the level before each half in its place, one with the level
// after it, how many reads are at a half, and in how many of them the level before gives other words, for 0.5, 1.5 and the others.
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "cuda_emu.h"
#include "cuda_builtins.h"
#include "../texture/fetch.cuh"

static struct Region {
  alignas(64) char bytes[65536 + 4096];
  Region() { emu::shared_region(bytes, sizeof bytes); }
} region;

using Kernel = void (*)(cudaTextureObject_t, const Query*, unsigned*, int, int, int);
constexpr size_t kGuard = 1024; // as many words as a block of threads could write
constexpr unsigned kUntouched = 0xC5A6937Eu;
static std::vector<unsigned> words_of(Kernel kernel, cudaTextureObject_t t, const std::vector<Query>& q, int op) {
  const int n = (int)q.size();
  std::vector<unsigned> room(4 * (size_t)n + 2 * kGuard, kUntouched); // the words of the reads, between two guards
  emu::run_grid(dim3(uint32_t(n + 255) / 256), dim3(256), 0, [&] { kernel(t, q.data(), &room[kGuard], op, 0, n); });
  for (size_t i = 0; i < kGuard; i++)
    if (room[i] != kUntouched || room[room.size() - 1 - i] != kUntouched) printf("writes beside its words\n"), exit(5);
  return std::vector<unsigned>(room.begin() + kGuard, room.end() - kGuard);
}
static unsigned long long digest_of(const std::vector<unsigned>& words) {
  unsigned long long h = 0xCBF29CE484222325ull;
  for (const unsigned w : words)
    for (int b = 0; b < 32; b += 8) h = (h ^ (w >> b & 255u)) * 0x100000001B3ull;
  return h;
}
struct Launch {
  Kernel kernel;
  void operator()(cudaTextureObject_t t, const Query* from, unsigned* out, int op, int, int n) const {
    const std::vector<Query> asked(from, from + n);
    const std::vector<unsigned> words = words_of(kernel, t, asked, op);
    memcpy(out, words.data(), words.size() * 4);
    cudaTextureDesc d;
    if (cudaGetTextureObjectTextureDesc(&d, t)) exit(4);
    std::vector<Query> before = asked, after = asked;
    int halves = 0, shows[3] = {};
    for (int i = 0; i < n; i++)
      if (asked[i].level != floorf(asked[i].level)) before[i].level -= 0.5f, after[i].level += 0.5f, halves++;
    if (!halves || d.filterMode != cudaFilterModePoint || d.mipmapFilterMode != cudaFilterModePoint) return;
    const std::vector<unsigned> low = words_of(kernel, t, before, op), high = words_of(kernel, t, after, op);
    for (int i = 0; i < n; i++)
      if (memcmp(&low[4 * i], &words[4 * i], 16)) shows[asked[i].level < 1 ? 0 : asked[i].level < 2 ? 1 : 2]++;
    printf("%016llx %016llx %d %d %d %d ", digest_of(low), digest_of(high), halves, shows[0], shows[1], shows[2]);
  }
};
#define LAUNCH(call, n) Launch{call}
#include "../texture/views.cu"
