// The cases of ../texture/capture.cu with a volume of several mipmap levels, of which the smaller ones have one slice, and a filter between texels, through CUDA's own functions, with the public
// headers of an installed emulator. A line for each: its number, its name, the digests of all words, of those of a smaller level alone that take the first or last row or column, and of those that
// take none of these; of all words with four wrong textures (no filter, a level more, a level less, another address mode in y); and how many reads there are of the first two kinds, and how many change
// with the other address mode.
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include <algorithm>

#include "cuda_emu.h"
#include "cuda_builtins.h"

static struct Region {
  alignas(64) char bytes[65536 + 4096];
  Region() { emu::shared_region(bytes, sizeof bytes); }
} region;

template <class... A>
struct Launch {
  void (*kernel)(A...);
  int n;
  void operator()(A... a) const {
    emu::run_grid(dim3(uint32_t(n + 255) / 256), dim3(256), 0, [&] { kernel(a...); });
  }
};
template <class... A>
Launch<A...> launch(void (*kernel)(A...), int n) { return {kernel, n}; }
#define LAUNCH(call, n) launch(call, n)
#define main main_of_the_whole_test // its textures and kernels are used here, and not its program
#include "../texture/capture.cu"
#undef main

constexpr size_t kGuard = 1024; // as many words as a block of threads could write
constexpr unsigned kUntouched = 0xC5A6937Eu;
static std::vector<unsigned> words_of(const Case& c, int number) {
  Object o = make(c, number);
  ok(o.error, "cudaCreateTextureObject", number);
  const int n = (int)c.queries.size();
  std::vector<unsigned> room(4 * (size_t)n + 2 * kGuard, kUntouched); // the words of the reads, between two guards
  unsigned* const out = &room[kGuard];
  if (c.number) LAUNCH(read_all<float4>, n)(o.id, c.queries.data(), out, c.op, c.sparse, n);
  else if (c.kind == cudaChannelFormatKindSigned) LAUNCH(read_all<int4>, n)(o.id, c.queries.data(), out, c.op, c.sparse, n);
  else LAUNCH(read_all<uint4>, n)(o.id, c.queries.data(), out, c.op, c.sparse, n);
  release(o, number);
  for (size_t i = 0; i < kGuard; i++)
    if (room[i] != kUntouched || room[room.size() - 1 - i] != kUntouched) {
      printf("case %d writes beside its words\n", number);
      exit(5);
    }
  return std::vector<unsigned>(out, out + 4 * (size_t)n);
}
static Case moved(Case c, float levels) { return c.bias += levels, c.low += levels, c.high += levels, c; }
static Case without_filter(Case c) { return c.filter = cudaFilterModePoint, c; }
static Case other_mode(Case c) { return c.address[1] = c.address[1] == cudaAddressModeClamp ? cudaAddressModeWrap : cudaAddressModeClamp, c; }
/* No texel of the first level keeps its value, or none at the ends in x and y of the smaller levels, where a side has more than one. */
static Case inverted(Case c, bool first) {
  size_t at = 0;
  const size_t texel = c.channels * c.bits / 8;
  for (int l = 0; l < c.levels; l++) {
    const int w = side(c.w, l), h = side(c.h, l), d = side(c.d, l);
    for (int i = 0; i < w * h * d; i++, at += texel) {
      const int x = i % w, y = i / w % h;
      const bool end = (w > 1 && (x == 0 || x == w - 1)) || (h > 1 && (y == 0 || y == h - 1));
      for (size_t b = 0; (first ? !l : l && end) && b < texel; b++) c.texels[at + b] = (unsigned char)~c.texels[at + b];
    }
  }
  return c;
}

int main() {
  for (int number = 0; number < kRandom; number++) {
    if (number % OPS != L3D && number % OPS != G3D) continue;
    const Case c = make_case(number);
    if (c.levels < 2 || !c.filter || side(c.d, 1) > 1) continue; // with more slices: ../texture_mip_slices
    const std::vector<unsigned> words = words_of(c, number), larger = words_of(inverted(c, true), number), ends = words_of(inverted(c, false), number), mode = words_of(other_mode(c), number);
    const std::vector<unsigned> point = words_of(without_filter(c), number), more = words_of(moved(c, 1), number), less = words_of(moved(c, -1), number);
    std::vector<unsigned> parts[2]; // at an end, and inside
    int changed = 0;
    for (size_t i = 0; i < words.size(); i += 4) {
      const auto same = [&](const std::vector<unsigned>& w) { return !memcmp(&words[i], &w[i], 16); };
      changed += !same(mode);
      if (!same(larger)) continue;
      std::vector<unsigned>& part = parts[same(ends)];
      part.insert(part.end(), &words[i], &words[i] + 4);
    }
    printf("%d %s", number, c.name);
    const std::vector<unsigned>* const all[] = {&words, &parts[0], &parts[1], &point, &more, &less, &mode};
    for (const auto* w : all) printf(" %016llx", digest(w->data(), w->size() * 4));
    printf(" %zu %zu %d\n", parts[0].size() / 4, parts[1].size() / 4, changed);
  }
  return 0;
}
