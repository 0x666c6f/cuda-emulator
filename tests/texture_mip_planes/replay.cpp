// The cases of ../texture/capture.cu that read two layers of planes or more with a linear filter between texels and none between mipmap levels, through CUDA's own names, with the public headers
// of an installed emulator and no more. A line for each case: its number, its name, the digest of its reads, those of four wrong textures or reads (no filter, the next layer, a level more, a
// level less), how many reads of a smaller level blend texels, how many of these differ on the next layer, how many take the first or last row of their layer, and how many reads change with
// the texels of other layers than their own.
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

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
template <class F>
static Case inverted(Case c, F which) { // no texel keeps its value in the rows that `which` names by level, layer and row
  size_t at = 0;
  for (int l = 0; l < c.levels; l++) {
    const size_t row = (size_t)side(c.w, l) * c.channels * c.bits / 8;
    for (int layer = 0; layer < c.d; layer++)
      for (int y = 0; y < side(c.h, l); y++, at += row)
        for (size_t i = 0; which(l, layer, y) && i < row; i++) c.texels[at + i] = (unsigned char)~c.texels[at + i];
  }
  return c;
}
static Case without_filter(Case c) { return c.filter = cudaFilterModePoint, c; }
static Case next_layer(Case c) {
  for (Query& q : c.queries) q.layer++;
  return c;
}
static Case moved(Case c, float levels) { return c.bias += levels, c.low += levels, c.high += levels, c; } // the limits too

int main() {
  for (int number = 0; number < kRandom; number++) {
    const int op = number % OPS;
    if (op != L2DL && op != G2DL) continue;
    const Case c = make_case(number);
    if (c.levels < 2 || c.d < 2 || !c.filter || c.mip_filter) continue; // with a filter between levels: ../texture_layer_blend
    const std::vector<unsigned> words = words_of(c, number), point = words_of(without_filter(c), number), layer = words_of(next_layer(c), number);
    const std::vector<unsigned> more = words_of(moved(c, 1), number), less = words_of(moved(c, -1), number);
    const std::vector<unsigned> larger = words_of(inverted(c, [](int l, int, int) { return l == 0; }), number);
    const std::vector<unsigned> outer = words_of(inverted(c, [&c](int l, int, int y) { return l && (y == 0 || y == side(c.h, l) - 1); }), number);
    std::vector<std::vector<unsigned>> alone; // for each layer, with other texels in all others
    for (int k = 0; k < c.d; k++) alone.push_back(words_of(inverted(c, [k](int, int layer, int) { return layer != k; }), number));
    int blended = 0, apart = 0, rows = 0, leaks = 0;
    for (size_t i = 0; i < words.size(); i += 4) {
      const auto same = [&](const std::vector<unsigned>& w) { return !memcmp(&words[i], &w[i], 16); };
      const unsigned asked = (unsigned)c.queries[i / 4].layer; // without a sign, and at most the last
      leaks += !same(alone[asked < (unsigned)c.d ? asked : c.d - 1]);
      if (!same(larger) || same(point)) continue;
      blended++, apart += !same(layer), rows += !same(outer);
    }
    printf("%d %s", number, c.name);
    for (const auto* w : {&words, &point, &layer, &more, &less}) printf(" %016llx", digest(w->data(), w->size() * 4));
    printf(" %d %d %d %d\n", blended, apart, rows, leaks);
  }
  return 0;
}
