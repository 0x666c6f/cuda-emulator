// The cases of ../texture/capture.cu that read two layers or more with a linear filter between mipmap levels, through CUDA's own names, with the public headers of an installed emulator
// and no more. A line for each case: its number, its name, the digest of its reads, those of four wrong textures or reads (no filter between levels, the next layer, half a level
// more, half a level less), how many reads blend two levels, how many of these differ on the next layer, and how many reads change with the texels of other layers than their own.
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
/* The layers of the array that a read has: six for a cubemap. */
static int faces(const Case& c) { return cubes(c.op) ? 6 : 1; }
/* No texel of the levels and layers for which `which` holds keeps its value. */
template <class F>
static Case inverted(Case c, F which) {
  size_t at = 0;
  for (int l = 0; l < c.levels; l++) {
    const size_t size = (size_t)side(c.w, l) * side(c.h, l) * c.channels * c.bits / 8;
    for (int layer = 0; layer < c.d; layer++, at += size)
      for (size_t i = 0; which(l, layer / faces(c)) && i < size; i++) c.texels[at + i] = (unsigned char)~c.texels[at + i];
  }
  return c;
}
static Case nearest(Case c) { return c.mip_filter = cudaFilterModePoint, c; }
static Case next_layer(Case c) {
  for (Query& q : c.queries) q.layer++;
  return c;
}
static Case moved(Case c, float levels) { return c.bias += levels, c.low += levels, c.high += levels, c; } // the limits too: some cases have one level only

int main() {
  for (int number = 0; number < kRandom; number++) {
    const int op = number % OPS;
    if (op != L1DL && op != L2DL && op != G1DL && op != G2DL && op != LCUBEL) continue; // the layers of cubemaps with derivatives are in another test
    const Case c = make_case(number);
    const int count = c.d / faces(c);
    if (c.levels < 2 || count < 2 || !c.mip_filter) continue;
    const std::vector<unsigned> words = words_of(c, number), point = words_of(nearest(c), number), layer = words_of(next_layer(c), number);
    const std::vector<unsigned> more = words_of(moved(c, 0.5f), number), less = words_of(moved(c, -0.5f), number);
    const std::vector<unsigned> even = words_of(inverted(c, [](int l, int) { return l % 2 == 0; }), number), odd = words_of(inverted(c, [](int l, int) { return l % 2 == 1; }), number);
    std::vector<std::vector<unsigned>> alone; // for each layer, with other texels in all others
    for (int k = 0; k < count; k++) alone.push_back(words_of(inverted(c, [k](int, int layer) { return layer != k; }), number));
    int blended = 0, apart = 0, leaks = 0;
    for (size_t i = 0; i < words.size(); i += 4) {
      const auto same = [&](const std::vector<unsigned>& w) { return !memcmp(&words[i], &w[i], 16); };
      const unsigned asked = (unsigned)c.queries[i / 4].layer; // without a sign, and at most the last
      leaks += !same(alone[asked < (unsigned)count ? asked : count - 1]);
      if (same(even) || same(odd)) continue; // two levels next to each other are one of each
      blended++, apart += !same(layer);
    }
    printf("%d %s", number, c.name);
    for (const auto* w : {&words, &point, &layer, &more, &less}) printf(" %016llx", digest(w->data(), w->size() * 4));
    printf(" %d %d %d\n", blended, apart, leaks);
  }
  return 0;
}
