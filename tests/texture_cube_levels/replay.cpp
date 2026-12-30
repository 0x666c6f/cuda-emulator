// The cubemap derivatives of ../texture/capture.cu with several channels and mipmap levels, through texCubemapGrad and texCubemapLayeredGrad, with the public
// headers of an installed emulator and no more. A line for each case: its number, its name, the digest of its 384 reads, those of four wrong textures (a level
// more, a level less, x and y swapped, each face with the texels of the next one), how many reads take x and y that differ from smaller levels only, and how many
// reads of smaller levels only are at an edge or a corner of the cube and would differ on the next face.
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>
#include <math.h>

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

static std::vector<unsigned> words_of(const Case& c, int number) {
  Object o = make(c, number);
  ok(o.error, "cudaCreateTextureObject", number);
  const int n = (int)c.queries.size();
  std::vector<unsigned> words(4 * (size_t)n);
  if (c.number) LAUNCH(read_all<float4>, n)(o.id, c.queries.data(), words.data(), c.op, 0, n);
  else if (c.kind == cudaChannelFormatKindSigned) LAUNCH(read_all<int4>, n)(o.id, c.queries.data(), words.data(), c.op, 0, n);
  else LAUNCH(read_all<uint4>, n)(o.id, c.queries.data(), words.data(), c.op, 0, n);
  release(o, number);
  return words;
}
static size_t first_level(const Case& c) { return (size_t)c.w * c.h * c.d * c.channels * c.bits / 8; }
static Case inverted(Case c, size_t from, size_t to) { // no texel in this part keeps its value
  for (size_t i = from; i < to; i++) c.texels[i] = (unsigned char)~c.texels[i];
  return c;
}
static Case moved(Case c, float levels) { return c.bias += levels, c.low += levels, c.high += levels, c; } // the limits too: some cases have one level only
static Case swapped(Case c) {
  const size_t channel = c.bits / 8;
  for (size_t i = 0; i < c.texels.size(); i += channel * c.channels)
    for (size_t b = 0; b < channel; b++) std::swap(c.texels[i + b], c.texels[i + channel + b]);
  return c;
}
static Case turned(Case c) { // the faces of each cube one further
  const std::vector<unsigned char> from = c.texels;
  size_t at = 0;
  for (int l = 0; l < c.levels; l++) {
    const size_t face = (size_t)side(c.w, l) * side(c.h, l) * c.channels * c.bits / 8;
    for (int f = 0; f < c.d; f++, at += face) memcpy(&c.texels[at], &from[at + face * (f % 6 == 5 ? 0 : 1) - face * (f % 6 == 5 ? 5 : 0)], face);
  }
  return c;
}
/* On two faces or three: the largest two parts of the direction are alike. */
static bool on_edge(const Query& q) {
  const float x = fabsf(q.x), y = fabsf(q.y), z = fabsf(q.z), most = fmaxf(x, fmaxf(y, z));
  return most > 0 && (x == most) + (y == most) + (z == most) > 1;
}

int main() {
  for (int number = 0; number < kRandom; number++) {
    if (number % OPS != GCUBE && number % OPS != GCUBEL) continue;
    const Case c = make_case(number);
    if (c.channels < 2 || c.levels < 2) continue;
    const std::vector<unsigned> words = words_of(c, number);
    const std::vector<unsigned> face = words_of(turned(c), number);
    printf("%d %s", number, c.name);
    for (const auto& w : {words, words_of(moved(c, 1), number), words_of(moved(c, -1), number), words_of(swapped(c), number), face}) printf(" %016llx", digest(w.data(), w.size() * 4));
    const std::vector<unsigned> other_first = words_of(inverted(c, 0, first_level(c)), number), other_rest = words_of(inverted(c, first_level(c), c.texels.size()), number);
    int count = 0, edge = 0;
    for (size_t i = 0; i < words.size(); i += 4) {
      if (memcmp(&words[i], &other_first[i], 16) || !memcmp(&words[i], &other_rest[i], 16)) continue;
      count += words[i] != words[i + 1], edge += on_edge(c.queries[i / 4]) && memcmp(&words[i], &face[i], 16);
    }
    printf(" %d %d\n", count, edge);
  }
  return 0;
}
