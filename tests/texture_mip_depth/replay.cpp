// The volumes of ../texture/capture.cu that are read without a filter and clamp in depth, with two slices or more in the second mipmap level, through CUDA's own names, with the public headers
// of an installed emulator and no more. A line for each case: its number, its name, the digest of its reads, those of four wrong textures (border for clamp in depth, each slice of the smaller
// levels one place on, a level more, a level less), and how many reads of a slice of a smaller level, and none of the first, are before the first slice, after the last and between.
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
static Case inverted(Case c, size_t from, size_t to) { // no texel in this part keeps its value
  for (size_t i = from; i < to; i++) c.texels[i] = (unsigned char)~c.texels[i];
  return c;
}
static Case bordered(Case c) { return c.address[2] = cudaAddressModeBorder, c; }
static Case next_slice(Case c) { // in each smaller level a slice has the texels of the one after it, and the last those of the first
  size_t at = 0;
  for (int l = 0; l < c.levels; l++) {
    const size_t slice = (size_t)side(c.w, l) * side(c.h, l) * c.channels * c.bits / 8, end = at + slice * side(c.d, l);
    if (l) std::rotate(c.texels.begin() + at, c.texels.begin() + at + slice % (end - at), c.texels.begin() + end);
    at = end;
  }
  return c;
}
static Case moved(Case c, float levels) { return c.bias += levels, c.low += levels, c.high += levels, c; }

int main() {
  for (int number = 0; number < kRandom; number++) {
    const int op = number % OPS;
    if (op != L3D && op != G3D) continue;
    const Case c = make_case(number);
    if (c.levels < 2 || c.filter || c.address[2] != cudaAddressModeClamp || side(c.d, 1) < 2) continue; // with one slice left clamp, wrap and mirror are the same
    const size_t first = (size_t)c.w * c.h * c.d * c.channels * c.bits / 8;
    const std::vector<unsigned> words = words_of(c, number), border = words_of(bordered(c), number), slice = words_of(next_slice(c), number);
    const std::vector<unsigned> more = words_of(moved(c, 1), number), less = words_of(moved(c, -1), number), larger = words_of(inverted(c, 0, first), number);
    int before = 0, after = 0, between = 0;
    for (size_t i = 0; i < words.size(); i += 4) {
      const auto same = [&](const std::vector<unsigned>& w) { return !memcmp(&words[i], &w[i], 16); };
      if (!same(larger) || same(slice)) continue;
      const float z = c.queries[i / 4].z;
      before += z < 0, after += z >= 1, between += z >= 0 && z < 1;
    }
    printf("%d %s", number, c.name);
    for (const auto* w : {&words, &border, &slice, &more, &less}) printf(" %016llx", digest(w->data(), w->size() * 4));
    printf(" %d %d %d\n", before, after, between);
  }
  return 0;
}
