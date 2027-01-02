// The 128 cases of ../texture/capture.cu with tex1Dfetch, through CUDA's own function, with the public headers of an installed emulator. A line for each: its number, its name, the digest of
// its reads and those of three wrong reads (the next texel, the nearest texel for a place outside, fractions for whole numbers or whole numbers for fractions; - where there is no such other way), and
// how many reads are before the first texel and after the last.   replay words: the words of these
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
static Case next(Case c) {
  for (Query& q : c.queries) q.layer++;
  return c;
}
static Case nearest(Case c) {
  for (Query& q : c.queries) q.layer = q.layer < 0 ? 0 : q.layer >= c.w ? c.w - 1 : q.layer;
  return c;
}
static Case other_mode(Case c) { return c.read = !c.read, c.number = c.read, c; }

int main(int argc, char**) {
  for (int number = FETCH1D; number < kRandom; number += OPS) {
    const Case c = make_case(number);
    const std::vector<unsigned> words = words_of(c, number);
    int before = 0, after = 0;
    for (size_t i = 0; i < c.queries.size(); i++) {
      const int at = c.queries[i].layer;
      before += at < 0, after += at >= c.w;
      if (argc > 1 && (at < 0 || at >= c.w)) printf("%d %d %08x %08x %08x %08x\n", number, at, words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]);
    }
    if (argc > 1) continue;
    const std::vector<unsigned> following = words_of(next(c), number), edge = words_of(nearest(c), number);
    printf("%d %s", number, c.name);
    for (const auto* w : {&words, &following, &edge}) printf(" %016llx", digest(w->data(), w->size() * 4));
    if (c.kind != cudaChannelFormatKindFloat && c.bits < 32) {
      const std::vector<unsigned> mode = words_of(other_mode(c), number);
      printf(" %016llx", digest(mode.data(), mode.size() * 4));
    } else printf(" -");
    printf(" %d %d\n", before, after);
  }
  return 0;
}
