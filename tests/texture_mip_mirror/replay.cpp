// The cases of ../texture/capture.cu without a filter that mirror on some axis with two texels or more in the second mipmap level, in shares of a side, through CUDA's own names, with the public
// headers of an installed emulator and no more. A line for each case: its number, its name, the digest of its reads, those of four wrong textures (wrap for mirror, clamp for mirror, a level
// more, a level less), how many reads give a texel of a smaller level that wrap would not, and how many of these are at the very edge: 1 or 3 sides from the start, or 1 before it.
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
static Case inverted(Case c, size_t from, size_t to) { // no texel in this part keeps its value
  for (size_t i = from; i < to; i++) c.texels[i] = (unsigned char)~c.texels[i];
  return c;
}
static Case instead(Case c, cudaTextureAddressMode mode) {
  for (int& a : c.address) a = a == cudaAddressModeMirror ? mode : a;
  return c;
}
static Case moved(Case c, float levels) { return c.bias += levels, c.low += levels, c.high += levels, c; } // the limits too: some cases have one level only

int main() {
  for (int number = 0; number < kRandom; number++) {
    const int op = number % OPS, axes = dimensions(op);
    if (op < L1D || cubes(op)) continue; // these name no level, or do not mirror
    const Case c = make_case(number);
    const int sides[3] = {c.w, c.h, c.d};
    bool mirror = false; // with one texel left all modes but border are the same
    for (int a = 0; a < axes; a++) mirror |= c.address[a] == cudaAddressModeMirror && side(sides[a], 1) > 1;
    if (c.levels < 2 || c.filter || !c.normalized || !mirror) continue;
    const size_t all = c.texels.size(), first = (size_t)c.w * (c.h ? c.h : 1) * (c.d ? c.d : 1) * c.channels * c.bits / 8;
    const std::vector<unsigned> words = words_of(c, number), wrap = words_of(instead(c, cudaAddressModeWrap), number), clamp = words_of(instead(c, cudaAddressModeClamp), number);
    const std::vector<unsigned> more = words_of(moved(c, 1), number), less = words_of(moved(c, -1), number);
    const std::vector<unsigned> larger = words_of(inverted(c, 0, first), number), smaller = words_of(inverted(c, first, all), number);
    int mirrored = 0, edge = 0;
    for (size_t i = 0; i < words.size(); i += 4) {
      const auto same = [&](const std::vector<unsigned>& w) { return !memcmp(&words[i], &w[i], 16); };
      if (same(wrap) || !same(larger) || same(smaller)) continue;
      const Query& q = c.queries[i / 4];
      const float at[3] = {q.x, q.y, q.z};
      bool whole = false;
      for (int a = 0; a < axes; a++) whole |= c.address[a] == cudaAddressModeMirror && (at[a] == 1 || at[a] == 3 || at[a] == -1); // the last texel, where wrap has the first
      mirrored++, edge += whole;
    }
    printf("%d %s", number, c.name);
    for (const auto* w : {&words, &wrap, &clamp, &more, &less}) printf(" %016llx", digest(w->data(), w->size() * 4));
    printf(" %d %d\n", mirrored, edge);
  }
  return 0;
}
