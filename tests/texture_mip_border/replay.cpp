// The cases of ../texture/capture.cu without a filter that have a border on some axis and more than one mipmap level, through CUDA's own names, with the public headers of an
// installed emulator and no more. A line for each case: its number, its name, the digest of its reads, those of three wrong textures (clamp for border, a level more, a level less),
// and how many reads give the border, and how many give a texel of a smaller level.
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
static Case other_border(Case c) { // no lane keeps its value, in no kind of texel: narrow integers have the last bits of the number
  for (float& b : c.border) {
    uint32_t old, now;
    const float v = b >= 1 ? 0.0f : 1.0f;
    memcpy(&old, &b, 4), memcpy(&now, &v, 4);
    b = from_bits(now | (~old & 0xFFu));
  }
  return c;
}
static Case clamped(Case c) {
  for (int& a : c.address) a = a == cudaAddressModeBorder ? cudaAddressModeClamp : a;
  return c;
}
static Case moved(Case c, float levels) { return c.bias += levels, c.low += levels, c.high += levels, c; } // the limits too: some cases have one level only

int main() {
  for (int number = 0; number < kRandom; number++) {
    const int op = number % OPS, axes = dimensions(op);
    if (op < L1D || cubes(op)) continue; // these name no level, or have no border
    const Case c = make_case(number);
    bool border = false;
    for (int a = 0; a < axes; a++) border |= c.address[a] == cudaAddressModeBorder;
    if (c.levels < 2 || c.filter || !border) continue;
    const size_t all = c.texels.size(), first = (size_t)c.w * (c.h ? c.h : 1) * (c.d ? c.d : 1) * c.channels * c.bits / 8;
    const std::vector<unsigned> words = words_of(c, number), edge = words_of(clamped(c), number), more = words_of(moved(c, 1), number), less = words_of(moved(c, -1), number);
    const std::vector<unsigned> color = words_of(other_border(c), number), larger = words_of(inverted(c, 0, first), number), smaller = words_of(inverted(c, first, all), number);
    int bordered = 0, below = 0;
    for (size_t i = 0; i < words.size(); i += 4) {
      const auto same = [&](const std::vector<unsigned>& w) { return !memcmp(&words[i], &w[i], 16); };
      bordered += !same(color) && same(larger) && same(smaller), below += same(color) && same(larger) && !same(smaller);
    }
    printf("%d %s", number, c.name);
    for (const auto* w : {&words, &edge, &more, &less}) printf(" %016llx", digest(w->data(), w->size() * 4));
    printf(" %d %d\n", bordered, below);
  }
  return 0;
}
