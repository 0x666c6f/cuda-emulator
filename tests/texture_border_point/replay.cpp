// The cases of ../texture/capture.cu without a filter whose texels have one or two channels and whose address mode is border on some axis, through CUDA's own names, with the
// public headers of an installed emulator and no more. A line for each case: its number, its name, the digest of its reads, those of two wrong textures (clamp for
// border, so that the texel at the edge shows, and the first two lanes of the border color swapped), and how many reads give the border, and in how many of these the swap shows.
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
static Case inverted(Case c) { // no texel keeps its value
  for (unsigned char& b : c.texels) b = (unsigned char)~b;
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
static Case swapped(Case c) { return std::swap(c.border[0], c.border[1]), c; }

int main() {
  for (int number = 0; number < kRandom; number++) {
    const int op = number % OPS, axes = dimensions(op);
    if (op == FETCH1D || op == GATHER || cubes(op)) continue; // without an address mode, or with texels of four places
    const Case c = make_case(number);
    bool border = false;
    for (int a = 0; a < axes; a++) border |= c.address[a] == cudaAddressModeBorder;
    if (c.channels > 2 || c.filter || !border) continue;
    const std::vector<unsigned> words = words_of(c, number), edge = words_of(clamped(c), number), swap = words_of(swapped(c), number);
    const std::vector<unsigned> texels = words_of(inverted(c), number), color = words_of(other_border(c), number);
    int bordered = 0, lanes = 0;
    for (size_t i = 0; i < words.size(); i += 4) {
      if (memcmp(&words[i], &texels[i], 16) || !memcmp(&words[i], &color[i], 16)) continue;
      bordered++, lanes += memcmp(&words[i], &swap[i], 16) != 0;
    }
    printf("%d %s", number, c.name);
    for (const auto* w : {&words, &edge, &swap}) printf(" %016llx", digest(w->data(), w->size() * 4));
    printf(" %d %d\n", bordered, lanes);
  }
  return 0;
}
