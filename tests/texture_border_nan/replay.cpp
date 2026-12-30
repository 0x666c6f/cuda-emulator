// The cases of ../texture/capture.cu with a filter between texels, a border on some axis and no mipmap, through CUDA's own names, with the public headers of an installed emulator.
// A line for each case: its number, its name and the digest of its reads, then how many reads there are with NaN, and without it with an infinity, on an axis with a border, and how
// many are finite and take no border; then how many of the first two and of the last change with each of the controls in main.   replay words: the words of the first two.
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
static bool finite(float v) { return v - v == 0; }
// NaN and infinities on the axes with a border: nan, plus and minus stand for them
static Case other(Case c, float nan, float plus, float minus) {
  for (Query& q : c.queries) {
    float* const at[] = {&q.x, &q.y, &q.z};
    for (int a = 0; a < dimensions(c.op); a++)
      if (c.address[a] == cudaAddressModeBorder && !finite(*at[a])) *at[a] = *at[a] != *at[a] ? nan : *at[a] > 0 ? plus : minus;
  }
  return c;
}
enum { NOT_A_NUMBER, INFINITE, INSIDE, ELSEWHERE };
static int kind_of(const Case& c, const Query& q) {
  const float at[] = {q.x, q.y, q.z};
  const int size[] = {c.w, c.h, c.d};
  // tex1D reads at y = 0 of a plane, so that a border in y has half of the weight in each read
  int kind = c.op == T1D && c.address[1] == cudaAddressModeBorder ? ELSEWHERE : INSIDE;
  for (int a = 0; a < dimensions(c.op); a++) {
    const float v = c.normalized ? at[a] * (float)size[a] : at[a];
    const bool border = c.address[a] == cudaAddressModeBorder;
    if (border && v != v) return NOT_A_NUMBER;
    if (border && !finite(v)) kind = INFINITE;
    else if (kind == INSIDE && (!finite(v) || (border && !(v >= 0.5f && v <= (float)size[a] - 0.5f)))) kind = ELSEWHERE; // half a texel from the side the filter takes no border
  }
  return kind;
}

int main(int argc, char**) {
  for (int number = 0; number < kRandom; number++) {
    const int op = number % OPS;
    if (op == FETCH1D || op == GATHER || cubes(op)) continue; // without an address mode, or with texels of four places
    const Case c = make_case(number);
    bool border = false;
    for (int a = 0; a < dimensions(op); a++) border |= c.address[a] == cudaAddressModeBorder;
    if (!c.filter || !border || c.resource == cudaResourceTypeMipmappedArray) continue;
    const std::vector<unsigned> words = words_of(c, number);
    const float inf = from_bits(0x7F800000u), nan = from_bits(0x7FC00000u);
    // clamp for border, another color, NaN as 0, NaN as minus infinity, all as a place inside, and the infinities as 0
    const std::vector<unsigned> wrong[] = {words_of(clamped(c), number), words_of(other_border(c), number), words_of(other(c, 0, inf, -inf), number), words_of(other(c, -inf, inf, -inf), number),
                                           words_of(other(c, 0.5f, 0.5f, 0.5f), number), words_of(other(c, nan, 0, 0), number)};
    int reads[4] = {}, changed[6][4] = {};
    for (size_t i = 0; i < c.queries.size(); i++) {
      const Query& q = c.queries[i];
      const int kind = kind_of(c, q);
      reads[kind]++;
      for (int w = 0; w < 6; w++) changed[w][kind] += memcmp(&words[4 * i], &wrong[w][4 * i], 16) != 0;
      if (argc > 1 && kind < INSIDE) {
        unsigned at[3];
        memcpy(at, &q.x, sizeof at);
        printf("%d %zu", number, i);
        for (int a = 0; a < 3; a++) a < dimensions(op) ? printf(" %08x", at[a]) : printf(" -");
        printf(" %08x %08x %08x %08x\n", words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]);
      }
    }
    if (argc > 1) continue;
    printf("%d %s %016llx %d %d %d", number, c.name, digest(words.data(), words.size() * 4), reads[0], reads[1], reads[2]);
    for (const auto& w : changed) printf(" %d %d %d", w[0], w[1], w[2]);
    printf("\n");
  }
  return 0;
}
