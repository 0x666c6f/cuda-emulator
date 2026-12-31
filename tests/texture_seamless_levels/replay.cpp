// The cases of ../texture/capture.cu that read smaller mipmap levels of seamless cubemaps with a filter between texels and are in no other installed test, through CUDA's own functions, with the
// public headers of an installed emulator. A line for each: its number, its name, the digests of all words and of the reads that go to each of the six faces (with ! after it if the first wrong
// texture does not change them), and of all words with four wrong textures (each face with the texels of the next, no seamless filter, a level more, a level less); then how many reads take a smaller
// level alone, and how many of these also take texels of another face.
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
/* No texel of the levels and faces for which `which` holds keeps its value. Faces count through all cubemaps of an array. */
template <class F>
static Case inverted(Case c, F which) {
  size_t at = 0;
  for (int l = 0; l < c.levels; l++) {
    const size_t size = (size_t)side(c.w, l) * side(c.h, l) * c.channels * c.bits / 8;
    for (int face = 0; face < c.d; face++, at += size)
      for (size_t i = 0; which(l, face) && i < size; i++) c.texels[at + i] = (unsigned char)~c.texels[at + i];
  }
  return c;
}
static Case turned(Case c) { // the faces of each cubemap one further
  const std::vector<unsigned char> from = c.texels;
  size_t at = 0;
  for (int l = 0; l < c.levels; l++) {
    const size_t size = (size_t)side(c.w, l) * side(c.h, l) * c.channels * c.bits / 8, level = at;
    for (int face = 0; face < c.d; face++, at += size) memcpy(&c.texels[at], &from[level + size * (face / 6 * 6 + (face + 1) % 6)], size);
  }
  return c;
}
static Case apart(Case c) { return c.seamless = 0, c; }
static Case moved(Case c, float levels) { return c.bias += levels, c.low += levels, c.high += levels, c; } // the limits too: some cases have one level only
/* The face that a direction goes to: that of its largest part, and of z before y before x if two are alike. A NaN is less than all, and a subnormal is 0. The
 * direction is divided by its largest part, so an infinite part becomes a NaN, and all others 0. */
static int face_of(const Case& c, const Query& q) {
  float v[3] = {q.x, q.y, q.z}, size[3];
  if (isinf(v[0]) || isinf(v[1]) || isinf(v[2]))
    for (float& part : v) part = isinf(part) || part != part ? NAN : 0.0f;
  for (int i = 0; i < 3; i++) size[i] = v[i] != v[i] ? -1 : fabsf(v[i]) < 0x1p-126f ? 0 : fabsf(v[i]);
  const int axis = size[2] >= size[0] && size[2] >= size[1] ? 2 : size[1] >= size[0] ? 1 : 0;
  const unsigned cube = !layers(c.op) ? 0 : (unsigned)q.layer < (unsigned)c.d / 6 ? (unsigned)q.layer : c.d / 6 - 1; // without a sign, and at most the last
  return (int)cube * 6 + axis * 2 + (size[axis] > 0 && v[axis] < 0);
}

int main() {
  for (int number = 0; number < kCases; number++) {
    const int op = number % OPS;
    if (number < kRandom && (!cubes(op) || op == CUBE || op == CUBEL)) continue; // these two name no level
    const Case c = make_case(number);
    if (!c.seamless || !c.filter || c.levels < 2) continue;
    const bool fine = number >= kRandom, gradient = c.op == GCUBE || c.op == GCUBEL;
    if (!fine && gradient && c.channels > 1) continue; // ../texture_cube_levels
    if (!fine && c.mip_filter) continue; // ../texture_face_blend
    const int n = (int)c.queries.size(), count = c.d;
    const std::vector<unsigned> words = words_of(c, number), face = words_of(turned(c), number), closed = words_of(apart(c), number);
    const std::vector<unsigned> more = words_of(moved(c, 1), number), less = words_of(moved(c, -1), number), larger = words_of(inverted(c, [](int l, int) { return l == 0; }), number);
    std::vector<int> own(n), inside(n, 1);
    for (int i = 0; i < n; i++) own[i] = face_of(c, c.queries[i]);
    for (int f = 0; f < count; f++) { // no texel of the other faces keeps its value
      const std::vector<unsigned> others = words_of(inverted(c, [&](int, int at) { return at != f; }), number);
      for (int i = 0; i < n; i++)
        if (own[i] == f) inside[i] = !memcmp(&words[4 * i], &others[4 * i], 16);
    }
    printf("%d %s %016llx", number, c.name, digest(words.data(), words.size() * 4));
    for (int f = 0; f < 6; f++) {
      std::vector<unsigned> part, next;
      for (int i = 0; i < n; i++)
        if (own[i] % 6 == f) part.insert(part.end(), &words[4 * i], &words[4 * i] + 4), next.insert(next.end(), &face[4 * i], &face[4 * i] + 4);
      printf(" %016llx%s", digest(part.data(), part.size() * 4), part == next ? "!" : "");
    }
    for (const auto* w : {&face, &closed, &more, &less}) printf(" %016llx", digest(w->data(), w->size() * 4));
    int smaller = 0, over = 0;
    for (int i = 0; i < n; i++)
      if (!memcmp(&words[4 * i], &larger[4 * i], 16)) smaller++, over += !inside[i];
    printf(" %d %d\n", smaller, over);
  }
  return 0;
}
