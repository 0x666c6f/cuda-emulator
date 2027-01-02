// The cases of ../texture/capture.cu that read cubemaps with a linear filter between mipmap levels, through CUDA's own names, with the public headers of an installed emulator and no more.
// A line for each case: its number, its name, the digest of its reads, those of four wrong textures (no filter between levels, each face with the texels of the next one, half a level
// more, half a level less), how many reads blend two levels, how many of these differ on the next face, how many blend faces as well, and how many take another face and should not.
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
static Case nearest(Case c) { return c.mip_filter = cudaFilterModePoint, c; }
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
  for (int number = 0; number < kRandom; number++) {
    const int op = number % OPS;
    if (op != LCUBE && op != LCUBEL && op != GCUBE && op != GCUBEL) continue;
    const Case c = make_case(number);
    if (c.levels < 2 || !c.mip_filter) continue;
    const std::vector<unsigned> words = words_of(c, number), point = words_of(nearest(c), number), next = words_of(turned(c), number);
    const std::vector<unsigned> more = words_of(moved(c, 0.5f), number), less = words_of(moved(c, -0.5f), number);
    const std::vector<unsigned> even = words_of(inverted(c, [](int l, int) { return l % 2 == 0; }), number), odd = words_of(inverted(c, [](int l, int) { return l % 2 == 1; }), number);
    std::vector<std::vector<unsigned>> alone; // for each face, with other texels in all others
    for (int k = 0; k < c.d; k++) alone.push_back(words_of(inverted(c, [k](int, int face) { return face != k; }), number));
    int blended = 0, apart = 0, across = 0, leaks = 0;
    for (size_t i = 0; i < words.size(); i += 4) {
      const auto same = [&](const std::vector<unsigned>& w) { return !memcmp(&words[i], &w[i], 16); };
      const bool other = !same(alone[face_of(c, c.queries[i / 4])]), may = c.filter && c.seamless; // only these go on over an edge
      leaks += other && !may;
      if (same(even) || same(odd)) continue; // two levels next to each other are one of each
      blended++, apart += !same(next), across += other;
    }
    printf("%d %s", number, c.name);
    for (const auto* w : {&words, &point, &next, &more, &less}) printf(" %016llx", digest(w->data(), w->size() * 4));
    printf(" %d %d %d %d\n", blended, apart, across, leaks);
  }
  return 0;
}
