// The cases of ../texture/capture.cu with texCubemapLod and texCubemapLayeredLod that no other installed test has, through CUDA's own functions, with the public headers of an installed emulator.
// A line for each: its number, its name, the digests of its words and of those that go wrong (each face with the texels of the next one, each cubemap with those of the next one, the first
// cubemap for a layer that is not there, no seamless filter, a level more, a level less; - where the case has no such thing), a digit for each face of 1 if the first of these shows in its
// reads, else 0, or - without a read, how many reads there are, and how many name a layer that is not there.
//   replay CASE: the words of that case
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
/* Each face with the texels of the face that `from` names, on all levels. */
template <class F>
static Case moved(Case c, F from) {
  const std::vector<unsigned char> old = c.texels;
  size_t at = 0;
  for (int l = 0; l < c.levels; l++) {
    const size_t size = (size_t)side(c.w, l) * side(c.h, l) * c.channels * c.bits / 8, level = at;
    for (int face = 0; face < c.d; face++, at += size) memcpy(&c.texels[at], &old[level + size * from(face)], size);
  }
  return c;
}
static Case turned(const Case& c) { return moved(c, [](int face) { return face / 6 * 6 + (face + 1) % 6; }); }
static Case next_cube(const Case& c) { return moved(c, [&](int face) { return (face + 6) % c.d; }); }
static Case first(Case c) {
  for (Query& q : c.queries) q.layer = (unsigned)q.layer < (unsigned)c.d / 6 ? q.layer : 0;
  return c;
}
static Case levels(Case c, float more) { return c.bias += more, c; }
static Case apart(Case c) { return c.seamless = 0, c; }
/* The face that a direction goes to: that of its largest part, and of z before y before x if two are alike. A NaN is less than all, and a subnormal is 0. The
 * direction is divided by its largest part, so an infinite part becomes a NaN, and all others 0. */
static int face_of(const Query& q) {
  float v[3] = {q.x, q.y, q.z}, size[3];
  if (isinf(v[0]) || isinf(v[1]) || isinf(v[2]))
    for (float& part : v) part = isinf(part) || part != part ? NAN : 0.0f;
  for (int i = 0; i < 3; i++) size[i] = v[i] != v[i] ? -1 : fabsf(v[i]) < 0x1p-126f ? 0 : fabsf(v[i]);
  const int axis = size[2] >= size[0] && size[2] >= size[1] ? 2 : size[1] >= size[0] ? 1 : 0;
  return axis * 2 + (size[axis] > 0 && v[axis] < 0);
}

int main(int argc, char** argv) {
  if (argc > 1) {
    const std::vector<unsigned> w = words_of(make_case(atoi(argv[1])), atoi(argv[1]));
    for (size_t i = 0; i < w.size(); i += 4) printf("%d %08x %08x %08x %08x\n", (int)(i / 4), w[i], w[i + 1], w[i + 2], w[i + 3]);
    return 0;
  }
  for (int number = 0; number < kRandom; number++) {
    if (number % OPS != LCUBE && number % OPS != LCUBEL) continue;
    const Case c = make_case(number);
    if (c.levels > 1 && (c.mip_filter || (c.seamless && c.filter))) continue; // ../texture_face_blend and ../texture_seamless_levels
    const int n = (int)c.queries.size(), cubes = c.d / 6;
    const std::vector<unsigned> words = words_of(c, number), face = words_of(turned(c), number);
    printf("%d %s %016llx %016llx", number, c.name, digest(words.data(), words.size() * 4), digest(face.data(), face.size() * 4));
    for (int which = 0; which < 5; which++) {
      if (which > 2 ? c.levels < 2 : which == 2 ? !c.seamless || !c.filter : cubes < 2) {
        printf(" -");
        continue;
      }
      const std::vector<unsigned> other = words_of(which > 2 ? levels(c, which == 3 ? 1 : -1) : which == 2 ? apart(c) : which ? first(c) : next_cube(c), number);
      printf(" %016llx", digest(other.data(), other.size() * 4));
    }
    char shows[] = "------";
    int outside = 0;
    for (int i = 0; i < n; i++) {
      char& s = shows[face_of(c.queries[i])];
      if (s != '1') s = memcmp(&words[4 * i], &face[4 * i], 16) ? '1' : '0';
      outside += layers(c.op) && (unsigned)c.queries[i].layer >= (unsigned)cubes;
    }
    printf(" %s %d %d\n", shows, n, outside);
  }
  return 0;
}
