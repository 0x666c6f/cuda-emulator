// The cases of ../texture/capture.cu without a filter that have a border on some axis and more than one mipmap level, read by CUDA's functions that name a level or take derivatives, into all 17
// types of 8 and 16 bits, with the public headers of an installed emulator and no more. A line for each case: its number, its name, the digest of its words, whether each type has the low bits of
// these words; how many of the types show clamp for border, a level more, a level less, the nearest number and the high bits; and how many reads give the border where clamp gives a texel of a
// smaller level and none of the first, and how many give such a texel themselves.
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <type_traits>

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


#define SMALL(X) X(char) X(signed char) TYPES4(X, char) X(unsigned char) TYPES4(X, uchar) X(short) TYPES4(X, short) X(unsigned short) TYPES4(X, ushort)
constexpr int kSmallBytes = 0 SMALL(SIZE), kSmallTypes = 0
#define ONE(T) +1
    SMALL(ONE);
#undef ONE
__global__ void read_small(cudaTextureObject_t t, const Query* q, unsigned char* out, int op, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int at = i * kSmallBytes;
#define ONE(T) at = put(out, at, fetch<T>(op, t, q[i]));
  SMALL(ONE)
#undef ONE
}
/* All types of each read, one behind the other. */
static std::vector<unsigned char> small_of(const Case& c, int number) {
  Object o = make(c, number);
  ok(o.error, "cudaCreateTextureObject", number);
  const int n = (int)c.queries.size();
  std::vector<unsigned char> bytes((size_t)n * kSmallBytes);
  LAUNCH(read_small, n)(o.id, c.queries.data(), bytes.data(), c.op, n);
  release(o, number);
  return bytes;
}
/* The same from the words of the reads. */
enum Part { LOW, HIGH, NEAREST };
template <class T>
static int made(unsigned char* to, int at, const unsigned* words, Part part) {
  typedef typename __nv_itex_trait<T>::element E;
  constexpr int bits = 8 * sizeof(E);
  // Plain char is signed on x86-64 and unsigned on AArch64; the nearest number is taken as for signed char on both, so that the counts are the same.
  typedef typename std::conditional<std::is_same<E, char>::value, signed char, E>::type R;
  constexpr long long least = std::numeric_limits<R>::min(), most = std::numeric_limits<R>::max();
  for (int i = 0; i < (int)(sizeof(T) / sizeof(E)); i++) {
    unsigned w = words[i];
    if (part == HIGH) w >>= 32 - bits;
    if (part == NEAREST) w = (unsigned)std::min(std::max(least < 0 ? (long long)(int)w : (long long)w, least), most);
    for (int b = 0; b < bits; b += 8) to[at++] = (unsigned char)(w >> b);
  }
  return at;
}
static std::vector<unsigned char> small_from(const std::vector<unsigned>& words, Part part) {
  std::vector<unsigned char> bytes(words.size() / 4 * kSmallBytes);
  int at = 0;
  for (size_t i = 0; i < words.size(); i += 4) {
#define ONE(T) at = made<T>(bytes.data(), at, &words[i], part);
    SMALL(ONE)
#undef ONE
  }
  return bytes;
}
/* How many of the types have another value in some read. */
static int types_apart(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b) {
  int from = 0, types = 0;
#define ONE(T)                                                                                               \
  {                                                                                                          \
    bool apart = false;                                                                                      \
    for (size_t i = from; i < a.size(); i += kSmallBytes) apart |= memcmp(&a[i], &b[i], sizeof(T)) != 0;     \
    types += apart, from += (int)sizeof(T);                                                                  \
  }
  SMALL(ONE)
#undef ONE
  return types;
}

int main() {
  for (int number = 0; number < kRandom; number++) {
    const int op = number % OPS, axes = dimensions(op);
    if (op < L1D || cubes(op)) continue; // these name no level, or have no border
    const Case c = make_case(number);
    bool border = false;
    for (int a = 0; a < axes; a++) border |= c.address[a] == cudaAddressModeBorder;
    if (c.levels < 2 || c.filter || !border) continue;
    const size_t first = (size_t)c.w * (c.h ? c.h : 1) * (c.d ? c.d : 1) * c.channels * c.bits / 8;
    const std::vector<unsigned> words = words_of(c, number), color = words_of(other_border(c), number), edge = words_of(clamped(c), number);
    const std::vector<unsigned> larger = words_of(inverted(c, 0, first), number), edge_larger = words_of(clamped(inverted(c, 0, first)), number);
    const std::vector<unsigned char> small = small_of(c, number);
    int outside = 0, inside = 0;
    for (size_t i = 0; i < words.size(); i += 4) {
      const auto same = [&](const std::vector<unsigned>& a, const std::vector<unsigned>& b) { return !memcmp(&a[i], &b[i], 16); };
      if (!same(edge, edge_larger)) continue; // the first level has a share
      outside += !same(words, color) && !same(words, edge), inside += same(words, color) && same(words, larger) && same(words, edge);
    }
    printf("%d %s %016llx %d", number, c.name, digest(words.data(), words.size() * 4), small == small_from(words, LOW));
    for (const auto& other : {small_of(clamped(c), number), small_of(moved(c, 1), number), small_of(moved(c, -1), number), small_from(words, NEAREST), small_from(words, HIGH)}) printf(" %d", types_apart(small, other));
    printf(" %d %d\n", outside, inside);
  }
  return kSmallTypes == 17 ? 0 : 6;
}
