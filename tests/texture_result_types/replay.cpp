// The 24 cases of ../texture/capture.cu that read a texel into each of the 29 types that tex2D can give, through CUDA's own function, with the public headers of an installed emulator. A line
// for each: its number, its name, the digest of the bytes of all types, and for four ways to make a type from the four words of the same texel the digest and a digit for each type, 1 if it
// differs: the low bits (which are right), the nearest number that the type has, the high bits, and the low bits of the next word.
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <string>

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
template <class F>
static std::vector<unsigned char> guarded(size_t bytes, int number, F read) {
  std::vector<unsigned> room((bytes + 3) / 4 + 2 * kGuard, kUntouched); // the bytes of the reads, between two guards
  read((unsigned char*)&room[kGuard]);
  for (size_t i = 0; i < kGuard; i++)
    if (room[i] != kUntouched || room[room.size() - 1 - i] != kUntouched) {
      printf("case %d writes beside its words\n", number);
      exit(5);
    }
  const unsigned char* const from = (const unsigned char*)&room[kGuard];
  return std::vector<unsigned char>(from, from + bytes);
}
enum Way { LOW, NEAREST, HIGH, NEXT, WAYS };
template <class T>
static T made(const unsigned* words, Way way) {
  typedef typename __nv_itex_trait<T>::element E;
  constexpr int count = __nv_itex_trait<T>::count;
  E e[count];
  for (int i = 0; i < count; i++) {
    unsigned w = words[way == NEXT ? (i + 1) % 4 : i];
    if (sizeof(E) < 4 && way == HIGH) w >>= 32 - 8 * sizeof(E);
    if (sizeof(E) < 4 && way == NEAREST)
      w = std::numeric_limits<E>::is_signed ? (unsigned)std::min(std::max((int)w, (int)std::numeric_limits<E>::min()), (int)std::numeric_limits<E>::max()) : std::min(w, (unsigned)std::numeric_limits<E>::max());
    memcpy(&e[i], &w, sizeof(E));
  }
  T v;
  static_assert(sizeof v == sizeof e, "elements side by side");
  memcpy((void*)&v, e, sizeof e);
  return v;
}

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "names") {
#define NAME(T) printf("%s %d\n", #T, (int)sizeof(T));
    TYPES(NAME)
#undef NAME
    return 0;
  }
  for (int number = 0; number < kCases; number++) {
    const Case c = make_case(number);
    if (!c.types) continue;
    Object o = make(c, number);
    ok(o.error, "cudaCreateTextureObject", number);
    const int n = (int)c.queries.size();
    const size_t bytes = (size_t)n * kTypeBytes;
    const Query* const q = c.queries.data();
    const std::vector<unsigned char> types = guarded(bytes, number, [&](unsigned char* out) { LAUNCH(read_types, n)(o.id, q, out, n); });
    const std::vector<unsigned char> whole = guarded(16 * (size_t)n, number, [&](unsigned char* out) { LAUNCH(read_all<uint4>, n)(o.id, q, (unsigned*)out, c.op, 0, n); });
    release(o, number);
    printf("%d %s %016llx", number, c.name, digest(types.data(), bytes));
    for (int way = 0; way < WAYS; way++) {
      std::vector<unsigned char> other(bytes);
      std::string shows;
      for (int i = 0; i < n; i++) {
        unsigned words[4];
        memcpy(words, &whole[16 * (size_t)i], 16);
        int at = 0, type = 0;
#define ONE(T)                                                                                            \
  {                                                                                                       \
    unsigned char* const to = &other[(size_t)i * kTypeBytes];                                             \
    const int begin = at;                                                                                 \
    at = put(to, at, made<T>(words, (Way)way));                                                           \
    if (!i) shows += '0';                                                                                 \
    if (memcmp(to + begin, &types[(size_t)i * kTypeBytes + begin], sizeof(T))) shows[type] = '1';          \
    type++;                                                                                               \
  }
        TYPES(ONE)
#undef ONE
      }
      printf(" %016llx %s", digest(other.data(), bytes), shows.c_str());
    }
    printf(" %d\n", n);
  }
  return 0;
}
