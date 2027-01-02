// border.cu with the public headers of an installed emulator.
//   replay zero: a color of 0.   replay nearest, replay high: outside, types of 8 and 16 bits have the nearest number that they have,
//   or the high bits, and not the low bits of the word.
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
#include <string.h>

#include <vector>
static std::string wrong;
static void change(cudaTextureDesc& t) {
  if (wrong == "zero") memset(t.borderColor, 0, sizeof t.borderColor);
}
static void taken(const std::vector<unsigned>& words, std::vector<unsigned char>& bytes);
#define CHANGE(t) change(t)
#define TAKEN(words, bytes) taken(words, bytes)
#define main capture
#include "border.cu"
#undef main

template <class T>
static T made(const unsigned* words) {
  typedef typename __nv_itex_trait<T>::element E;
  constexpr int count = __nv_itex_trait<T>::count;
  E e[count];
  for (int i = 0; i < count; i++) {
    unsigned w = words[i];
    if (sizeof(E) < 4 && wrong == "high") w >>= 32 - 8 * sizeof(E);
    if (sizeof(E) < 4 && wrong == "nearest")
      w = std::numeric_limits<E>::is_signed ? (unsigned)std::min(std::max((int)w, (int)std::numeric_limits<E>::min()), (int)std::numeric_limits<E>::max()) : std::min(w, (unsigned)std::numeric_limits<E>::max());
    memcpy(&e[i], &w, sizeof(E));
  }
  T v;
  static_assert(sizeof v == sizeof e, "elements side by side");
  memcpy((void*)&v, e, sizeof e);
  return v;
}
static void taken(const std::vector<unsigned>& words, std::vector<unsigned char>& bytes) {
  if (wrong != "nearest" && wrong != "high") return;
  for (int i = 0; i < kOutside; i++) {
    int at = i * kTypeBytes;
#define ONE(T) at = put(bytes.data(), at, made<T>(&words[4 * i]));
    TYPES(ONE)
#undef ONE
  }
}

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return capture();
}
