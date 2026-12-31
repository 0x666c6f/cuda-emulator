// steep.cu with the public headers of an installed emulator.
//   replay early: a level over 15 is 15 before the bias.   replay last: a level over the last one is the last one before the bias.   replay less: a level less.
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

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
#include <math.h>

#include <algorithm>
static std::string wrong;
/* The level is that of the longer derivative, 6 for a length of 1: shorter ones, in proportion, give the level at which it is cut. */
template <class Reads>
static void change(Reads& reads, cudaTextureDesc& t) {
  const float most = wrong == "early" ? 512.0f : wrong == "last" ? 1.0f : INFINITY;
  for (auto& r : reads) {
    const float longer = std::max(fabsf(r.dx), fabsf(r.dy));
    if (longer > most) r.dx *= most / longer, r.dy *= most / longer;
  }
  if (wrong == "less") t.mipmapLevelBias -= 1;
}
#define CHANGE(reads, t) change(reads, t)
#define main capture
#include "steep.cu"
#undef main

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return capture();
}
