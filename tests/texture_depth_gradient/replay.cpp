// depth.cu with the public headers of an installed emulator.
//   replay width: the derivatives are along the width in place of the depth.   replay open: no limits of the level.   replay less, replay more: a level less, and a level more.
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
#include <algorithm>
static std::string wrong;
template <class Reads>
static void change(Reads& reads, cudaTextureDesc& t) {
  if (wrong == "width")
    for (auto& r : reads) std::swap(r.dx[0], r.dx[2]), std::swap(r.dy[0], r.dy[2]);
  if (wrong == "open") t.minMipmapLevelClamp = 0, t.maxMipmapLevelClamp = 99;
  t.mipmapLevelBias += wrong == "less" ? -1 : wrong == "more" ? 1 : 0;
}
#define CHANGE(reads, t) change(reads, t)
#define main capture
#include "depth.cu"
#undef main

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return capture();
}
