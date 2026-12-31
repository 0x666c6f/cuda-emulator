// corners.cu with the public headers of an installed emulator.
//   replay inside: one texel of the smaller level away from the corner.   replay less, replay more: a level less, and a level more.   replay nearest: one level in place of two.
//   replay point: one texel in place of eight.   replay clamp: the texel at the edge for all address modes.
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
static std::string wrong;
template <class Reads>
static void change(Reads& reads, cudaTextureDesc& t, const float (*inward)[3]) {
  for (size_t i = 0; i < reads.size(); i++) {
    if (wrong == "inside") reads[i].x += inward[i][0], reads[i].y += inward[i][1], reads[i].z += inward[i][2];
    reads[i].w += wrong == "less" ? -1 : wrong == "more" ? 1 : 0;
  }
  if (wrong == "nearest") t.mipmapFilterMode = cudaFilterModePoint;
  if (wrong == "point") t.filterMode = cudaFilterModePoint;
  for (auto& mode : t.addressMode)
    if (wrong == "clamp") mode = cudaAddressModeClamp;
}
#define CHANGE(reads, t, inward) change(reads, t, inward)
#define main capture
#include "corners.cu"
#undef main

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return capture();
}
