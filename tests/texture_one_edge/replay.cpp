// edge.cu with the public headers of an installed emulator.
//   replay axis: the address mode of that side is on the next one.   replay place: the place on that side is on the next one.   replay clamp: the texel at the edge for all address modes.
//   replay less, replay more: a level less, and a level more.
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include <algorithm>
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
static void change(Reads& reads, cudaTextureDesc& t, int axis) {
  const int next = (axis + 1) % 3;
  if (wrong == "axis") std::swap(t.addressMode[axis], t.addressMode[next]);
  for (auto& r : reads) {
    float* at[] = {&r.x, &r.y, &r.z};
    if (wrong == "place") std::swap(*at[axis], *at[next]);
    r.w += wrong == "less" ? -1 : wrong == "more" ? 1 : 0;
  }
  for (auto& mode : t.addressMode)
    if (wrong == "clamp") mode = cudaAddressModeClamp;
}
#define CHANGE(reads, t, axis) change(reads, t, axis)
#define main capture
#include "edge.cu"
#undef main

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return capture();
}
