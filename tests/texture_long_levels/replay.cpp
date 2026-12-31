// ../texture/long_filter.cu, filtered reads of textures with long sides and of their smaller mipmap levels, with the public headers of an installed emulator.
//   replay coarse: places on smaller levels are cut to 21 digits after the point first.   replay point: no filter.   replay clamp: clamp for the other address modes.   replay less: a level less.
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
static std::string wrong;
static cudaError_t create(cudaTextureObject_t* object, const cudaResourceDesc* resource, const cudaTextureDesc* texture, const cudaResourceViewDesc* view) {
  cudaTextureDesc t = *texture;
  if (wrong == "point") t.filterMode = cudaFilterModePoint;
  for (auto& mode : t.addressMode) mode = wrong == "clamp" ? cudaAddressModeClamp : mode;
  return cudaCreateTextureObject(object, resource, &t, view);
}
static float place(float at, float level) { return wrong == "coarse" && level > 0 && fabsf(at) < 16 ? (float)ldexp(floor(ldexp((double)at, 21)), -21) : at; }
static float taken(float level) { return wrong == "less" && level > 0 ? level - 1 : level; }
template <class T>
__device__ T lod_of_line(cudaTextureObject_t t, float x, float level) { return tex1DLod<T>(t, place(x, level), taken(level)); }
template <class T>
__device__ T lod_of_plane(cudaTextureObject_t t, float x, float y, float level) { return tex2DLod<T>(t, place(x, level), place(y, level), taken(level)); }
template <class T>
__device__ T lod_of_volume(cudaTextureObject_t t, float x, float y, float z, float level) { return tex3DLod<T>(t, place(x, level), place(y, level), place(z, level), taken(level)); }
#define cudaCreateTextureObject create
#define tex1DLod lod_of_line
#define tex2DLod lod_of_plane
#define tex3DLod lod_of_volume
#define main capture
#include "../texture/long_filter.cu"
#undef main

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return capture(1, argv);
}
