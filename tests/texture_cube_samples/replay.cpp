// ../texture/aniso_mixed_cube.cu, several samples on cubemaps, with the public headers of an installed emulator.
//   replay one: one sample.   replay half: derivatives of half the size.   replay seam: seamless and not, the other way round.   replay face: the opposite face
// These read each third line only, and the digests of the others mean nothing.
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
static std::string wrong;
static int launches = 0;
#define LAUNCH(call, n) if (launches++ % 3 == 0 || wrong.empty()) launch(call, n)
static cudaError_t create(cudaTextureObject_t* object, const cudaResourceDesc* resource, const cudaTextureDesc* texture, const cudaResourceViewDesc* view) {
  cudaTextureDesc t = *texture;
  if (wrong == "one") t.maxAnisotropy = 1;
  if (wrong == "seam") t.seamlessCubemap = !t.seamlessCubemap;
  return cudaCreateTextureObject(object, resource, &t, view);
}
static float4 sized(float4 d) { return wrong == "half" ? make_float4(d.x / 2, d.y / 2, d.z / 2, 0) : d; }
template <class T>
__device__ T grad(cudaTextureObject_t t, float x, float y, float z, float4 dx, float4 dy) {
  const float turn = wrong == "face" ? -1 : 1;
  return texCubemapGrad<T>(t, turn * x, turn * y, turn * z, sized(dx), sized(dy));
}
template <class T>
__device__ T layered_grad(cudaTextureObject_t t, float x, float y, float z, int layer, float4 dx, float4 dy) {
  const float turn = wrong == "face" ? -1 : 1;
  return texCubemapLayeredGrad<T>(t, turn * x, turn * y, turn * z, layer, sized(dx), sized(dy));
}
#define cudaCreateTextureObject create
#define texCubemapGrad grad
#define texCubemapLayeredGrad layered_grad
#define main capture
#include "../texture/aniso_mixed_cube.cu"
#undef main

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return capture(1, argv);
}
