// objects.cu on the emulator, with the public headers of an installed one. Its lines, or those of a fault:
//   replay border: cuTexObjectGetTextureDesc writes the border color back, as the runtime does
//   replay destroy: cuTexObjectDestroy refuses 0 and objects that it does not know
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda.h>
#include "cuda_texture_objects.h" // the driver texture objects and arrays of the emulator; cuda.h includes it later (lane 6)
#include <cuda_runtime.h>

#include <string>

#include "cuda_builtins.h"
#include "cuda_emu.h"

static struct Region {
  alignas(64) char bytes[65536 + 4096];
  Region() { emu::shared_region(bytes, sizeof bytes); }
} region;
static std::string wrong;
template <class... A>
struct Launch {
  void (*kernel)(A...);
  int n;
  void operator()(A... a) const {
    emu::run_grid(dim3(1), dim3(uint32_t(n)), 0, [&] { kernel(a...); });
  }
};
template <class... A>
Launch<A...> launch(void (*kernel)(A...), int n) { return {kernel, n}; }
#define LAUNCH(call, n) launch(call, n)

static CUresult texture_desc(CUDA_TEXTURE_DESC* d, CUtexObject t) {
  const CUresult e = cuTexObjectGetTextureDesc(d, t);
  cudaTextureDesc r;
  if (wrong == "border" && e == CUDA_SUCCESS && cudaGetTextureObjectTextureDesc(&r, (cudaTextureObject_t)t) == cudaSuccess)
    for (int i = 0; i < 4; i++) d->borderColor[i] = r.borderColor[i];
  return e;
}
static CUresult destroy(CUtexObject t) {
  cudaResourceDesc r;
  if (wrong == "destroy" && cudaGetTextureObjectResourceDesc(&r, (cudaTextureObject_t)t) != cudaSuccess) return CUDA_ERROR_INVALID_VALUE;
  return cuTexObjectDestroy(t);
}
#define cuTexObjectGetTextureDesc texture_desc
#define cuTexObjectDestroy destroy
#define main fixture_main
#include "objects.cu"
#undef main

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return fixture_main();
}
