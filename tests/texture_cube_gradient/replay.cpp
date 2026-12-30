// gradient.cu on the emulator, with the public headers of an installed one.
//   replay 1: as if no side were over 16,384.   replay size: the largest cubemap.   replay several N: with maxAnisotropy 2 on a side of N
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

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

static bool short_sides = false;
/* The derivatives count in fewer texels of the first level. */
#define CHANGE(reads, n)                                    \
  if (short_sides && n > 16384)                             \
    for (Read& q : reads)                                   \
      for (int i = 0; i < 3; i++) q.dx[i] *= 16384.0f / (float)n, q.dy[i] *= 16384.0f / (float)n;
#include "gradient.cu"

static cudaMipmappedArray_t cube(size_t n, int channels, cudaError_t* error) {
  const cudaChannelFormatDesc c = cudaCreateChannelDesc(8, channels > 1 ? 8 : 0, channels > 1 ? 8 : 0, channels > 1 ? 8 : 0, cudaChannelFormatKindUnsigned);
  cudaMipmappedArray_t m = 0;
  *error = cudaMallocMipmappedArray(&m, &c, make_cudaExtent(n, n, 6), 2, cudaArrayCubemap);
  return m;
}
int main(int argc, char** argv) {
  const std::string what = argc > 1 ? argv[1] : "";
  if (what == "size") { // no memory is used before it is written
    for (const size_t n : {32768, 32769}) {
      cudaError_t e;
      const cudaMipmappedArray_t m = cube(n, 1, &e);
      printf("%d\n", (int)e);
      if (m) ok(cudaFreeMipmappedArray(m), "cudaFreeMipmappedArray");
    }
    return 0;
  }
  if (what == "several") {
    cudaError_t e;
    cudaResourceDesc r = {};
    r.resType = cudaResourceTypeMipmappedArray, r.res.mipmap.mipmap = cube((size_t)atoi(argv[2]), 4, &e);
    ok(e, "cudaMallocMipmappedArray");
    cudaTextureDesc t = {};
    for (auto& mode : t.addressMode) mode = cudaAddressModeClamp;
    t.normalizedCoords = 1, t.readMode = cudaReadModeNormalizedFloat, t.maxAnisotropy = 2, t.maxMipmapLevelClamp = 9;
    cudaTextureObject_t o = 0;
    ok(cudaCreateTextureObject(&o, &r, &t, 0), "cudaCreateTextureObject");
    texCubemapGrad<float4>(o, 1, 0, 0, make_float4(0, 0.01f, 0, 0), make_float4(0, 0, 0.001f, 0));
    puts("read");
    return 0;
  }
  short_sides = what == "1";
  return gradients(0);
}
