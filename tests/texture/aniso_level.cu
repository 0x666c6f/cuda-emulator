// The level at which a GB10 makes the gradient reads that take several samples. This makes aniso_level.txt, a digest of 768 levels a line;
// the emulator has only some of these reads, and aniso_level.cpp replays the levels.   aniso_level [LINE]: also the levels of that line.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aniso_level.h"

static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
__global__ void read_levels(cudaTextureObject_t t, const Footprint* f, float* out, int form, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Footprint& q = f[i];
  const float2 dx = make_float2(q.dx[0], q.dx[1]), dy = make_float2(q.dy[0], q.dy[1]);
  const float4 dx4 = make_float4(q.dx[0], q.dx[1], q.dx[2], 0), dy4 = make_float4(q.dy[0], q.dy[1], q.dy[2], 0);
  switch (form) {
    case LINE: out[i] = tex1DGrad<float>(t, q.at[0], q.dx[0], q.dy[0]); break;
    case PLANE: out[i] = tex2DGrad<float>(t, q.at[0], q.at[1], dx, dy); break;
    case PLANES: out[i] = tex2DLayeredGrad<float>(t, q.at[0], q.at[1], i % 2, dx, dy); break;
    case FACES: out[i] = texCubemapGrad<float>(t, q.at[0], q.at[1], q.at[2], dx4, dy4); break;
    default: out[i] = texCubemapLayeredGrad<float>(t, q.at[0], q.at[1], q.at[2], i % 2, dx4, dy4);
  }
}
int main(int argc, char** argv) {
  const int only = argc > 1 ? atoi(argv[1]) : -1;
  int number = 0;
  Footprint* from = 0;
  float* out = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(Footprint)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kReads * sizeof(float)), "cudaMalloc");
  for (int shape = 0; shape < kShapeCount; shape++) {
    const Shape& s = kShapes[shape];
    const std::vector<Footprint> f = footprints(shape);
    ok(cudaMemcpy(from, f.data(), kReads * sizeof(Footprint), cudaMemcpyHostToDevice), "cudaMemcpy");
    const unsigned flags = (s.form == PLANES || s.form == CUBES ? cudaArrayLayered : 0) | (s.form == FACES || s.form == CUBES ? cudaArrayCubemap : 0);
    const cudaChannelFormatDesc c = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
    cudaResourceDesc r;
    memset(&r, 0, sizeof r);
    r.resType = cudaResourceTypeMipmappedArray;
    ok(cudaMallocMipmappedArray(&r.res.mipmap.mipmap, &c, make_cudaExtent(s.w, s.h, s.d), s.levels, flags), "cudaMallocMipmappedArray");
    for (int l = 0; l < s.levels; l++) {
      const size_t w = extent(s.w, l), h = extent(s.h, l), d = s.d ? s.d : 1;
      std::vector<float> flat(w * h * d, 256.0f * l);
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      ok(cudaGetMipmappedArrayLevel(&p.dstArray, r.res.mipmap.mipmap, l), "cudaGetMipmappedArrayLevel");
      p.srcPtr = make_cudaPitchedPtr(flat.data(), w * 4, w, h), p.extent = make_cudaExtent(w, h, d), p.kind = cudaMemcpyHostToDevice;
      ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
    }
    for (int way = 0; way < kWayCount; way++)
      for (int limit = 0; limit < kLimitCount; limit++) {
        cudaTextureDesc t;
        memset(&t, 0, sizeof t);
        for (int i = 0; i < 3; i++) t.addressMode[i] = cudaAddressModeClamp;
        t.normalizedCoords = 1, t.maxAnisotropy = kLimits[limit];
        t.filterMode = (cudaTextureFilterMode)kWays[way].texels, t.mipmapFilterMode = (cudaTextureFilterMode)kWays[way].between;
        t.disableTrilinearOptimization = kWays[way].plain, t.mipmapLevelBias = kWays[way].bias;
        t.minMipmapLevelClamp = kWays[way].low, t.maxMipmapLevelClamp = kWays[way].high;
        cudaTextureObject_t object = 0;
        ok(cudaCreateTextureObject(&object, &r, &t, 0), "cudaCreateTextureObject");
        read_levels<<<(kReads + 255) / 256, 256>>>(object, from, out, s.form, kReads);
        std::vector<float> levels(kReads);
        ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        ok(cudaMemcpy(levels.data(), out, kReads * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy");
        ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
        if (number == only)
          for (int i = 0; i < kReads; i++) printf("%d %.9g\n", i, levels[i]);
        printf("%d %s/%s/%u %016llx\n", number++, s.name, kWays[way].name, kLimits[limit], digest(levels));
      }
    ok(cudaFreeMipmappedArray(r.res.mipmap.mipmap), "cudaFreeMipmappedArray");
  }
  return 0;
}
