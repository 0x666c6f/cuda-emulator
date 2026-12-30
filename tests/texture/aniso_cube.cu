// texCubemapGrad and texCubemapLayeredGrad with several samples on a GB10. This makes aniso_cube.txt, a digest of 512 reads a line. The
// emulator makes it too, and aniso_cube.cpp replays it with faults.   aniso_cube [LINE]: the numbers of that line too.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aniso_samples.h"
#include "aniso_blend.h"
#include "aniso_cube.h"

#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif

static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
__global__ void read_all(cudaTextureObject_t t, const CubeRead* reads, float4* out, int layered, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const CubeRead& q = reads[i];
  const float4 dx = make_float4(q.dx[0], q.dx[1], q.dx[2], 0), dy = make_float4(q.dy[0], q.dy[1], q.dy[2], 0);
  out[i] = layered ? texCubemapLayeredGrad<float4>(t, q.at[0], q.at[1], q.at[2], q.layer, dx, dy) : texCubemapGrad<float4>(t, q.at[0], q.at[1], q.at[2], dx, dy);
}
int main(int argc, char** argv) {
  const int only = argc > 1 ? atoi(argv[1]) : -1;
  int number = 0;
  CubeRead* from = 0;
  float4* out = 0;
  ok(cudaMalloc((void**)&from, kCubeReads * sizeof(CubeRead)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kCubeReads * sizeof(float4)), "cudaMalloc");
  for (int format = 0; format < FORMATS; format++)
    for (int shape = 0; shape < kCubeCount; shape++) {
      const CubeShape& s = kCubes[shape];
      const std::vector<CubeRead> r = cube_reads(shape);
      ok(cudaMemcpy(from, r.data(), kCubeReads * sizeof(CubeRead), cudaMemcpyHostToDevice), "cudaMemcpy");
      const int width = bits_of(format), size = width / 8, depth = 6 * (s.layers ? s.layers : 1);
      const bool floating = is_float(format), sign = format == SNORM8 || format == SNORM16;
      const cudaChannelFormatDesc c = cudaCreateChannelDesc(width, width, width, width, floating ? cudaChannelFormatKindFloat : sign ? cudaChannelFormatKindSigned : cudaChannelFormatKindUnsigned);
      cudaMipmappedArray_t mipmap;
      ok(cudaMallocMipmappedArray(&mipmap, &c, make_cudaExtent(s.side, s.side, depth), s.levels, cudaArrayCubemap | (s.layers ? cudaArrayLayered : 0)), "cudaMallocMipmappedArray");
      for (int l = 0; l < s.levels; l++) {
        const size_t n = extent(s.side, l);
        std::vector<unsigned char> texels(n * n * depth * 4 * size);
        for (size_t i = 0; i < n * n * depth * 4; i++) {
          const size_t p = i / 4;
          const unsigned v = raw_texel(format, l, (int)(p % n), (int)(p / n % n), (int)(p / n / n), (int)(i % 4));
          memcpy(&texels[i * size], &v, size);
        }
        cudaMemcpy3DParms p;
        memset(&p, 0, sizeof p);
        ok(cudaGetMipmappedArrayLevel(&p.dstArray, mipmap, l), "cudaGetMipmappedArrayLevel");
        p.srcPtr = make_cudaPitchedPtr(texels.data(), n * 4 * size, n, n), p.extent = make_cudaExtent(n, n, depth), p.kind = cudaMemcpyHostToDevice;
        ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
      }
      for (int way = 0; way < kCubeWays; way++)
        for (const unsigned limit : kCubeLimits) {
          cudaResourceDesc of;
          memset(&of, 0, sizeof of);
          of.resType = cudaResourceTypeMipmappedArray, of.res.mipmap.mipmap = mipmap;
          cudaTextureDesc d;
          memset(&d, 0, sizeof d);
          for (int i = 0; i < 3; i++) d.addressMode[i] = cudaAddressModeClamp;
          d.normalizedCoords = 1, d.maxAnisotropy = limit, d.maxMipmapLevelClamp = 99, d.sRGB = is_srgb(format), d.seamlessCubemap = way >> 2;
          d.readMode = floating ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
          d.filterMode = way & 1 ? cudaFilterModeLinear : cudaFilterModePoint, d.mipmapFilterMode = way & 2 ? cudaFilterModeLinear : cudaFilterModePoint;
          cudaTextureObject_t object = 0;
          ok(cudaCreateTextureObject(&object, &of, &d, 0), "cudaCreateTextureObject");
          LAUNCH(read_all, kCubeReads)(object, from, out, s.layers, kCubeReads);
          ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
          ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
          std::vector<float> values(kCubeReads * 4);
          ok(cudaMemcpy(values.data(), out, values.size() * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy");
          if (number == only)
            for (size_t i = 0; i < values.size(); i++) {
              unsigned u;
              memcpy(&u, &values[i], 4);
              printf("%08x%c", u, i % 4 == 3 ? '\n' : ' ');
            }
          printf("%d %s/%s/%s/%s/%s/%u %016llx\n", number++, kFormats[format], s.name, way & 1 ? "linear" : "point", way & 2 ? "linear" : "point", way & 4 ? "seamless" : "apart", limit, digest(values));
        }
      ok(cudaFreeMipmappedArray(mipmap), "cudaFreeMipmappedArray");
    }
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return 0;
}
