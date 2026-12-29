// What a GB10 makes of the texels of a gradient read with several samples, for texels of any value. This makes aniso_blend.txt, and with
// ANISO_DIAGONAL, at any angle, aniso_blend_diagonal.txt: a digest of 512 reads a line. The emulator has these reads in planes; aniso_blend.cpp
// replays all of them, also with faults.   aniso_blend [LINE]: the numbers of that line too.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aniso_samples.h"
#include "aniso_blend.h"

#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
constexpr bool kEmulator = false;
#else
constexpr bool kEmulator = true; // emulator.cpp has LAUNCH
#endif

static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
__global__ void read_all(cudaTextureObject_t t, const Read* reads, float4* out, int form, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Read& q = reads[i];
  const float2 dx = make_float2(q.dx[0], q.dx[1]), dy = make_float2(q.dy[0], q.dy[1]);
  out[i] = form == LINE ? tex1DGrad<float4>(t, q.at[0], q.dx[0], q.dy[0]) : form == PLANE ? tex2DGrad<float4>(t, q.at[0], q.at[1], dx, dy) : tex2DLayeredGrad<float4>(t, q.at[0], q.at[1], i % 2, dx, dy);
}
int main(int argc, char** argv) {
  const int only = argc > 1 ? atoi(argv[1]) : -1;
  int number = 0;
  Read* from = 0;
  float4* out = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(Read)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kReads * sizeof(float4)), "cudaMalloc");
  for (int format = 0; format < FORMATS; format++)
    for (int shape = 0; shape < kShapeCount; shape++) {
      const Shape& s = kShapes[shape];
      if (kEmulator && s.form == LINE) { // tex1DGrad with several samples is not there
        for (int line = 0; line < kWayCount * (int)(sizeof kBlendLimits / sizeof *kBlendLimits); line++) printf("%d %s/%s left_out\n", number++, kFormats[format], s.name);
        continue;
      }
      const std::vector<Read> r = reads(shape);
      ok(cudaMemcpy(from, r.data(), kReads * sizeof(Read), cudaMemcpyHostToDevice), "cudaMemcpy");
      const int width = bits_of(format), size = width / 8;
      const bool floating = is_float(format), sign = format == SNORM8 || format == SNORM16;
      const cudaChannelFormatDesc c = cudaCreateChannelDesc(width, width, width, width, floating ? cudaChannelFormatKindFloat : sign ? cudaChannelFormatKindSigned : cudaChannelFormatKindUnsigned);
      cudaMipmappedArray_t mipmap;
      ok(cudaMallocMipmappedArray(&mipmap, &c, make_cudaExtent(s.w, s.h, s.d), s.levels, s.d ? cudaArrayLayered : 0), "cudaMallocMipmappedArray");
      for (int l = 0; l < s.levels; l++) {
        const size_t w = extent(s.w, l), h = extent(s.h, l), d = s.d ? s.d : 1;
        std::vector<unsigned char> texels(w * h * d * 4 * size);
        for (size_t i = 0; i < w * h * d * 4; i++) {
          const size_t p = i / 4;
          const unsigned v = raw_texel(format, l, (int)(p % w), (int)(p / w % h), (int)(p / w / h), (int)(i % 4));
          memcpy(&texels[i * size], &v, size);
        }
        cudaMemcpy3DParms p;
        memset(&p, 0, sizeof p);
        ok(cudaGetMipmappedArrayLevel(&p.dstArray, mipmap, l), "cudaGetMipmappedArrayLevel");
        p.srcPtr = make_cudaPitchedPtr(texels.data(), w * 4 * size, w, h), p.extent = make_cudaExtent(w, h, d), p.kind = cudaMemcpyHostToDevice;
        ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
      }
      for (int way = 0; way < kWayCount; way++)
        for (const unsigned limit : kBlendLimits) {
          cudaResourceDesc of;
          memset(&of, 0, sizeof of);
          of.resType = cudaResourceTypeMipmappedArray, of.res.mipmap.mipmap = mipmap;
          cudaTextureDesc d;
          memset(&d, 0, sizeof d);
          const Address* const in = kWays[way / 2].in;
#ifdef ANISO_EDGES
          for (int i = 0; i < 2; i++) d.addressMode[i] = in[i] == MIRROR ? cudaAddressModeMirror : cudaAddressModeBorder;
          for (int i = 0; i < 4; i++) d.borderColor[i] = kBorderColor[i];
#else
          for (int i = 0; i < 2; i++) d.addressMode[i] = in[i] == WRAP ? cudaAddressModeWrap : cudaAddressModeClamp;
#endif
          d.normalizedCoords = 1, d.maxAnisotropy = limit, d.maxMipmapLevelClamp = 99, d.sRGB = is_srgb(format);
          d.readMode = floating ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
          d.filterMode = way & 1 ? cudaFilterModeLinear : cudaFilterModePoint, d.mipmapFilterMode = kBetween ? cudaFilterModeLinear : cudaFilterModePoint;
          cudaTextureObject_t object = 0;
          ok(cudaCreateTextureObject(&object, &of, &d, 0), "cudaCreateTextureObject");
          LAUNCH(read_all, kReads)(object, from, out, s.form, kReads);
          ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
          ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
          std::vector<float> values(kReads * 4);
          ok(cudaMemcpy(values.data(), out, values.size() * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy");
          if (number == only)
            for (size_t i = 0; i < values.size(); i++) {
              unsigned u;
              memcpy(&u, &values[i], 4);
              printf("%08x%c", u, i % 4 == 3 ? '\n' : ' ');
            }
          printf("%d %s/%s/%s/%s/%u %016llx\n", number++, kFormats[format], s.name, way & 1 ? "linear" : "point", kWays[way / 2].name, limit, digest(values));
        }
      ok(cudaFreeMipmappedArray(mipmap), "cudaFreeMipmappedArray");
    }
  return 0;
}
