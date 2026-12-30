// Reads with a linear filter from textures at the longest side that a GB10 takes, just below it, and what the calls answer one texel over it. This makes
// limit_filter.txt.   limit_filter [LINE] [--case SHAPE/SIZE] [--words FILE]: the numbers of that line of reads too.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "limit_filter.h"
using namespace limit_filter;
#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif

__global__ void read_all(cudaTextureObject_t t, const Read* reads, float2* out, int kind, int axis, bool normalized, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Read& r = reads[i];
  const float a = normalized ? (r.a + 0.5f) / 2 : r.a + 0.5f, b = normalized ? (r.b + 0.5f) / 2 : r.b + 0.5f;
  const float x = axis == 0 ? r.at : a, y = axis == 1 ? r.at : axis == 0 ? a : b, z = axis == 2 ? r.at : b;
  switch (kind) {
    case LINE: out[i] = tex1D<float2>(t, r.at); break;
    case LINES: out[i] = tex1DLayered<float2>(t, r.at, r.b); break;
    case LEVELS: out[i] = tex2DLod<float2>(t, x, y, 0); break;
    case VOLUME: out[i] = tex3D<float2>(t, x, y, z); break;
    default: out[i] = tex2D<float2>(t, x, y);
  }
}
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
int main(int argc, char** argv) {
  const Options options(argc, argv);
  const int only = options.plain ? atoi(argv[1]) : -1;
  int line = 0;
  Read* from = 0;
  float2* out = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(Read)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kReads * sizeof(float2)), "cudaMalloc");
  const cudaChannelFormatDesc c = cudaCreateChannelDesc<float2>();
  for (const Shape& s : kShapes)
    for (const int below : kBelow) {
      const int n = s.most - below;
      if (options.skips(s, n)) continue;
      int e[3] = {2, s.kind == LINE || s.kind == LINES ? 0 : 2, s.kind == LINES || s.kind == VOLUME ? 2 : 0};
      e[s.axis] = n;
      const cudaExtent extent = make_cudaExtent(e[0], e[1], e[2]);
      cudaResourceDesc r;
      memset(&r, 0, sizeof r);
      cudaArray_t array = 0;
      cudaMipmappedArray_t mipmap = 0;
      void* memory = 0;
      size_t pitch = 0;
      cudaError_t made;
      if (s.kind == LEVELS) made = cudaMallocMipmappedArray(&mipmap, &c, extent, 2, 0), r.resType = cudaResourceTypeMipmappedArray, r.res.mipmap.mipmap = mipmap;
      else if (s.kind == PITCH) {
        made = cudaMallocPitch(&memory, &pitch, sizeof(float2) * e[0], e[1]), r.resType = cudaResourceTypePitch2D;
        r.res.pitch2D.devPtr = memory, r.res.pitch2D.desc = c, r.res.pitch2D.width = e[0], r.res.pitch2D.height = e[1], r.res.pitch2D.pitchInBytes = pitch;
      } else made = cudaMalloc3DArray(&array, &c, extent, s.kind == LINES ? cudaArrayLayered : 0), r.resType = cudaResourceTypeArray, r.res.array.array = array;
      printf("%d make %s/%d error-%d\n", line++, s.name, n, (int)made);
      if (made != cudaSuccess) continue;
      cudaTextureDesc t;
      memset(&t, 0, sizeof t);
      t.filterMode = cudaFilterModeLinear, t.readMode = cudaReadModeElementType, t.normalizedCoords = 1;
      cudaTextureObject_t object = 0;
      const cudaError_t bound = cudaCreateTextureObject(&object, &r, &t, 0);
      printf("%d bind %s/%d error-%d\n", line++, s.name, n, (int)bound);
      if (bound == cudaSuccess) {
        ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
        const int w = e[0], h = e[1] ? e[1] : 1, d = e[2] ? e[2] : 1;
        std::vector<Two> texels((size_t)w * h * d);
        for (int z = 0; z < d; z++)
          for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
              const int at[3] = {x, y, z};
              texels[((size_t)z * h + y) * w + x] = texel(at[s.axis], s.axis == 0 ? y : x, s.axis == 2 ? y : z);
            }
        cudaMemcpy3DParms m;
        memset(&m, 0, sizeof m);
        m.srcPtr = make_cudaPitchedPtr(texels.data(), w * sizeof(Two), w, h), m.extent = make_cudaExtent(w, h, d), m.kind = cudaMemcpyHostToDevice, m.dstArray = array;
        if (memory) m.dstPtr = make_cudaPitchedPtr(memory, pitch, w, h), m.extent.width *= sizeof(Two);
        if (mipmap) ok(cudaGetMipmappedArrayLevel(&m.dstArray, mipmap, 0), "cudaGetMipmappedArrayLevel");
        ok(cudaMemcpy3D(&m), "cudaMemcpy3D");
        for (const Way& way : kWays) {
          if (mipmap && !way.normalized) continue; // CUDA wants normalized coordinates for a mipmap
          t.normalizedCoords = way.normalized;
          for (int i = 0; i < 3; i++) t.addressMode[i] = i == s.axis ? (cudaTextureAddressMode)way.mode : cudaAddressModeClamp;
          ok(cudaCreateTextureObject(&object, &r, &t, 0), "cudaCreateTextureObject");
          const std::vector<Read> all = reads(n, way);
          std::vector<Two> values(kReads);
          ok(cudaMemcpy(from, all.data(), kReads * sizeof(Read), cudaMemcpyHostToDevice), "cudaMemcpy");
          LAUNCH(read_all, kReads)(object, from, out, (int)s.kind, s.axis, way.normalized, kReads);
          ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
          ok(cudaMemcpy(values.data(), out, kReads * sizeof(Two), cudaMemcpyDeviceToHost), "cudaMemcpy");
          if (line == only)
            for (int i = 0; i < kReads; i++) printf("%a %d %d %a %a\n", all[i].at, all[i].a, all[i].b, values[i].low, values[i].high);
          options.write(values);
          printf("%d read %s/%d/%s %016llx\n", line++, s.name, n, way.name, (unsigned long long)digest(values));
          ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
        }
      }
      if (array) ok(cudaFreeArray(array), "cudaFreeArray");
      if (mipmap) ok(cudaFreeMipmappedArray(mipmap), "cudaFreeMipmappedArray");
      if (memory) ok(cudaFree(memory), "cudaFree");
    }
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return 0;
}
