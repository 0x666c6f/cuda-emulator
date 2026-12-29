// Textures with a side of about 16,384 texels, and at the longest side that CUDA names, on a GB10: whether the array is made, whether it is bound, and,
// apart from that, what reads without a filter give. This makes long_sides.txt.   long_sides [LINE]: the numbers of that line of reads too.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "long_sides.h"
using namespace long_sides;
#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif

__global__ void read_all(cudaTextureObject_t t, const Read* reads, uint32_t* out, int call, int axis, bool normalized, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Read& r = reads[i];
  const float a = normalized ? (r.a + 0.5f) / 2 : r.a + 0.5f, b = normalized ? (r.b + 0.5f) / 2 : r.b + 0.5f;
  const float x = axis == 0 ? r.at : a, y = axis == 1 ? r.at : axis == 0 ? a : b, z = axis == 2 ? r.at : b;
  switch (call) {
    case LINE: out[i] = tex1D<uint32_t>(t, r.at); break;
    case LINE_LOD: out[i] = tex1DLod<uint32_t>(t, r.at, 0); break;
    case LINES: out[i] = tex1DLayered<uint32_t>(t, r.at, r.b); break;
    case PLANE: out[i] = tex2D<uint32_t>(t, x, y); break;
    case PLANE_LOD: out[i] = tex2DLod<uint32_t>(t, x, y, 0); break;
    case PLANES: out[i] = tex2DLayered<uint32_t>(t, x, y, r.b); break;
    default: out[i] = tex3D<uint32_t>(t, x, y, z);
  }
}
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
#ifdef __CUDACC__
/* The longest side that cudaGetDeviceProperties names for a shape, with short sides beside it. */
static int longest(const Shape& s, const cudaDeviceProp& p) {
  if (s.resource == PITCH) return p.maxTexture2DLinear[s.axis];
  if (s.resource == MIPMAP) return s.call == LINE_LOD ? p.maxTexture1DMipmap : p.maxTexture2DMipmap[s.axis];
  if (s.flags == 8) return p.maxTexture2DGather[s.axis];
  if (s.call == NO_READ) return s.flags & 1 ? p.maxTextureCubemapLayered[0] : p.maxTextureCubemap;
  if (s.call == VOLUME) return p.maxTexture3D[s.axis] > p.maxTexture3DAlt[s.axis] ? p.maxTexture3D[s.axis] : p.maxTexture3DAlt[s.axis];
  return s.call == LINE ? p.maxTexture1D : s.call == LINES ? p.maxTexture1DLayered[0] : s.call == PLANES ? p.maxTexture2DLayered[s.axis] : p.maxTexture2D[s.axis];
}
#endif
int main(int argc, char** argv) {
  const int only = argc > 1 ? atoi(argv[1]) : -1;
  int line = 0;
#ifdef __CUDACC__
  cudaDeviceProp p;
  ok(cudaGetDeviceProperties(&p, 0), "cudaGetDeviceProperties");
#endif
  Read* from = 0;
  uint32_t* out = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(Read)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kReads * sizeof(uint32_t)), "cudaMalloc");
  for (const Shape& s : kShapes) {
#ifdef __CUDACC__
    const int most = longest(s, p);
#else
    const int most = kLimits[&s - kShapes]; // the emulator has no cudaGetDeviceProperties
#endif
    printf("%d limit %s %d\n", line++, s.name, most);
    for (const int n : sizes_of(s, most)) {
      int e[3];
      extent_of(s, n, e);
      const cudaChannelFormatDesc c = s.call == NO_READ ? cudaCreateChannelDesc<unsigned char>() : cudaCreateChannelDesc<unsigned int>();
      cudaArray_t array = 0;
      cudaMipmappedArray_t mipmap = 0;
      void* memory = 0;
      size_t pitch = 0;
      const cudaExtent extent = make_cudaExtent(e[0], e[1], e[2]);
      const cudaError_t made = s.resource == ARRAY ? cudaMalloc3DArray(&array, &c, extent, s.flags) : s.resource == MIPMAP ? cudaMallocMipmappedArray(&mipmap, &c, extent, 2, s.flags) : cudaMallocPitch(&memory, &pitch, 4 * e[0], e[1]);
      const char* const maker = s.resource == ARRAY ? "array" : s.resource == MIPMAP ? "mipmap" : "memory";
      printf("%d make %s/%d %s-error-%d\n", line++, s.name, n, maker, (int)made);
      if (made != cudaSuccess) continue;
      cudaResourceDesc r;
      memset(&r, 0, sizeof r);
      if (s.resource == ARRAY) r.resType = cudaResourceTypeArray, r.res.array.array = array;
      if (s.resource == MIPMAP) r.resType = cudaResourceTypeMipmappedArray, r.res.mipmap.mipmap = mipmap;
      if (s.resource == PITCH) r.resType = cudaResourceTypePitch2D, r.res.pitch2D.devPtr = memory, r.res.pitch2D.desc = c, r.res.pitch2D.width = e[0], r.res.pitch2D.height = e[1], r.res.pitch2D.pitchInBytes = pitch;
      cudaTextureDesc t;
      memset(&t, 0, sizeof t);
      t.filterMode = t.mipmapFilterMode = cudaFilterModePoint, t.readMode = cudaReadModeElementType;
      t.normalizedCoords = s.resource == MIPMAP || s.call == NO_READ;
      for (int i = 0; i < 3; i++) t.addressMode[i] = cudaAddressModeClamp;
      cudaTextureObject_t object = 0;
      const cudaError_t bound = cudaCreateTextureObject(&object, &r, &t, 0);
      printf("%d bind %s/%d object-error-%d\n", line++, s.name, n, (int)bound);
      if (bound == cudaSuccess) ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
      if (bound == cudaSuccess && s.call != NO_READ) {
        const int w = e[0], h = e[1] ? e[1] : 1, d = e[2] ? e[2] : 1;
        std::vector<uint32_t> texels((size_t)w * h * d);
        for (int z = 0; z < d; z++)
          for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
              const int at[3] = {x, y, z};
              texels[((size_t)z * h + y) * w + x] = texel(at[s.axis], s.axis == 0 ? y : x, s.axis == 2 ? y : z);
            }
        cudaMemcpy3DParms m;
        memset(&m, 0, sizeof m);
        m.srcPtr = make_cudaPitchedPtr(texels.data(), (size_t)w * 4, w, h), m.extent = make_cudaExtent(w, h, d), m.kind = cudaMemcpyHostToDevice;
        if (s.resource == PITCH) m.dstPtr = make_cudaPitchedPtr(memory, pitch, w, h), m.extent.width *= 4;
        if (s.resource == ARRAY) m.dstArray = array;
        if (s.resource == MIPMAP) ok(cudaGetMipmappedArrayLevel(&m.dstArray, mipmap, 0), "cudaGetMipmappedArrayLevel");
        ok(cudaMemcpy3D(&m), "cudaMemcpy3D");
        for (const Way& way : kWays) {
          if (s.resource == MIPMAP && !way.normalized) continue; // CUDA wants normalized coordinates for a mipmap
          t.normalizedCoords = way.normalized;
          // The short sides are clamped, and the border is 0.
          for (int i = 0; i < 3; i++) t.addressMode[i] = i == s.axis ? (cudaTextureAddressMode)way.mode : cudaAddressModeClamp;
          ok(cudaCreateTextureObject(&object, &r, &t, 0), "cudaCreateTextureObject");
          const std::vector<Read> all = reads(n, way);
          std::vector<uint32_t> values(kReads);
          ok(cudaMemcpy(from, all.data(), kReads * sizeof(Read), cudaMemcpyHostToDevice), "cudaMemcpy");
          LAUNCH(read_all, kReads)(object, from, out, s.call, s.axis, way.normalized, kReads);
          ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
          ok(cudaMemcpy(values.data(), out, kReads * 4, cudaMemcpyDeviceToHost), "cudaMemcpy");
          if (line == only)
            for (int i = 0; i < kReads; i++) printf("%a %d %d %08x\n", all[i].at, all[i].a, all[i].b, values[i]);
          printf("%d fetch %s/%d/%s %016llx\n", line++, s.name, n, way.name, (unsigned long long)digest(values));
          ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
        }
      }
      if (array) ok(cudaFreeArray(array), "cudaFreeArray");
      if (mipmap) ok(cudaFreeMipmappedArray(mipmap), "cudaFreeMipmappedArray");
      if (memory) ok(cudaFree(memory), "cudaFree");
    }
  }
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return 0;
}
