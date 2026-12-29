// Texels whose weight is rounded to zero: which of them still change the result. A NaN or an infinity shows, and an ordinary number among zeros that
// are all negative makes the zero positive. Planes, cubemaps with their corners, and volumes, with one sample and with several. This makes
// zero_weight.txt on a GB10, a digest of 1,024 reads a line.   zero_weight [LINE]: the numbers of that line too.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#ifndef ZERO_SEED
#define ZERO_SEED 99173u
#endif
#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif

constexpr int kLines = 480, kReads = 1024;
enum { PLANE, CUBE, VOLUME };
struct Read {
  float at[3], d;
};
__global__ void read_all(cudaTextureObject_t t, const Read* reads, float4* out, int shape, int many, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Read& r = reads[i];
  if (shape == VOLUME) out[i] = tex3DLod<float4>(t, r.at[0], r.at[1], r.at[2], 0);
  else if (shape == PLANE && !many) out[i] = tex2DLod<float4>(t, r.at[0], r.at[1], 0);
  else if (shape == PLANE) out[i] = tex2DGrad<float4>(t, r.at[0], r.at[1], make_float2(r.d, 0), make_float2(0, r.d / 8));
  else if (!many) out[i] = texCubemapLod<float4>(t, r.at[0], r.at[1], r.at[2], 0);
  else out[i] = texCubemapGrad<float4>(t, r.at[0], r.at[1], r.at[2], make_float4(r.d, 0, 0, 0), make_float4(0, r.d / 8, 0, 0));
}
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
static unsigned state = ZERO_SEED;
/* One draw to a statement: in one expression, compilers take them in any order. */
static unsigned draw(unsigned n) { return state = state * 1664525u + 1013904223u, (state >> 8) % n; }
/* From 0 to 1 over a side: near the middle of a texel, where weights are small, anywhere, or at an edge. No number here is rounded: sides are 1, 2 and 4. */
static float place(int side) {
  const unsigned where = draw(4);
  if (where < 2) {
    const int texel = (int)draw(side + 1), off = (int)draw(9) - 4;
    return ((float)texel + 0.5f + (float)off / 256) / side;
  }
  if (where == 2) return (float)draw(1025) / 1024;
  const float in = (float)draw(9) / 512 / side;
  return draw(2) ? 1 - in : in;
}
int main(int argc, char** argv) {
  const int only = argc > 1 ? atoi(argv[1]) : -1;
  // Mostly negative zeros, then subnormals, ordinary numbers, a positive zero, infinities and NaN.
  const unsigned words[] = {0x80000000u, 0x80000001u, 0x807FFFFFu, 0xBF800000u, 0x80800000u, 0xC4000000u, 0x00000000u, 0x3F800000u, 0x7F800000u, 0xFF800000u, 0x7FC01234u};
  const unsigned halves[] = {0x8000, 0x8000, 0x8001, 0xBC00, 0x8400, 0x83FF, 0x0000, 0x3C00, 0x7C00, 0xFC00, 0x7E12};
  const char* const shapes[] = {"plane", "cube", "volume"};
  Read* from = 0;
  float4* out = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(Read)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kReads * sizeof(float4)), "cudaMalloc");
  for (int line = 0; line < kLines; line++) {
    const int shape = line % 3, many = shape != VOLUME && line / 3 % 2, half = line / 6 % 2, side = 1 << draw(3), kinds = line / 12 % 2 ? 11 : 6;
    const int depth = shape == CUBE ? 6 : shape == VOLUME ? side : 1, size = half ? 2 : 4;
    const cudaChannelFormatDesc c = cudaCreateChannelDesc(8 * size, 8 * size, 8 * size, 8 * size, cudaChannelFormatKindFloat);
    std::vector<unsigned char> texels(side * side * depth * 4 * size);
    for (size_t i = 0; i < texels.size() / size; i++) {
      const unsigned k = draw(3) ? 0 : draw(kinds), v = half ? halves[k] : words[k];
      memcpy(&texels[i * size], &v, size);
    }
    cudaResourceDesc of;
    memset(&of, 0, sizeof of);
    of.resType = cudaResourceTypeMipmappedArray;
    ok(cudaMallocMipmappedArray(&of.res.mipmap.mipmap, &c, make_cudaExtent(side, side, shape == PLANE ? 0 : depth), 1, shape == CUBE ? cudaArrayCubemap : 0), "cudaMallocMipmappedArray");
    cudaMemcpy3DParms p;
    memset(&p, 0, sizeof p);
    ok(cudaGetMipmappedArrayLevel(&p.dstArray, of.res.mipmap.mipmap, 0), "cudaGetMipmappedArrayLevel");
    p.srcPtr = make_cudaPitchedPtr(texels.data(), side * 4 * size, side, side), p.extent = make_cudaExtent(side, side, depth), p.kind = cudaMemcpyHostToDevice;
    ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
    cudaTextureDesc t;
    memset(&t, 0, sizeof t);
    for (int i = 0; i < 3; i++) t.addressMode[i] = cudaAddressModeClamp;
    t.normalizedCoords = 1, t.filterMode = cudaFilterModeLinear, t.seamlessCubemap = shape == CUBE, t.maxAnisotropy = many ? 16 : 0;
    cudaTextureObject_t object = 0;
    ok(cudaCreateTextureObject(&object, &of, &t, 0), "cudaCreateTextureObject");
    std::vector<Read> reads(kReads);
    for (Read& r : reads) {
      const int eighths = (int)draw(8), down = (int)draw(3);
      r.d = ldexpf(1 + (float)eighths / 8, 1 - down);
      for (int k = 0; k < 3; k++) r.at[k] = place(side);
      if (shape != CUBE) continue;
      const int face = (int)draw(6);
      for (int k = 0; k < 3; k++) r.at[k] = k == face / 2 ? (face & 1 ? -1.0f : 1.0f) : fminf(2 * r.at[k] - 1, 1);
    }
    ok(cudaMemcpy(from, reads.data(), kReads * sizeof(Read), cudaMemcpyHostToDevice), "cudaMemcpy");
    LAUNCH(read_all, kReads)(object, from, out, shape, many, kReads);
    ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    std::vector<unsigned> values(kReads * 4);
    ok(cudaMemcpy(values.data(), out, values.size() * 4, cudaMemcpyDeviceToHost), "cudaMemcpy");
    unsigned long long digest = 14695981039346656037ull;
    for (const unsigned v : values)
      for (int i = 0; i < 4; i++) digest = (digest ^ (v >> 8 * i & 255)) * 1099511628211ull;
    if (line == only)
      for (size_t i = 0; i < values.size(); i++) printf("%08x%c", values[i], i % 4 == 3 ? '\n' : ' ');
    printf("%d %s/%s/%s/%d/%s %016llx\n", line, shapes[shape], many ? "several" : "one", half ? "fp16" : "fp32", side, kinds == 6 ? "negative" : "any", digest);
    ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
    ok(cudaFreeMipmappedArray(of.res.mipmap.mipmap), "cudaFreeMipmappedArray");
  }
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return 0;
}
