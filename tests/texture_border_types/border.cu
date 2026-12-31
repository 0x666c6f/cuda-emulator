// The border of planes, with a color that is not 0, read by tex2D into each of the 29 types that it can give. This prints gb10.txt. A line has a kind of texels, its channels, whether the
// coordinates are normalized, the four parts of the color, a digest of all reads, and the bytes that a read outside gives: those of each type one behind the other, and all types in the order of
// TYPES in ../texture/fetch.cuh. All 48 reads outside are alike; if they are not, the program stops. The other 16 reads are of texels at the edge.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#include "../texture/fetch.cuh"
#include "../texture/cases.h"
#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif
#ifndef CHANGE
#define CHANGE(t) // the replay puts its faults here
#define TAKEN(words, bytes)
#endif
constexpr int kSide = 8, kOutside = 48, kReads = 64;
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
static std::vector<Query> places(bool normalized) {
  std::vector<Query> all(kReads);
  const float beyond[] = {-0.001f, -1, -7.5f, -1e6f, 8, 8.001f, 15.5f, 1e6f};
  for (int i = 0; i < kReads; i++) {
    Query& q = all[i];
    memset(&q, 0, sizeof q);
    const float in = 0.5f + i % kSide, out = beyond[i % 8], edge = i & 1 ? 0.001f : 7.999f;
    if (i < 16) q.x = out, q.y = in;
    else if (i < 32) q.x = in, q.y = out;
    else if (i < kOutside) q.x = out, q.y = beyond[(i / 2) % 8];
    else q.x = i & 2 ? edge : in, q.y = i & 2 ? in : edge;
    if (normalized) q.x /= kSide, q.y /= kSide;
  }
  return all;
}
int main() {
  Query* from = 0;
  unsigned char* out = 0;
  unsigned* wide = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(Query)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kReads * kTypeBytes), "cudaMalloc");
  ok(cudaMalloc((void**)&wide, kReads * 16), "cudaMalloc");
  const float colors[][4] = {{0.7f, -1.5f, 300.25f, -70000.5f}, {-0.3f, 1e6f, 3.5e9f, 0.004f}};
  int line = 0;
  for (const Format& f : kFormats)
    for (const int channels : {1, 2, 4})
      for (const auto& color : colors) {
        const bool normalized = line++ % 2 != channels / 2 % 2;
        const cudaChannelFormatDesc c = cudaCreateChannelDesc(f.bits, channels > 1 ? f.bits : 0, channels > 2 ? f.bits : 0, channels > 2 ? f.bits : 0, (cudaChannelFormatKind)f.kind);
        std::vector<unsigned char> texels(kSide * kSide * channels * f.bits / 8);
        for (size_t i = 0; i < texels.size(); i++) texels[i] = (unsigned char)(i * 37 + 11) & 0x3F; // no NaN
        cudaResourceDesc r;
        memset(&r, 0, sizeof r);
        r.resType = cudaResourceTypeArray;
        ok(cudaMallocArray(&r.res.array.array, &c, kSide, kSide), "cudaMallocArray");
        cudaMemcpy3DParms p;
        memset(&p, 0, sizeof p);
        p.srcPtr = make_cudaPitchedPtr(texels.data(), texels.size() / kSide, kSide, kSide), p.dstArray = r.res.array.array;
        p.extent = make_cudaExtent(kSide, kSide, 1), p.kind = cudaMemcpyHostToDevice;
        ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
        cudaTextureDesc t;
        memset(&t, 0, sizeof t);
        for (int i = 0; i < 3; i++) t.addressMode[i] = cudaAddressModeBorder;
        t.normalizedCoords = normalized, t.readMode = (cudaTextureReadMode)f.read;
        memcpy(t.borderColor, color, sizeof t.borderColor);
        CHANGE(t);
        cudaTextureObject_t object = 0;
        ok(cudaCreateTextureObject(&object, &r, &t, 0), "cudaCreateTextureObject");
        const std::vector<Query> all = places(normalized);
        ok(cudaMemcpy(from, all.data(), kReads * sizeof(Query), cudaMemcpyHostToDevice), "cudaMemcpy");
        LAUNCH(read_types, kReads)(object, from, out, kReads);
        LAUNCH(read_all<uint4>, kReads)(object, from, wide, T2D, 0, kReads);
        std::vector<unsigned char> bytes(kReads * kTypeBytes);
        std::vector<unsigned> words(kReads * 4);
        ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        ok(cudaMemcpy(bytes.data(), out, bytes.size(), cudaMemcpyDeviceToHost), "cudaMemcpy");
        ok(cudaMemcpy(words.data(), wide, kReads * 16, cudaMemcpyDeviceToHost), "cudaMemcpy");
        ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
        ok(cudaFreeArray(r.res.array.array), "cudaFreeArray");
        TAKEN(words, bytes);
        for (int i = 1; i < kOutside; i++)
          if (memcmp(&bytes[i * kTypeBytes], &bytes[0], kTypeBytes)) printf("%s: read %d outside is another\n", f.name, i), exit(4);
        unsigned long long digest = 0xCBF29CE484222325ull;
        for (const unsigned char b : bytes) digest = (digest ^ b) * 0x100000001B3ull;
        printf("%s %d %s %g,%g,%g,%g %016llx ", f.name, channels, normalized ? "normalized" : "texels", color[0], color[1], color[2], color[3], digest);
        for (int i = 0; i < kTypeBytes; i++) printf("%02x", bytes[i]);
        printf("\n");
      }
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  ok(cudaFree(wide), "cudaFree");
  return 0;
}
