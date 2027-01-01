// SPDX-License-Identifier: Apache-2.0
// cudaArrayGetPlane on the arrays a GB10 makes: every channel layout cudaMallocArray takes (none is planar: NV12 and
// the YUV kinds are refused there), planes 0 to 3 and 0xffffffff, a NULL output, a NULL array and a mipmap level, with
// the status, the last error and whether the output changed. The same source runs on a GB10
// (nvcc -std=c++17 -arch=sm_121a -x cu probe.cpp) and on the emulator (the installed package or the build tree).
#include <cuda_runtime.h>
#ifndef __CUDACC__
#include "last_error.h"  // the emulator's cudaGetLastError
#endif

#include <cstdio>
#include <initializer_list>

namespace {
struct Layout { int x, y, z, w; cudaChannelFormatKind f; };
const Layout kLayouts[] = {
    {8, 0, 0, 0, cudaChannelFormatKindSigned},       {8, 8, 0, 0, cudaChannelFormatKindSigned},
    {8, 8, 8, 8, cudaChannelFormatKindSigned},       {16, 0, 0, 0, cudaChannelFormatKindSigned},
    {16, 16, 0, 0, cudaChannelFormatKindSigned},     {32, 0, 0, 0, cudaChannelFormatKindSigned},
    {8, 0, 0, 0, cudaChannelFormatKindUnsigned},     {8, 8, 0, 0, cudaChannelFormatKindUnsigned},
    {8, 8, 8, 8, cudaChannelFormatKindUnsigned},     {16, 0, 0, 0, cudaChannelFormatKindUnsigned},
    {16, 16, 0, 0, cudaChannelFormatKindUnsigned},   {32, 0, 0, 0, cudaChannelFormatKindUnsigned},
    {16, 0, 0, 0, cudaChannelFormatKindFloat},       {16, 16, 0, 0, cudaChannelFormatKindFloat},
    {32, 0, 0, 0, cudaChannelFormatKindFloat},
};
cudaArray_t const kUntouched = reinterpret_cast<cudaArray_t>(0x5a5a);

const char* out_state(cudaArray_t out) { return out == kUntouched ? "unchanged" : out ? "set" : "null"; }
}  // namespace

int main() {
  cudaFree(0);
  for (const Layout& l : kLayouts) {
    const cudaChannelFormatDesc d = cudaCreateChannelDesc(l.x, l.y, l.z, l.w, l.f);
    cudaArray_t a = nullptr;
    const int made = cudaMallocArray(&a, &d, 8, 4, 0);
    std::printf("layout=%d,%d,%d,%d,%d malloc=%d", l.x, l.y, l.z, l.w, int(l.f), made);
    for (unsigned plane : {0u, 1u, 2u, 3u, 0xffffffffu}) {
      cudaArray_t out = kUntouched;
      const int rc = made ? -1 : int(cudaArrayGetPlane(&out, a, plane));
      const int last = int(cudaGetLastError());
      std::printf(" plane%u=%d/%d/%s", plane, rc, last, out_state(out));
    }
    std::printf("\n");
    if (!made) cudaFreeArray(a);
  }
  const cudaChannelFormatDesc u = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
  cudaArray_t plain = nullptr;
  cudaMallocArray(&plain, &u, 8, 4, 0);
  cudaArray_t out = kUntouched;
  int rc = cudaArrayGetPlane(nullptr, plain, 0);
  std::printf("null_out rc=%d last=%d\n", rc, int(cudaGetLastError()));
  rc = cudaArrayGetPlane(nullptr, plain, 7);
  std::printf("null_out_plane7 rc=%d last=%d\n", rc, int(cudaGetLastError()));
  rc = cudaArrayGetPlane(&out, nullptr, 0);
  std::printf("null_array rc=%d last=%d out=%s\n", rc, int(cudaGetLastError()), out_state(out));
  rc = cudaArrayGetPlane(nullptr, nullptr, 0);
  std::printf("null_both rc=%d last=%d\n", rc, int(cudaGetLastError()));
  cudaMipmappedArray_t mm = nullptr;
  cudaMallocMipmappedArray(&mm, &u, make_cudaExtent(8, 4, 0), 2, 0);
  cudaArray_t level = nullptr;
  cudaGetMipmappedArrayLevel(&level, mm, 1);
  out = kUntouched;
  rc = cudaArrayGetPlane(&out, level, 0);
  std::printf("mip_level rc=%d last=%d out=%s\n", rc, int(cudaGetLastError()), out_state(out));
  cudaFreeMipmappedArray(mm);
  cudaArray_t layered = nullptr;
  cudaMalloc3DArray(&layered, &u, make_cudaExtent(8, 4, 2), cudaArrayLayered);
  out = kUntouched;
  rc = cudaArrayGetPlane(&out, layered, 1);
  std::printf("layered rc=%d last=%d out=%s\n", rc, int(cudaGetLastError()), out_state(out));
  cudaFreeArray(layered);
  cudaFreeArray(plain);
  std::printf("done\n");
  return 0;
}
