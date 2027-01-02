// SPDX-License-Identifier: Apache-2.0
// What stops with its reason: a kernel that writes through a surface object over an array without cudaArraySurfaceLoadStore
#include <cuda_runtime.h>

int main() {
  const cudaChannelFormatDesc d = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
  cudaArray_t a;
  cudaMallocArray(&a, &d, 8, 8);
  cudaResourceDesc r{};
  r.res.array.array = a;
  cudaSurfaceObject_t s;
  if (cudaCreateSurfaceObject(&s, &r)) return 1;
  static char shared[4096];
  emu::shared_region(shared, sizeof shared);
  emu::run_grid(dim3(1), dim3(32), 0, [=] { surf2Dwrite(1.0f, s, 0, 0); });
}
