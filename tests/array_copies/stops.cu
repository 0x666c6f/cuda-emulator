// SPDX-License-Identifier: Apache-2.0
// What stops with its reason: 0 a surface over an array without the flag for it, 1 a copy into a stream that records a graph
#include <cuda_runtime.h>
#include <cstdlib>

int main(int, char** argv) {
  const cudaChannelFormatDesc d = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
  cudaArray_t a;
  cudaMallocArray(&a, &d, 8, 8);
  if (!atoi(argv[1])) {
    cudaResourceDesc r{};
    r.res.array.array = a;
    cudaSurfaceObject_t s;
    if (cudaCreateSurfaceObject(&s, &r)) return 1;
    static char shared[4096];
    emu::shared_region(shared, sizeof shared);
    emu::run_grid(dim3(1), dim3(32), 0, [=] { surf2Dwrite(1.0f, s, 0, 0); });
  } else {
    cudaStream_t s;
    cudaStreamCreate(&s);
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal)) return 1;
    float v[8] = {};
    cudaMemcpy2DToArrayAsync(a, 0, 0, v, 32, 32, 1, cudaMemcpyHostToDevice, s);
  }
}
