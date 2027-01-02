// Host cudaDeviceGetLimit for every selector 0..11 with two sentinel outputs: status and final output, one row each.
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
int main() {
  if (cudaSetDevice(0) != cudaSuccess || cudaFree(nullptr) != cudaSuccess) { std::printf("no device\n"); return 2; }
  const size_t s[2] = {SIZE_MAX, SIZE_MAX - 1};
  std::printf("surface selector initial status value\n");
  for (int sel = 0; sel <= 11; ++sel)
    for (size_t init : s) {
      size_t v = init;
      cudaError_t e = cudaDeviceGetLimit(&v, static_cast<cudaLimit>(sel));
      cudaGetLastError();
      std::printf("host %d %zu %d %zu\n", sel, init, static_cast<int>(e), v);
    }
  int rt = 0, drv = 0; cudaRuntimeGetVersion(&rt); cudaDriverGetVersion(&drv);
  cudaDeviceProp p{}; cudaGetDeviceProperties(&p, 0);
  std::printf("# runtime %d driver %d device %s sm_%d%d\n", rt, drv, p.name, p.major, p.minor);
  return 0;
}
