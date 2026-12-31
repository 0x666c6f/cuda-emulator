#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int kWidth = 3;
constexpr int kHeight = 2;
constexpr int kLayers = 3;
constexpr int kStep = int(sizeof(uint32_t));
constexpr int kHighOobXBytes = kWidth * kStep;
constexpr int kValidY = 1;
constexpr int kValidLayer = 1;
constexpr int kWrongLayer = 2;

__host__ __device__ static constexpr uint32_t seed_word(int x, int y, int layer) {
  return 0xC4000000u | (uint32_t(layer) << 16) | (uint32_t(y) << 8) | uint32_t(x);
}

__global__ void seed_kernel(cudaSurfaceObject_t surf) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  for (int layer = 0; layer < kLayers; ++layer) {
    for (int y = 0; y < kHeight; ++y) {
      for (int x = 0; x < kWidth; ++x) {
        surf2DLayeredwrite(seed_word(x, y, layer), surf, x * kStep, y, layer, cudaBoundaryModeTrap);
      }
    }
  }
}

__global__ void probe_kernel(cudaSurfaceObject_t surf, int mode_id, uint32_t* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  if (mode_id == 0) {
    surf2DLayeredread(&out[0], surf, kHighOobXBytes, kValidY, kValidLayer, cudaBoundaryModeClamp);
    out[1] = surf2DLayeredread<uint32_t>(surf, kHighOobXBytes, kValidY, kValidLayer, cudaBoundaryModeClamp);
  } else if (mode_id == 1) {
    surf2DLayeredread(&out[0], surf, kHighOobXBytes, kValidY, kWrongLayer, cudaBoundaryModeClamp);
    out[1] = surf2DLayeredread<uint32_t>(surf, kHighOobXBytes, kValidY, kWrongLayer, cudaBoundaryModeClamp);
  } else {
    surf2DLayeredread(&out[0], surf, kHighOobXBytes, kValidY, kValidLayer, cudaBoundaryModeZero);
    out[1] = surf2DLayeredread<uint32_t>(surf, kHighOobXBytes, kValidY, kValidLayer, cudaBoundaryModeZero);
  }
}

}  // namespace

int main() {
  cudaChannelFormatDesc desc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
  cudaArray_t arr = nullptr;
  if (cudaMalloc3DArray(&arr, &desc, make_cudaExtent(kWidth, kHeight, kLayers),
                        cudaArrayLayered | cudaArraySurfaceLoadStore) != cudaSuccess)
    return 1;
  cudaResourceDesc res{};
  res.resType = cudaResourceTypeArray;
  res.res.array.array = arr;
  cudaSurfaceObject_t surf = 0;
  if (cudaCreateSurfaceObject(&surf, &res) != cudaSuccess) return 2;
  uint32_t* d_out = nullptr;
  if (cudaMalloc(&d_out, 2 * sizeof(uint32_t)) != cudaSuccess) return 3;
  seed_kernel<<<1, 32>>>(surf);
  probe_kernel<<<1, 32>>>(surf, 0, d_out);
  cudaDeviceSynchronize();
  cudaFree(d_out);
  cudaDestroySurfaceObject(surf);
  cudaFreeArray(arr);
  return 0;
}
