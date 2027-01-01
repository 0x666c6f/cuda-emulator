#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>

namespace {

constexpr int kWidth = 3;
constexpr int kHeight = 2;
constexpr int kLayers = 3;
constexpr int kStep = int(sizeof(uint4));  // 16 bytes
constexpr int kValidXBytes = 0;
constexpr int kLowXBytes = -kStep;
constexpr int kValidY = 0;
constexpr int kValidLayer = 1;
constexpr int kAdjacentXBytes = (kWidth - 1) * kStep;
constexpr int kAdjacentY = kHeight - 1;
constexpr int kAdjacentLayer = kValidLayer - 1;

__host__ __device__ static inline uint4 seed_word(int x, int y, int layer) {
  const uint32_t base = 0xC1000000u | (uint32_t(layer) << 16) | (uint32_t(y) << 12) | (uint32_t(x) << 8);
  return make_uint4(base | 0u, base | 1u, base | 2u, base | 3u);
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

__global__ void probe_read_kernel(cudaSurfaceObject_t surf, int index, uint4* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const int xs[] = {kValidXBytes, kAdjacentXBytes, kLowXBytes, kLowXBytes};
  const int ys[] = {kValidY, kAdjacentY, kValidY, kValidY};
  const int layers[] = {kValidLayer, kAdjacentLayer, kValidLayer, kValidLayer};
  out[0] = make_uint4(0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu);
  surf2DLayeredread(out, surf, xs[index], ys[index], layers[index],
                    index < 2 ? cudaBoundaryModeTrap :
                    index == 2 ? cudaBoundaryModeClamp : cudaBoundaryModeZero);
}

}  // namespace

static bool check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::fprintf(stderr, "%s: %s (%d)\n", operation, cudaGetErrorString(status), int(status));
  return false;
}

int main() {
  cudaChannelFormatDesc desc = cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindUnsigned);
  cudaArray_t arr = nullptr;
  const auto extent = make_cudaExtent(kWidth, kHeight, kLayers);
  if (!check(cudaMalloc3DArray(&arr, &desc, extent, cudaArrayLayered | cudaArraySurfaceLoadStore),
             "allocate layered array")) return 1;
  cudaResourceDesc res{};
  res.resType = cudaResourceTypeArray;
  res.res.array.array = arr;
  cudaSurfaceObject_t surf = 0;
  if (!check(cudaCreateSurfaceObject(&surf, &res), "create surface")) return 2;

  uint4* output = nullptr;
  if (!check(cudaMalloc(&output, sizeof(uint4)), "allocate read result")) return 2;

  const char* cases[] = {"valid", "adjacent", "clamp", "zero"};
  const int xs[] = {kValidXBytes, kAdjacentXBytes, kLowXBytes, kLowXBytes};
  const int ys[] = {kValidY, kAdjacentY, kValidY, kValidY};
  const int layers[] = {kValidLayer, kAdjacentLayer, kValidLayer, kValidLayer};
  for (int mode = 0; mode < 4; ++mode) {
    seed_kernel<<<1, 32>>>(surf);
    if (!check(cudaDeviceSynchronize(), "seed surface")) return 3;
    probe_read_kernel<<<1, 32>>>(surf, mode, output);
    if (!check(cudaDeviceSynchronize(), cases[mode])) return 4;

    uint4 value{};
    if (!check(cudaMemcpy(&value, output, sizeof(value), cudaMemcpyDeviceToHost), "read result")) return 5;

    std::array<uint4, kWidth * kHeight * kLayers> host{};
    cudaMemcpy3DParms copy{};
    copy.srcArray = arr;
    copy.dstPtr = make_cudaPitchedPtr(host.data(), kWidth * sizeof(uint4),
                                     kWidth * sizeof(uint4), kHeight);
    copy.extent = extent;
    copy.kind = cudaMemcpyDeviceToHost;
    if (!check(cudaMemcpy3D(&copy), "read entire layered array")) return 5;

    std::printf("case=%s dims=3x2x3 elem_bytes=16 x_bytes=%d y=%d queried_layer=%d ",
                cases[mode], xs[mode], ys[mode], layers[mode]);
    std::printf("value=%08x,%08x,%08x,%08x payload=", value.x, value.y, value.z, value.w);
    for (size_t i = 0; i < host.size(); ++i) {
      const auto& cell = host[i];
      std::printf("%s%08x,%08x,%08x,%08x", i ? "," : "", cell.x, cell.y, cell.z, cell.w);
    }
    std::puts("");
  }
  if (!check(cudaFree(output), "free read result")) return 6;
  if (!check(cudaDestroySurfaceObject(surf), "destroy surface")) return 6;
  if (!check(cudaFreeArray(arr), "free layered array")) return 7;
}
