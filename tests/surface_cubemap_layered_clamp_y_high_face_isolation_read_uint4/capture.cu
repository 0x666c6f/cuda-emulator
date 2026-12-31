#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>

namespace {

constexpr int kWidth = 2;
constexpr int kHeight = 2;
constexpr int kLayers = 12;
constexpr int kStep = int(sizeof(uint4));  // 16 bytes
constexpr int kValidXBytes = kStep;
constexpr int kValidY = kHeight - 1;
constexpr int kValidLayer = 7;
constexpr int kNeighborFace = 8;
constexpr int kHighY = kHeight;

__host__ __device__ static inline uint4 seed_word(int x, int y, int layer) {
  const uint32_t base = 0xC1000000u | (uint32_t(layer) << 16) | (uint32_t(y) << 12) | (uint32_t(x) << 8);
  return make_uint4(base | 0u, base | 1u, base | 2u, base | 3u);
}

__global__ void seed_kernel(cudaSurfaceObject_t surf) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  for (int layer = 0; layer < kLayers; ++layer) {
    for (int y = 0; y < kHeight; ++y) {
      for (int x = 0; x < kWidth; ++x) {
        surfCubemapLayeredwrite(seed_word(x, y, layer), surf, x * kStep, y, layer, cudaBoundaryModeTrap);
      }
    }
  }
}

__global__ void probe_read_kernel(cudaSurfaceObject_t surf, int y, int layer, cudaSurfaceBoundaryMode mode, uint4* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  out[0] = make_uint4(0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu);
  surfCubemapLayeredread(out, surf, kValidXBytes, y, layer, mode);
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
  if (!check(cudaMalloc3DArray(&arr, &desc, extent, cudaArrayCubemap | cudaArrayLayered | cudaArraySurfaceLoadStore),
             "allocate layered array")) return 1;
  cudaResourceDesc res{};
  res.resType = cudaResourceTypeArray;
  res.res.array.array = arr;
  cudaSurfaceObject_t surf = 0;
  if (!check(cudaCreateSurfaceObject(&surf, &res), "create surface")) return 2;

  uint4* output = nullptr;
  if (!check(cudaMalloc(&output, sizeof(uint4)), "allocate read result")) return 2;

  const char* cases[] = {"wrong_face_first", "wrong_face_second", "valid", "clamp_first", "clamp_second", "zero_first", "zero_second"};
  const int rows[] = {kHighY, kHighY + 1, kValidY, kHighY, kHighY + 1, kHighY, kHighY + 1};
  const int layers[] = {kNeighborFace, kNeighborFace, kValidLayer, kValidLayer, kValidLayer, kValidLayer, kValidLayer};
  const cudaSurfaceBoundaryMode modes[] = {
      cudaBoundaryModeClamp, cudaBoundaryModeClamp, cudaBoundaryModeTrap, cudaBoundaryModeClamp,
      cudaBoundaryModeClamp, cudaBoundaryModeZero, cudaBoundaryModeZero,
  };
  for (std::size_t mode = 0; mode < sizeof rows / sizeof rows[0]; ++mode) {
    seed_kernel<<<1, 32>>>(surf);
    if (!check(cudaDeviceSynchronize(), "seed surface")) return 3;
    probe_read_kernel<<<1, 32>>>(surf, rows[mode], layers[mode], modes[mode], output);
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

    std::printf("case=%s dims=2x2x12 elem_bytes=16 x_bytes=%d y=%d queried_layerface=%d ",
                cases[mode], kValidXBytes, rows[mode], layers[mode]);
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
