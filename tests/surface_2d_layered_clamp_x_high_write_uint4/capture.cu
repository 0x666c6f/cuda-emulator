#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>

namespace {

constexpr int kWidth = 3;
constexpr int kHeight = 2;
constexpr int kLayers = 3;
constexpr int kStep = int(sizeof(uint4));  // 16 bytes
constexpr int kHighX1Bytes = kWidth * kStep;    // 48 bytes
constexpr int kHighX2Bytes = (kWidth + 1) * kStep;    // 64 bytes
constexpr int kValidY = 0;
constexpr int kValidLayer = 1;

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

__global__ void probe_write_kernel(cudaSurfaceObject_t surf, int mode_id) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const uint4 v1 = make_uint4(0x11A2B3C4u, 0x22D5E6F7u, 0x3308192Au, 0x443B4C5Du);
  const uint4 v2 = make_uint4(0x556E7F80u, 0x6691A2B3u, 0x77C4D5E6u, 0x88F70819u);
  if (mode_id == 0) {
    surf2DLayeredwrite(v1, surf, kHighX1Bytes, kValidY, kValidLayer, cudaBoundaryModeClamp);
  } else if (mode_id == 1) {
    surf2DLayeredwrite(v2, surf, kHighX2Bytes, kValidY, kValidLayer, cudaBoundaryModeClamp);
  } else if (mode_id == 2 || mode_id == 3) {
    surf2DLayeredwrite(mode_id == 2 ? v1 : v2, surf, mode_id == 2 ? kHighX1Bytes : kHighX2Bytes,
                       kValidY, kValidLayer, cudaBoundaryModeZero);
  }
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

  const char* cases[] = {"clamp_high_x1", "clamp_high_x2", "zero_high_x1", "zero_high_x2"};
  const int offsets[] = {kHighX1Bytes, kHighX2Bytes, kHighX1Bytes, kHighX2Bytes};
  for (int mode = 0; mode < 4; ++mode) {
    seed_kernel<<<1, 32>>>(surf);
    if (!check(cudaDeviceSynchronize(), "seed surface")) return 3;
    probe_write_kernel<<<1, 32>>>(surf, mode);
    if (!check(cudaDeviceSynchronize(), cases[mode])) return 4;

    std::array<uint4, kWidth * kHeight * kLayers> host{};
    cudaMemcpy3DParms copy{};
    copy.srcArray = arr;
    copy.dstPtr = make_cudaPitchedPtr(host.data(), kWidth * sizeof(uint4),
                                     kWidth * sizeof(uint4), kHeight);
    copy.extent = extent;
    copy.kind = cudaMemcpyDeviceToHost;
    if (!check(cudaMemcpy3D(&copy), "read entire layered array")) return 5;

    std::printf("case=%s dims=3x2x3 elem_bytes=16 queried_x_bytes=%d y=%d layer=%d payload=",
                cases[mode], offsets[mode], kValidY, kValidLayer);
    for (size_t i = 0; i < host.size(); ++i) {
      const auto& cell = host[i];
      std::printf("%s%08x,%08x,%08x,%08x", i ? "," : "", cell.x, cell.y, cell.z, cell.w);
    }
    std::puts("");
  }
  if (!check(cudaDestroySurfaceObject(surf), "destroy surface")) return 6;
  if (!check(cudaFreeArray(arr), "free layered array")) return 7;
}
