#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr int kWidth = 2;
constexpr int kHeight = 2;
constexpr int kLayers = 12;
constexpr int kStep = int(sizeof(uint4));  // 16 bytes
constexpr int kValidXBytes = kStep;
constexpr int kValidY = 0;
constexpr int kValidLayer = kLayers - 1;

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

__global__ void probe_write_kernel(cudaSurfaceObject_t surf, int x, int y, int face) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const uint4 value = make_uint4(0x11a2b3c4u, 0x22d5e6f7u, 0x33b8192au, 0x443b4c5du);
  surfCubemapLayeredwrite(value, surf, x, y, face, cudaBoundaryModeTrap);
}

}  // namespace

static bool check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::fprintf(stderr, "%s: %s (%d)\n", operation, cudaGetErrorString(status), int(status));
  return false;
}

int main(int argc, char** argv) {
  struct Case { const char* name; int x; int y; int face; };
  const Case cases[] = {
      {"high_face_one", kValidXBytes, kValidY, kLayers},
      {"high_face_two", kValidXBytes, kValidY, kLayers + 1},
      {"wrong_axis", kWidth * kStep, kValidY, kValidLayer},
      {"legal", kValidXBytes, kValidY, kValidLayer},
      {"transposed", 0, 1, kValidLayer},
  };
  if (argc != 2) return 2;
  const Case* selected = nullptr;
  for (const auto& test : cases) {
    if (std::strcmp(argv[1], test.name) == 0) selected = &test;
  }
  if (!selected) return 2;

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

  seed_kernel<<<1, 32>>>(surf);
  if (!check(cudaDeviceSynchronize(), "seed surface")) return 3;
  probe_write_kernel<<<1, 32>>>(surf, selected->x, selected->y, selected->face);
  if (!check(cudaGetLastError(), "launch Trap write")) return 4;
  const cudaError_t status = cudaDeviceSynchronize();
  std::printf("case=%s dims=2x2x12 elem_bytes=16 x_bytes=%d y=%d queried_layerface=%d sync_status=%d",
              selected->name, selected->x, selected->y, selected->face, int(status));
  if (status != cudaSuccess) {
    std::puts("");
    return status == cudaErrorIllegalAddress ? 70 : 4;
  }

  std::array<uint4, kWidth * kHeight * kLayers> host{};
  cudaMemcpy3DParms copy{};
  copy.srcArray = arr;
  copy.dstPtr = make_cudaPitchedPtr(host.data(), kWidth * sizeof(uint4),
                                   kWidth * sizeof(uint4), kHeight);
  copy.extent = extent;
  copy.kind = cudaMemcpyDeviceToHost;
  if (!check(cudaMemcpy3D(&copy), "read entire layered array")) return 5;

  std::printf(" payload=");
  for (size_t i = 0; i < host.size(); ++i) {
    const auto& cell = host[i];
    std::printf("%s%08x,%08x,%08x,%08x", i ? "," : "", cell.x, cell.y, cell.z, cell.w);
  }
  std::puts("");
  if (!check(cudaDestroySurfaceObject(surf), "destroy surface")) return 6;
  if (!check(cudaFreeArray(arr), "free layered array")) return 7;
}
