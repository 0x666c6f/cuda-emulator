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
constexpr int kCells = kWidth * kHeight * kLayers;  // 18 words = 72 bytes
constexpr int kStep = int(sizeof(uint32_t));
constexpr int kValidCol = 2;
constexpr int kValidXBytes = kValidCol * kStep;     // 8 bytes
constexpr int kLastLegalY = kHeight - 1;            // 1
constexpr int kHighY1 = kHeight;                    // 2
constexpr int kHighY2 = kHeight + 1;                // 3
constexpr int kValidLayer = 1;
constexpr uint32_t kValidWriteVal = 0xB724C913u;
constexpr uint32_t kOobWriteVal = 0xE8D7C6B5u;

__host__ __device__ static constexpr uint32_t seed_word(int x, int y, int layer) {
  return 0xC1000000u | (uint32_t(layer) << 16) | (uint32_t(y) << 8) | uint32_t(x);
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
  surf2DLayeredwrite(kValidWriteVal, surf, kValidXBytes, kLastLegalY, kValidLayer, cudaBoundaryModeZero);
  if (mode_id == 1) {
    surf2DLayeredwrite(kOobWriteVal, surf, kValidXBytes, kHighY1, kValidLayer, cudaBoundaryModeZero);
    surf2DLayeredwrite(kOobWriteVal, surf, kValidXBytes, kHighY2, kValidLayer, cudaBoundaryModeZero);
  } else if (mode_id == 2) {
    surf2DLayeredwrite(kOobWriteVal, surf, kValidXBytes, kHighY1, kValidLayer, cudaBoundaryModeClamp);
  }
}

static void print_words(const char* label, const std::array<uint32_t, kCells>& arr) {
  std::printf("%s=", label);
  for (int i = 0; i < kCells; ++i) {
    std::printf("%s%08x", i ? "," : "", arr[i]);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <case>\n", argv[0]);
    return 2;
  }
  const char* mode_case = argv[1];
  int mode_id = -1;
  if (std::strcmp(mode_case, "valid_write") == 0) mode_id = 0;
  else if (std::strcmp(mode_case, "zero_high_y_write") == 0) mode_id = 1;
  else if (std::strcmp(mode_case, "clamp_substitution") == 0) mode_id = 2;
  else {
    std::fprintf(stderr, "unknown case: %s\n", mode_case);
    return 2;
  }

  cudaChannelFormatDesc desc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
  cudaArray_t arr = nullptr;
  if (cudaMalloc3DArray(&arr, &desc, make_cudaExtent(kWidth, kHeight, kLayers),
                        cudaArrayLayered | cudaArraySurfaceLoadStore) != cudaSuccess)
    return 10;
  cudaResourceDesc res{};
  res.resType = cudaResourceTypeArray;
  res.res.array.array = arr;
  cudaSurfaceObject_t surf = 0;
  if (cudaCreateSurfaceObject(&surf, &res) != cudaSuccess) return 11;

  seed_kernel<<<1, 32>>>(surf);
  if (cudaDeviceSynchronize() != cudaSuccess) return 14;

  probe_write_kernel<<<1, 32>>>(surf, mode_id);
  if (cudaDeviceSynchronize() != cudaSuccess) return 15;

  std::array<uint32_t, kCells> host_buf{};
  cudaMemcpy3DParms cp{};
  cp.srcArray = arr;
  cp.dstPtr = make_cudaPitchedPtr(host_buf.data(), kWidth * sizeof(uint32_t), kWidth, kHeight);
  cp.extent = make_cudaExtent(kWidth, kHeight, kLayers);
  cp.kind = cudaMemcpyDeviceToHost;
  if (cudaMemcpy3D(&cp) != cudaSuccess) return 17;

  const int target_idx = (kValidLayer * kHeight + kLastLegalY) * kWidth + kValidCol;
  std::printf("case=%s cuda_err=0 (cudaSuccess) dims=%dx%dx%d x_bytes=%d last_y=%d high1_y=%d high2_y=%d "
              "layer=%d target_word=%08x ",
              mode_case, kWidth, kHeight, kLayers, kValidXBytes, kLastLegalY, kHighY1, kHighY2,
              kValidLayer, host_buf[target_idx]);
  print_words("payload", host_buf);
  std::printf("\n");

  cudaDestroySurfaceObject(surf);
  cudaFreeArray(arr);
  return 0;
}
