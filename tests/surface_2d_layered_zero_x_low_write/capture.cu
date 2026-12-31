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
constexpr int kFirstLegalCol = 0;
constexpr int kFirstXBytes = 0;                     // 0 bytes
constexpr int kNegX1Bytes = -1 * kStep;             // -4 bytes
constexpr int kNegX2Bytes = -2 * kStep;             // -8 bytes
constexpr int kValidY = 1;
constexpr int kValidLayer = 1;
constexpr uint32_t kValidWriteVal = 0x6C73D45Fu;
constexpr uint32_t kOobWriteVal = 0xB7A69584u;

__host__ __device__ static constexpr uint32_t seed_word(int x, int y, int layer) {
  return 0xF1000000u | (uint32_t(layer) << 16) | (uint32_t(y) << 8) | uint32_t(x);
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
  surf2DLayeredwrite(kValidWriteVal, surf, kFirstXBytes, kValidY, kValidLayer, cudaBoundaryModeZero);
  if (mode_id == 1) {
    surf2DLayeredwrite(kOobWriteVal, surf, kNegX1Bytes, kValidY, kValidLayer, cudaBoundaryModeZero);
    surf2DLayeredwrite(kOobWriteVal, surf, kNegX2Bytes, kValidY, kValidLayer, cudaBoundaryModeZero);
  } else if (mode_id == 2) {
    surf2DLayeredwrite(kOobWriteVal, surf, kNegX1Bytes, kValidY, kValidLayer, cudaBoundaryModeClamp);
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
  else if (std::strcmp(mode_case, "zero_neg_x_write") == 0) mode_id = 1;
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

  const int target_idx = (kValidLayer * kHeight + kValidY) * kWidth + kFirstLegalCol;
  std::printf("case=%s cuda_err=0 (cudaSuccess) dims=%dx%dx%d first_x_bytes=%d neg1_x_bytes=%d "
              "neg2_x_bytes=%d y=%d layer=%d target_word=%08x ",
              mode_case, kWidth, kHeight, kLayers, kFirstXBytes, kNegX1Bytes, kNegX2Bytes,
              kValidY, kValidLayer, host_buf[target_idx]);
  print_words("payload", host_buf);
  std::printf("\n");

  cudaDestroySurfaceObject(surf);
  cudaFreeArray(arr);
  return 0;
}
