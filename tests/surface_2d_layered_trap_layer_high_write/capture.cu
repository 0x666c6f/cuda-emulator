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
constexpr int kValidCol = 1;                        // 0 <= 1 < 3
constexpr int kValidXBytes = kValidCol * kStep;     // 4 bytes
constexpr int kValidY = 1;                          // 0 <= 1 < 2
constexpr int kLastLegalLayer = kLayers - 1;        // 2
constexpr int kHighOobLayer = kLayers;              // 3 (first illegal high layer)
constexpr uint32_t kWriteVal = 0x2C07DF91u;

__host__ __device__ static constexpr uint32_t seed_word(int x, int y, int layer) {
  return 0x55000000u | (uint32_t(layer) << 16) | (uint32_t(y) << 8) | uint32_t(x);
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
  if (mode_id == 0) {
    surf2DLayeredwrite(kWriteVal, surf, kValidXBytes, kValidY, kLastLegalLayer, cudaBoundaryModeTrap);
  } else if (mode_id == 1) {
    surf2DLayeredwrite(kWriteVal, surf, kValidXBytes, kValidY, kHighOobLayer, cudaBoundaryModeTrap);
  } else if (mode_id == 2) {
    surf2DLayeredwrite(kWriteVal, surf, kValidXBytes, kValidY, kHighOobLayer, cudaBoundaryModeClamp);
  } else {
    surf2DLayeredwrite(kWriteVal, surf, kValidXBytes, kValidY, kHighOobLayer, cudaBoundaryModeZero);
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
  if (std::strcmp(mode_case, "baseline") == 0) mode_id = 0;
  else if (std::strcmp(mode_case, "trap_write") == 0) mode_id = 1;
  else if (std::strcmp(mode_case, "clamp_write_control") == 0) mode_id = 2;
  else if (std::strcmp(mode_case, "zero_write_control") == 0) mode_id = 3;
  else {
    std::fprintf(stderr, "unknown case: %s\n", mode_case);
    return 2;
  }

  cudaChannelFormatDesc desc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
  cudaArray_t arr = nullptr;
  cudaError_t err = cudaMalloc3DArray(&arr, &desc, make_cudaExtent(kWidth, kHeight, kLayers),
                                      cudaArrayLayered | cudaArraySurfaceLoadStore);
  if (err != cudaSuccess) {
    std::fprintf(stderr, "cudaMalloc3DArray failed: %d (%s)\n", int(err), cudaGetErrorName(err));
    return 10;
  }
  cudaResourceDesc res{};
  res.resType = cudaResourceTypeArray;
  res.res.array.array = arr;
  cudaSurfaceObject_t surf = 0;
  err = cudaCreateSurfaceObject(&surf, &res);
  if (err != cudaSuccess) {
    std::fprintf(stderr, "cudaCreateSurfaceObject failed: %d (%s)\n", int(err), cudaGetErrorName(err));
    return 11;
  }

  seed_kernel<<<1, 32>>>(surf);
  err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    std::fprintf(stderr, "seed_kernel failed: %d (%s)\n", int(err), cudaGetErrorName(err));
    return 14;
  }

  probe_write_kernel<<<1, 32>>>(surf, mode_id);
  err = cudaDeviceSynchronize();
  if (err == cudaErrorIllegalAddress) {
    std::printf("case=%s cuda_err=%d (%s) rc=70\n", mode_case, int(err), cudaGetErrorName(err));
    return 70;
  }
  if (err != cudaSuccess) {
    std::printf("case=%s cuda_err=%d (%s)\n", mode_case, int(err), cudaGetErrorName(err));
    return 15;
  }

  std::array<uint32_t, kCells> host_buf{};
  cudaMemcpy3DParms cp{};
  cp.srcArray = arr;
  cp.dstPtr = make_cudaPitchedPtr(host_buf.data(), kWidth * sizeof(uint32_t), kWidth, kHeight);
  cp.extent = make_cudaExtent(kWidth, kHeight, kLayers);
  cp.kind = cudaMemcpyDeviceToHost;
  if (cudaMemcpy3D(&cp) != cudaSuccess) return 17;

  const int queried_layer = (mode_id == 0) ? kLastLegalLayer : kHighOobLayer;
  const int target_idx = (kLastLegalLayer * kHeight + kValidY) * kWidth + kValidCol;
  std::printf("case=%s cuda_err=0 (cudaSuccess) dims=%dx%dx%d x_bytes=%d y=%d last_legal_layer=%d "
              "queried_layer=%d target_word=%08x ",
              mode_case, kWidth, kHeight, kLayers, kValidXBytes, kValidY,
              kLastLegalLayer, queried_layer, host_buf[target_idx]);
  print_words("payload", host_buf);
  std::printf("\n");

  cudaDestroySurfaceObject(surf);
  cudaFreeArray(arr);
  return 0;
}
