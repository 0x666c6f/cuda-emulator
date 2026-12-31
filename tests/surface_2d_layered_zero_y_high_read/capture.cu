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
constexpr int kValidXBytes = 1 * kStep;             // 4 bytes (col 1)
constexpr int kLastLegalY = kHeight - 1;            // 1
constexpr int kHighY1 = kHeight;                    // 2 (y == height)
constexpr int kHighY2 = kHeight + 1;                // 3 (y == height + 1)
constexpr int kValidLayer = 2;

__host__ __device__ static constexpr uint32_t seed_word(int x, int y, int layer) {
  return 0xA3000000u | (uint32_t(layer) << 16) | (uint32_t(y) << 8) | uint32_t(x);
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

__global__ void probe_read_kernel(cudaSurfaceObject_t surf, uint32_t* out, int use_clamp) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  uint32_t v0 = 0xDEADBEEFu;
  surf2DLayeredread(&v0, surf, kValidXBytes, kLastLegalY, kValidLayer, cudaBoundaryModeZero);
  out[0] = v0;
  out[1] = surf2DLayeredread<uint32_t>(surf, kValidXBytes, kLastLegalY, kValidLayer, cudaBoundaryModeZero);
  uint32_t h1 = 0xDEADBEEFu;
  uint32_t h2 = 0xDEADBEEFu;
  if (!use_clamp) {
    surf2DLayeredread(&h1, surf, kValidXBytes, kHighY1, kValidLayer, cudaBoundaryModeZero);
    out[2] = h1;
    out[3] = surf2DLayeredread<uint32_t>(surf, kValidXBytes, kHighY1, kValidLayer, cudaBoundaryModeZero);
    surf2DLayeredread(&h2, surf, kValidXBytes, kHighY2, kValidLayer, cudaBoundaryModeZero);
    out[4] = h2;
    out[5] = surf2DLayeredread<uint32_t>(surf, kValidXBytes, kHighY2, kValidLayer, cudaBoundaryModeZero);
  } else {
    surf2DLayeredread(&h1, surf, kValidXBytes, kHighY1, kValidLayer, cudaBoundaryModeClamp);
    out[2] = h1;
    out[3] = surf2DLayeredread<uint32_t>(surf, kValidXBytes, kHighY1, kValidLayer, cudaBoundaryModeClamp);
    surf2DLayeredread(&h2, surf, kValidXBytes, kHighY2, kValidLayer, cudaBoundaryModeClamp);
    out[4] = h2;
    out[5] = surf2DLayeredread<uint32_t>(surf, kValidXBytes, kHighY2, kValidLayer, cudaBoundaryModeClamp);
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
  int use_clamp = -1;
  if (std::strcmp(mode_case, "baseline") == 0) use_clamp = 0;
  else if (std::strcmp(mode_case, "clamp_substitution") == 0) use_clamp = 1;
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

  uint32_t* d_out = nullptr;
  if (cudaMalloc(&d_out, 6 * sizeof(uint32_t)) != cudaSuccess) return 12;

  seed_kernel<<<1, 32>>>(surf);
  if (cudaDeviceSynchronize() != cudaSuccess) return 14;

  probe_read_kernel<<<1, 32>>>(surf, d_out, use_clamp);
  if (cudaDeviceSynchronize() != cudaSuccess) return 15;

  uint32_t h_out[6]{};
  if (cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost) != cudaSuccess) return 16;

  std::array<uint32_t, kCells> host_buf{};
  cudaMemcpy3DParms cp{};
  cp.srcArray = arr;
  cp.dstPtr = make_cudaPitchedPtr(host_buf.data(), kWidth * sizeof(uint32_t), kWidth, kHeight);
  cp.extent = make_cudaExtent(kWidth, kHeight, kLayers);
  cp.kind = cudaMemcpyDeviceToHost;
  if (cudaMemcpy3D(&cp) != cudaSuccess) return 17;

  std::printf("case=%s cuda_err=0 (cudaSuccess) dims=%dx%dx%d x_bytes=%d layer=%d last_y=%d "
              "high1_y=%d high2_y=%d last_ptr=%08x last_val=%08x high1_ptr=%08x "
              "high1_val=%08x high2_ptr=%08x high2_val=%08x ",
              mode_case, kWidth, kHeight, kLayers, kValidXBytes, kValidLayer,
              kLastLegalY, kHighY1, kHighY2,
              h_out[0], h_out[1], h_out[2], h_out[3], h_out[4], h_out[5]);
  print_words("payload", host_buf);
  std::printf("\n");

  cudaFree(d_out);
  cudaDestroySurfaceObject(surf);
  cudaFreeArray(arr);
  return 0;
}
