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
constexpr int kLastLegalXBytes = (kWidth - 1) * kStep;  // 8 bytes
constexpr int kHighOobXBytes = kWidth * kStep;          // 12 bytes
constexpr int kValidY = 0;
constexpr int kValidLayer = 1;

__host__ __device__ static constexpr uint32_t seed_word(int x, int y, int layer) {
  return 0xCA000000u | (uint32_t(layer) << 16) | (uint32_t(y) << 8) | uint32_t(x);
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
    surf2DLayeredread(&out[0], surf, kLastLegalXBytes, kValidY, kValidLayer, cudaBoundaryModeTrap);
    out[1] = surf2DLayeredread<uint32_t>(surf, kLastLegalXBytes, kValidY, kValidLayer, cudaBoundaryModeTrap);
  } else if (mode_id == 1) {
    surf2DLayeredread(&out[0], surf, kHighOobXBytes, kValidY, kValidLayer, cudaBoundaryModeTrap);
  } else if (mode_id == 2) {
    out[1] = surf2DLayeredread<uint32_t>(surf, kHighOobXBytes, kValidY, kValidLayer, cudaBoundaryModeTrap);
  } else if (mode_id == 3) {
    surf2DLayeredread(&out[0], surf, kHighOobXBytes, kValidY, kValidLayer, cudaBoundaryModeClamp);
    out[1] = surf2DLayeredread<uint32_t>(surf, kHighOobXBytes, kValidY, kValidLayer, cudaBoundaryModeClamp);
  } else {
    surf2DLayeredread(&out[0], surf, kHighOobXBytes, kValidY, kValidLayer, cudaBoundaryModeZero);
    out[1] = surf2DLayeredread<uint32_t>(surf, kHighOobXBytes, kValidY, kValidLayer, cudaBoundaryModeZero);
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
  else if (std::strcmp(mode_case, "trap_read_ptr") == 0) mode_id = 1;
  else if (std::strcmp(mode_case, "trap_read_val") == 0) mode_id = 2;
  else if (std::strcmp(mode_case, "clamp_substitution") == 0) mode_id = 3;
  else if (std::strcmp(mode_case, "zero_substitution") == 0) mode_id = 4;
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
  uint32_t* d_out = nullptr;
  err = cudaMalloc(&d_out, 2 * sizeof(uint32_t));
  if (err != cudaSuccess) return 12;
  const uint32_t sentinel[2] = {0xCAFEBABEu, 0xCAFEBABEu};
  if (cudaMemcpy(d_out, sentinel, sizeof(sentinel), cudaMemcpyHostToDevice) != cudaSuccess) return 13;

  seed_kernel<<<1, 32>>>(surf);
  err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    std::fprintf(stderr, "seed_kernel failed: %d (%s)\n", int(err), cudaGetErrorName(err));
    return 14;
  }

  probe_kernel<<<1, 32>>>(surf, mode_id, d_out);
  err = cudaDeviceSynchronize();
  if (err == cudaErrorIllegalAddress) {
    std::printf("case=%s cuda_err=%d (%s) rc=70\n", mode_case, int(err), cudaGetErrorName(err));
    return 70;
  }
  if (err != cudaSuccess) {
    std::printf("case=%s cuda_err=%d (%s)\n", mode_case, int(err), cudaGetErrorName(err));
    return 15;
  }

  uint32_t h_out[2] = {0, 0};
  if (cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost) != cudaSuccess) return 16;

  std::array<uint32_t, kCells> host_buf{};
  cudaMemcpy3DParms cp{};
  cp.srcArray = arr;
  cp.dstPtr = make_cudaPitchedPtr(host_buf.data(), kWidth * sizeof(uint32_t), kWidth, kHeight);
  cp.extent = make_cudaExtent(kWidth, kHeight, kLayers);
  cp.kind = cudaMemcpyDeviceToHost;
  if (cudaMemcpy3D(&cp) != cudaSuccess) return 17;

  const int queried_x_bytes = (mode_id == 0) ? kLastLegalXBytes : kHighOobXBytes;
  std::printf("case=%s cuda_err=0 (cudaSuccess) dims=%dx%dx%d last_legal_x_bytes=%d queried_x_bytes=%d "
              "y=%d layer=%d out_ptr=%08x out_val=%08x ",
              mode_case, kWidth, kHeight, kLayers, kLastLegalXBytes, queried_x_bytes,
              kValidY, kValidLayer, h_out[0], h_out[1]);
  print_words("payload", host_buf);
  std::printf("\n");

  cudaFree(d_out);
  cudaDestroySurfaceObject(surf);
  cudaFreeArray(arr);
  return 0;
}
