// GB10 capture: 1D cudaBoundaryModeZero reads at negative X. Compiled unchanged with nvcc -arch=sm_121a.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr int kWidth = 6;
constexpr int kStep = int(sizeof(uint32_t));
constexpr int kProbes = 4;
// First legal byte, first negative aligned word, one word farther, and INT_MIN.
__constant__ int kProbeX[kProbes] = {0, -4, -8, int(0x80000000u)};

__host__ __device__ constexpr uint32_t seed_word(int x) { return 0xA1D00000u | uint32_t(x); }

__global__ void seed_kernel(cudaSurfaceObject_t surf) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  for (int x = 0; x < kWidth; ++x) surf1Dwrite(seed_word(x), surf, x * kStep, cudaBoundaryModeTrap);
}

__global__ void probe_kernel(cudaSurfaceObject_t surf, uint32_t* out, int use_clamp) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  for (int i = 0; i < kProbes; ++i) {
    uint32_t ptr = 0xDEADBEEFu;
    if (use_clamp) {
      surf1Dread(&ptr, surf, kProbeX[i], cudaBoundaryModeClamp);
      out[2 * i + 1] = surf1Dread<uint32_t>(surf, kProbeX[i], cudaBoundaryModeClamp);
    } else {
      surf1Dread(&ptr, surf, kProbeX[i], cudaBoundaryModeZero);
      out[2 * i + 1] = surf1Dread<uint32_t>(surf, kProbeX[i], cudaBoundaryModeZero);
    }
    out[2 * i] = ptr;
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  int use_clamp;
  if (!std::strcmp(argv[1], "baseline")) use_clamp = 0;
  else if (!std::strcmp(argv[1], "clamp_substitution")) use_clamp = 1;
  else return 2;

  cudaChannelFormatDesc desc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
  cudaArray_t arr = nullptr;
  if (cudaMallocArray(&arr, &desc, kWidth, 0, cudaArraySurfaceLoadStore) != cudaSuccess) return 10;
  cudaResourceDesc res{};
  res.resType = cudaResourceTypeArray;
  res.res.array.array = arr;
  cudaSurfaceObject_t surf = 0;
  if (cudaCreateSurfaceObject(&surf, &res) != cudaSuccess) return 11;
  uint32_t* d_out = nullptr;
  if (cudaMalloc(&d_out, 2 * kProbes * sizeof(uint32_t)) != cudaSuccess) return 12;

  seed_kernel<<<1, 32>>>(surf);
  if (cudaDeviceSynchronize() != cudaSuccess) return 14;
  probe_kernel<<<1, 32>>>(surf, d_out, use_clamp);
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    std::printf("case=%s cuda_err=%d\n", argv[1], int(err));
    return 15;
  }
  uint32_t out[2 * kProbes]{};
  uint32_t payload[kWidth]{};
  if (cudaMemcpy(out, d_out, sizeof out, cudaMemcpyDeviceToHost) != cudaSuccess) return 16;
  if (cudaMemcpy2DFromArray(payload, sizeof payload, arr, 0, 0, sizeof payload, 1, cudaMemcpyDeviceToHost) != cudaSuccess) return 17;

  std::printf("case=%s cuda_err=0 width=%d", argv[1], kWidth);
  const char* names[kProbes] = {"x0", "xm4", "xm8", "xmin"};
  for (int i = 0; i < kProbes; ++i) std::printf(" %s_ptr=%08x %s_val=%08x", names[i], out[2 * i], names[i], out[2 * i + 1]);
  std::printf(" payload=");
  for (int i = 0; i < kWidth; ++i) std::printf("%s%08x", i ? "," : "", payload[i]);
  std::printf("\n");
  cudaFree(d_out);
  cudaDestroySurfaceObject(surf);
  cudaFreeArray(arr);
  return 0;
}
