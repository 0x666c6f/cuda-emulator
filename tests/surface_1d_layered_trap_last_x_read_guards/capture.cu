#include <cuda_runtime.h>

#include <array>
#include <cstdio>
#include <cstdlib>

constexpr int width = 3;
constexpr int layers = 3;
using Backing = std::array<uint4, width * layers>;
static_assert(sizeof(Backing) == 144);

static void check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "%s: %s (%d)\n", operation, cudaGetErrorString(status), int(status));
  std::exit(1);
}

__global__ void read(cudaSurfaceObject_t surface, int layer, uint4* words) {
  surf1DLayeredread(words, surface, 32, layer, cudaBoundaryModeTrap);
}

static void copy(cudaArray_t array, Backing& host, cudaMemcpyKind direction) {
  cudaMemcpy3DParms params{};
  const auto pointer = make_cudaPitchedPtr(host.data(), width * sizeof(uint4), width, 1);
  params.extent = make_cudaExtent(width, 1, layers);
  params.kind = direction;
  if (direction == cudaMemcpyHostToDevice) {
    params.srcPtr = pointer;
    params.dstArray = array;
  } else {
    params.srcArray = array;
    params.dstPtr = pointer;
  }
  check(cudaMemcpy3D(&params), "copy layered backing");
}

int main() {
  for (int layer : {1, 2}) {
    Backing seed{};
    if (std::fread(seed.data(), 1, sizeof seed, stdin) != sizeof seed) return 2;
    auto desc = cudaCreateChannelDesc<uint4>();
    cudaArray_t array = nullptr;
    check(cudaMalloc3DArray(&array, &desc, make_cudaExtent(width, 0, layers),
                           cudaArrayLayered | cudaArraySurfaceLoadStore), "allocate layered array");
    cudaResourceDesc resource{};
    resource.resType = cudaResourceTypeArray;
    resource.res.array.array = array;
    cudaSurfaceObject_t surface = 0;
    check(cudaCreateSurfaceObject(&surface, &resource), "create surface");

    copy(array, seed, cudaMemcpyHostToDevice);
    uint4* device_words = nullptr;
    check(cudaMalloc(&device_words, sizeof(uint4)), "allocate read result");
    read<<<1, 1>>>(surface, layer, device_words);
    check(cudaGetLastError(), "launch Trap read");
    check(cudaDeviceSynchronize(), "complete Trap read");

    Backing result{};
    copy(array, result, cudaMemcpyDeviceToHost);
    uint4 words{};
    check(cudaMemcpy(&words, device_words, sizeof words, cudaMemcpyDeviceToHost), "copy read result");
    if (std::fwrite(&words, 1, sizeof words, stdout) != sizeof words ||
        std::fwrite(result.data(), 1, sizeof result, stdout) != sizeof result) return 3;
    check(cudaFree(device_words), "free read result");
    check(cudaDestroySurfaceObject(surface), "destroy surface");
    check(cudaFreeArray(array), "free layered array");
  }
  if (std::getc(stdin) != EOF) return 2;
  return std::fflush(stdout) != 0;
}
