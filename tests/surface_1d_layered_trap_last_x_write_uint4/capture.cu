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

__global__ void store(cudaSurfaceObject_t surface, int layer) {
  const uint4 value = make_uint4(0x11a2b3c4u, 0x22d5e6f7u, 0x3308192au, 0x443b4c5du);
  surf1DLayeredwrite(value, surface, 32, layer, cudaBoundaryModeTrap);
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
  Backing seed{};
  if (std::fread(seed.data(), 1, sizeof seed, stdin) != sizeof seed || std::getc(stdin) != EOF)
    return 2;
  for (int layer : {2, 1}) {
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
    store<<<1, 1>>>(surface, layer);
    check(cudaGetLastError(), "launch Trap write");
    check(cudaDeviceSynchronize(), "complete Trap write");
    Backing result{};
    copy(array, result, cudaMemcpyDeviceToHost);
    if (std::fwrite(result.data(), 1, sizeof result, stdout) != sizeof result) return 3;
    check(cudaDestroySurfaceObject(surface), "destroy surface");
    check(cudaFreeArray(array), "free layered array");
  }
  return std::fflush(stdout) != 0;
}
