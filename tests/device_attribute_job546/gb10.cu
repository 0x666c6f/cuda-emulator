// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cuda_device_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

struct Result {
  cudaError_t status;
  int value;
};

__global__ void query_attribute(Result *result, cudaDeviceAttr attribute, int sentinel) {
  using Query = cudaError_t (CUDARTAPI *)(int *, cudaDeviceAttr, int);
  static_assert(std::is_same_v<decltype(static_cast<Query>(&cudaDeviceGetAttribute)), Query>);
  int value = sentinel;
  const auto status = cudaDeviceGetAttribute(&value, attribute, 0);
  *result = {status, value};
}

static void require(cudaError_t status, const char *action) {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "%s returned %d\n", action, int(status));
  std::exit(2);
}

int main(int argc, char **argv) {
  if (argc != 2) return 4;
  require(cudaSetDevice(0), "select GB10");
  cudaDeviceProp property{};
  require(cudaGetDeviceProperties(&property, 0), "confirm GB10 architecture");
  if (property.major != 12 || property.minor != 1) return 3;

  struct Case { cudaDeviceAttr id; int sentinel; };
  constexpr Case cases[] = {
      {cudaDevAttrMaxThreadsPerBlock, -11},
      {cudaDevAttrWarpSize, -22},
      {cudaDevAttrComputeCapabilityMajor, -33},
      {cudaDevAttrComputeCapabilityMinor, -44},
  };
  static_assert(cudaDevAttrMaxThreadsPerBlock == 1 && cudaDevAttrWarpSize == 10 &&
                cudaDevAttrComputeCapabilityMajor == 75 && cudaDevAttrComputeCapabilityMinor == 76);
  Result *device_result = nullptr;
  require(cudaMalloc(&device_result, sizeof(Result)), "allocate query output");
  std::puts("attribute\tdevice\tstatus\tvalue");
  auto *host = std::fopen(argv[1], "w");
  if (!host) return 4;
  std::fputs("attribute\tdevice\tstatus\tvalue\n", host);
  for (const auto &test : cases) {
    int value = test.sentinel;
    const auto host_status = cudaDeviceGetAttribute(&value, test.id, 0);
    std::fprintf(host, "%d\t0\t%d\t%d\n", int(test.id), int(host_status), value);

    query_attribute<<<1, 1>>>(device_result, test.id, test.sentinel);
    require(cudaDeviceSynchronize(), "complete device query");
    Result result{};
    require(cudaMemcpy(&result, device_result, sizeof result, cudaMemcpyDeviceToHost), "copy query result");
    std::printf("%d\t0\t%d\t%d\n", int(test.id), int(result.status), result.value);
  }
  require(cudaFree(device_result), "free query output");
  return std::fclose(host) == 0 ? 0 : 5;
}
