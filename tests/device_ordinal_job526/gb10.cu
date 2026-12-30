// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cuda_device_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

struct Result {
  cudaError_t device_status;
  int device;
  cudaError_t count_status;
  int count;
};

__global__ void query_device(Result *result) {
  int device = -99;
  int count = -77;
  static_assert(std::is_same_v<decltype(cudaGetDevice(&device)), cudaError_t>);
  static_assert(std::is_same_v<decltype(cudaGetDeviceCount(&count)), cudaError_t>);
  const auto device_status = cudaGetDevice(&device);
  const auto count_status = cudaGetDeviceCount(&count);
  *result = {device_status, device, count_status, count};
}

static void require(cudaError_t status, const char *action) {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "%s returned %d\n", action, int(status));
  std::exit(2);
}

static void print(FILE *trace, const char *api, cudaError_t status, int value) {
  std::fprintf(trace, "%s\t%d\t%d\n", api, int(status), value);
}

int main(int argc, char **argv) {
  if (argc != 2) return 3;
  auto *host = std::fopen(argv[1], "w");
  if (!host) return 3;
  require(cudaSetDevice(0), "select device");
  cudaDeviceProp property{};
  require(cudaGetDeviceProperties(&property, 0), "read device properties");
  if (property.major != 12 || property.minor != 1) return 4;
  int host_device = -99, host_count = -77;
  const auto host_device_status = cudaGetDevice(&host_device);
  const auto host_count_status = cudaGetDeviceCount(&host_count);
  std::fputs("api\tstatus\tvalue\n", host);
  print(host, "cudaGetDevice", host_device_status, host_device);
  print(host, "cudaGetDeviceCount", host_count_status, host_count);
  if (std::fclose(host) != 0) return 5;
  Result *device_result = nullptr;
  Result observed{};
  require(cudaMalloc(&device_result, sizeof observed), "allocate query output");
  query_device<<<1, 1>>>(device_result);
  require(cudaDeviceSynchronize(), "complete device queries");
  require(cudaMemcpy(&observed, device_result, sizeof observed, cudaMemcpyDeviceToHost), "copy query results");
  require(cudaFree(device_result), "free query output");
  std::puts("api\tstatus\tvalue");
  print(stdout, "cudaGetDevice", observed.device_status, observed.device);
  print(stdout, "cudaGetDeviceCount", observed.count_status, observed.count);
}
