// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cuda_device_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

using Query = cudaError_t (CUDARTAPI *)(int *);

struct Result {
  cudaError_t status;
  int value;
};

__global__ void query_runtime_version(Result *result, int initial) {
  static_assert(std::is_same_v<decltype(static_cast<Query>(&cudaRuntimeGetVersion)), Query>);
  int value = initial;
  const auto status = cudaRuntimeGetVersion(&value);
  *result = {status, value};
}

static void require(cudaError_t status, const char *action) {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "%s returned %d\n", action, int(status));
  std::exit(2);
}

static bool write_result(FILE *file, int initial, const Result &result) {
  return std::fprintf(file, "%d\t%d\t%d\n", int(initial), int(result.status),
                      int(result.value)) >= 0;
}

int main(int argc, char **argv) {
  static_assert(std::is_same_v<decltype(static_cast<Query>(&cudaRuntimeGetVersion)), Query>);
  if (argc != 2) return 4;
  require(cudaSetDevice(0), "select device");
  cudaDeviceProp property{};
  require(cudaGetDeviceProperties(&property, 0), "read device properties");
  if (property.major != 12 || property.minor != 1) return 3;

  Result *device_result = nullptr;
  require(cudaMalloc(&device_result, sizeof(Result)), "allocate query output");
  auto *host = std::fopen(argv[1], "w");
  if (!host) return 4;
  if (std::fputs("initial\tstatus\tvalue\n", host) == EOF ||
      std::puts("initial\tstatus\tvalue") == EOF) return 4;

  constexpr int initial_values[] = {-1, -2};
  for (const auto initial : initial_values) {
    int host_value = initial;
    const auto host_status = cudaRuntimeGetVersion(&host_value);
    if (!write_result(host, initial, {host_status, host_value})) return 4;

    query_runtime_version<<<1, 1>>>(device_result, initial);
    require(cudaDeviceSynchronize(), "complete device query");
    Result result{};
    require(cudaMemcpy(&result, device_result, sizeof result, cudaMemcpyDeviceToHost), "copy query result");
    if (!write_result(stdout, initial, result)) return 4;
  }
  require(cudaFree(device_result), "free query output");
  const int host_status = std::fclose(host);
  return host_status == 0 && std::fflush(stdout) == 0 ? 0 : 4;
}
