// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include "../../emu/captured_codes.h"
#include <cstdio>
#include <cstdlib>
#include <type_traits>

constexpr int capacity = 512;
struct Text {
  int is_null;
  int length;
  unsigned char bytes[capacity];
};

struct Result {
  Text name;
  Text description;
};

__device__ void save(const char *source, Text &out) {
  out.is_null = source == nullptr;
  out.length = 0;
  if (!source) return;
  for (int i = 0; i < capacity; ++i) {
    const auto byte = static_cast<unsigned char>(source[i]);
    if (byte == 0) {
      out.length = i;
      return;
    }
    out.bytes[i] = byte;
  }
  out.length = -1;
}

__global__ void capture(const int *codes, Result *results, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const auto code = static_cast<cudaError_t>(codes[index]);
  static_assert(std::is_same_v<decltype(cudaGetErrorName(code)), const char *>);
  static_assert(std::is_same_v<decltype(cudaGetErrorString(code)), const char *>);
  save(cudaGetErrorName(code), results[index].name);
  save(cudaGetErrorString(code), results[index].description);
}

static void require(cudaError_t status, const char *action) {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "%s returned %d\n", action, int(status));
  std::exit(2);
}

static void print(const Text &text) {
  if (text.length < 0 || text.length >= capacity) {
    std::fputs("String exceeded capture capacity\n", stderr);
    std::exit(3);
  }
  std::printf("\t%d\t%d\t", text.is_null, text.length);
  for (int i = 0; i < text.length; ++i) std::printf("%02x", unsigned(text.bytes[i]));
}

int main() {
  require(cudaSetDevice(0), "select device");
  cudaDeviceProp property{};
  require(cudaGetDeviceProperties(&property, 0), "read device properties");
  if (property.major != 12 || property.minor != 1) return 4;
  constexpr int count = sizeof(captured_codes) / sizeof(captured_codes[0]);
  int *device_codes = nullptr;
  Result *device_results = nullptr;
  Result results[count]{};
  require(cudaMalloc(&device_codes, sizeof(captured_codes)), "allocate codes");
  require(cudaMalloc(&device_results, sizeof(results)), "allocate results");
  require(cudaMemcpy(device_codes, captured_codes, sizeof(captured_codes), cudaMemcpyHostToDevice), "upload codes");
  capture<<<(count + 31) / 32, 32>>>(device_codes, device_results, count);
  require(cudaGetLastError(), "submit capture");
  require(cudaDeviceSynchronize(), "complete capture");
  require(cudaMemcpy(results, device_results, sizeof(results), cudaMemcpyDeviceToHost), "download results");
  std::puts("code\tname_null\tname_length\tname_hex\tstring_null\tstring_length\tstring_hex");
  for (int i = 0; i < count; ++i) {
    std::printf("%d", captured_codes[i]);
    print(results[i].name);
    print(results[i].description);
    std::putchar('\n');
  }
  require(cudaFree(device_results), "release results");
  require(cudaFree(device_codes), "release codes");
}
