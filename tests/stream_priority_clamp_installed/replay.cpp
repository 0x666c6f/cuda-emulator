// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime_api.h>
#include <cstdio>

int main() {
  int least = 99;
  int greatest = 99;
  if (cudaDeviceGetStreamPriorityRange(&least, &greatest) != cudaSuccess ||
      greatest >= least) {
    std::fputs("Could not read the stream priority range\n", stderr);
    return 1;
  }
  std::printf("range %d %d\n", least, greatest);
  const int requests[] = {-999, greatest, least, 999};
  for (int request : requests) {
    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, request) != cudaSuccess ||
        stream == nullptr) {
      std::fprintf(stderr, "Stream creation failed for %d\n", request);
      return 2;
    }
    int output = 99;
    const auto query = cudaStreamGetPriority(stream, &output);
    const auto destroy = cudaStreamDestroy(stream);
    if (query != cudaSuccess || destroy != cudaSuccess) {
      std::fprintf(stderr, "Stream query or cleanup failed for %d\n", request);
      return 3;
    }
    std::printf("priority %d %d\n", request, output);
  }
}
