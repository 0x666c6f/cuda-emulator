// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstring>

int main() {
  cudaStream_t stream = nullptr;
  if (cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, -999) != cudaSuccess) {
    std::fputs("Stream creation failed\n", stderr);
    return 2;
  }

  int output[] = {173, 999, 257};
  int before[3];
  std::memcpy(before, output, sizeof output);
  const auto status = cudaStreamGetPriority(stream, &output[1]);
  const bool left_guard = std::memcmp(&before[0], &output[0], sizeof(int)) == 0;
  const bool right_guard = std::memcmp(&before[2], &output[2], sizeof(int)) == 0;
  if (cudaStreamDestroy(stream) != cudaSuccess) {
    std::fputs("Stream cleanup failed\n", stderr);
    return 3;
  }

  std::printf("%d %d %d %d\n", int(status), output[1], int(left_guard), int(right_guard));
}
