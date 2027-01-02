// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstring>

int main() {
  unsigned int output[] = {173u, 999u, 257u};
  unsigned int before[3];
  std::memcpy(before, output, sizeof output);

  const auto status = cudaStreamGetFlags(nullptr, &output[1]);
  const bool left_guard = std::memcmp(&before[0], &output[0], sizeof(output[0])) == 0;
  const bool right_guard = std::memcmp(&before[2], &output[2], sizeof(output[2])) == 0;

  std::printf("%d %u %d %d\n", int(status), output[1], int(left_guard), int(right_guard));
}
