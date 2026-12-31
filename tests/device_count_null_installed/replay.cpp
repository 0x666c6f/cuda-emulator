// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime_api.h>
#include <cstdio>

int main() {
  const auto refusal = cudaGetDeviceCount(nullptr);
  int count = -1;
  const auto valid = cudaGetDeviceCount(&count);
  std::printf("%d %d %d\n", int(refusal), int(valid), count);
}
