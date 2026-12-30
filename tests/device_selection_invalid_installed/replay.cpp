// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
  const bool wrong_state = argc == 2 && std::strcmp(argv[1], "--wrong-state") == 0;
  if (argc != 1 && !wrong_state) return 2;

  int selected = -1;
  const auto set_valid = cudaSetDevice(0);
  if (cudaGetDevice(&selected) != cudaSuccess || selected != 0) return 3;

  const auto set_invalid = cudaSetDevice(1);
  int current = -1;
  const auto readback = cudaGetDevice(&current);

  // Simulate the invalid ordinal becoming current, without changing its status.
  if (wrong_state) current = 1;
  std::printf("%d %d %d %d\n", int(set_valid), int(set_invalid), int(readback), current);
  return 0;
}
