// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime_api.h>
#include <cstdio>

int main() {
  int runtime[] = {173, -1, 257};
  int driver[] = {389, -2, 541};

  const auto runtime_null = cudaRuntimeGetVersion(nullptr);
  const auto driver_null = cudaDriverGetVersion(nullptr);
  const bool untouched = runtime[1] == -1 && driver[1] == -2;

  const auto runtime_valid = cudaRuntimeGetVersion(&runtime[1]);
  const auto driver_valid = cudaDriverGetVersion(&driver[1]);
  const bool guards = runtime[0] == 173 && runtime[2] == 257 &&
                      driver[0] == 389 && driver[2] == 541;

  std::printf("%d %d %d\n", int(runtime_null), int(runtime_valid), runtime[1]);
  std::printf("%d %d %d\n", int(driver_null), int(driver_valid), driver[1]);
  std::printf("%d %d\n", int(untouched), int(guards));
}
