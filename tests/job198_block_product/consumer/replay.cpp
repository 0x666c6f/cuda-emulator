// SPDX-License-Identifier: Apache-2.0
#include "validator.h"
#include "runtime_state.h"
#include <cstdio>
#include <cstring>

namespace {
unsigned accepted;

cudaError_t submit(dim3 block) {
  const launch_validation::Kernel kernel;
  const auto status = static_cast<cudaError_t>(kernel.validate(1, block, 0));
  if (status != cudaSuccess) return emu::rt::record_error(status);
  ++accepted;
  return status;
}

cudaError_t submit_extended(const cudaLaunchConfig_t &config) {
  const launch_validation::Kernel kernel;
  const auto status = static_cast<cudaError_t>(
      kernel.validate(config.gridDim, config.blockDim, config.dynamicSmemBytes));
  if (status != cudaSuccess) return emu::rt::record_error(status);
  ++accepted;
  return status;
}

void record(const char *test, const char *path, cudaError_t returned, bool wrong_order) {
  cudaError_t peek, taken;
  if (wrong_order) {
    taken = emu::rt::take_last_error();
    peek = emu::rt::peek_last_error();
  } else {
    peek = emu::rt::peek_last_error();
    taken = emu::rt::take_last_error();
  }
  const auto cleared = emu::rt::peek_last_error();
  const auto synced = cudaDeviceSynchronize();
  std::printf("%s %s %d %d %d %d %d\n", test, path, int(returned), int(peek), int(taken),
              int(cleared), int(synced));
}

void check(const char *name, dim3 block, bool wrong_order) {
  cudaLaunchConfig_t config{};
  config.gridDim = 1;
  config.blockDim = block;
  submit(block);
  record(name, "syntax", emu::rt::peek_last_error(), wrong_order);
  record(name, "basic", submit(block), wrong_order);
  record(name, "extended", submit_extended(config), wrong_order);
}
}

int main(int argc, char **argv) {
  const bool wrong_order = argc == 2 && std::strcmp(argv[1], "--take-before-peek") == 0;
  if (argc != 1 && !wrong_order) return 2;
  check("product-max", {8, 8, 16}, wrong_order);
  if (accepted != 3) return 3;
  check("block-product", {33, 32, 1}, wrong_order);
  return accepted == 3 ? 0 : 4;
}
