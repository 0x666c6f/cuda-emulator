// SPDX-License-Identifier: Apache-2.0
#include "model.h"
#include "runtime_state.h"
#include "cuda_runtime_api.h"
#include <cstdio>
#include <cstring>

static int consume(cluster_test::Status status) {
  emu::rt::record_error(static_cast<cudaError_t>(status));
  return int(emu::rt::take_last_error());
}

static void record(int width, bool wrong_width) {
  const cluster_test::Kernel kernel{0};
  const cluster_test::Validator validator;
  const cluster_test::Config config{width, -1, 32, 2 * width, 0};

  int potential = -99, active = -99;
  const auto p_status = validator.potential(kernel, config, potential);
  const int p_last = consume(p_status);
  auto active_config = config;
  if (wrong_width && width == 8) active_config.width = 4;
  const auto a_status = validator.active(kernel, active_config, active);
  const int a_last = consume(a_status);
  const auto launch = validator.launch(kernel, config);
  const int launch_last = consume(launch);
  const auto sync = cudaDeviceSynchronize();

  std::printf("case portable width=%d mode=-1 threads=32 grid=%d smem=0 "
              "potential=%d,%d,%d active=%d,%d,%d launch=%d,%d sync=%d\n",
              width, config.grid, int(p_status), p_last, potential,
              int(a_status), a_last, active, int(launch), launch_last, int(sync));
}

int main(int argc, char **argv) {
  const bool wrong_width = argc == 2 && std::strcmp(argv[1], "--wrong-width") == 0;
  if (argc != 1 && !wrong_width) return 2;
  record(8, wrong_width);
  record(9, wrong_width);
}
