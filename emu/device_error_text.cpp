// SPDX-License-Identifier: Apache-2.0
#include "captured_codes.h"
#include "cuda_emu.h"

namespace {
bool running_device_lane() {
  const auto *lane = emu::B.cur;
  return lane && lane->state == emu::RUN;
}

void require_captured_code(cudaError_t code) {
  for (const int captured : captured_codes) {
    if (captured == static_cast<int>(code)) return;
  }
  emu::stop("device error text outside the captured GB10 inputs");
}
}

extern "C" const char *CUDARTAPI __real_cudaGetErrorName(cudaError_t);
extern "C" const char *CUDARTAPI __real_cudaGetErrorString(cudaError_t);

extern "C" const char *CUDARTAPI __wrap_cudaGetErrorName(cudaError_t code) {
  if (running_device_lane()) require_captured_code(code);
  return __real_cudaGetErrorName(code);
}

extern "C" const char *CUDARTAPI __wrap_cudaGetErrorString(cudaError_t code) {
  if (running_device_lane()) {
    require_captured_code(code);
#ifdef SEED_WRONG_DEVICE_STRING
    if (code == cudaErrorUnknown) return "unknown erroz";
#endif
  }
  return __real_cudaGetErrorString(code);
}
