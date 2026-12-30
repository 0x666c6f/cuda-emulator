// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>
#include <cstdlib>

static void check(CUresult status) {
  if (status != CUDA_SUCCESS) {
    std::fprintf(stderr, "setup failed: %d\n", status);
    std::exit(2);
  }
}

static CUcontext a, b;
static const char* name(CUcontext ctx) {
  if (!ctx) return "none";
  if (ctx == a) return "a";
  if (ctx == b) return "b";
  return "guard";
}

static void current(const char* label) {
  CUcontext ctx = nullptr;
  auto status = cuCtxGetCurrent(&ctx);
  std::printf("%s %d %s\n", label, status, name(ctx));
}

int main() {
  check(cuInit(0));
  CUdevice device;
  check(cuDeviceGet(&device, 0));
  check(cuCtxCreate(&a, nullptr, 0, device));
  check(cuCtxCreate(&b, nullptr, 0, device));
  current("created");
  check(cuCtxSetCurrent(nullptr));
  current("cleared_once");
  check(cuCtxPushCurrent(b));
  std::printf("null_output %d\n", cuCtxPopCurrent(nullptr));
  current("after_null_output");
  check(cuCtxSetCurrent(nullptr));
  current("cleared_twice");
  CUcontext out = a;
  const auto empty = cuCtxPopCurrent(&out);
  std::printf("empty_pop %d %s\n", empty, name(out));
  check(cuCtxPushCurrent(a));
  check(cuCtxPushCurrent(b));
  check(cuCtxPushCurrent(b));
  check(cuCtxDestroy(b));
  current("after_destroy_duplicate");
  out = nullptr;
  const auto pop = cuCtxPopCurrent(&out);
  std::printf("pop_after_destroy %d %s\n", pop, name(out));
  current("after_pop");
  check(cuCtxDestroy(a));
}
