// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <thread>

static void check(CUresult status) {
  if (status != CUDA_SUCCESS) {
    std::fprintf(stderr, "setup failed: %d\n", status);
    std::exit(2);
  }
}

static void device(const char* label) {
  CUdevice out = -1;
  const auto status = cuCtxGetDevice(&out);
  std::printf("%s %d device=%d\n", label, status, out);
}

int main() {
  check(cuInit(0));
  CUdevice dev;
  check(cuDeviceGet(&dev, 0));
  CUcontext survivor, doomed;
  check(cuCtxCreate(&survivor, nullptr, 0, dev));
  check(cuCtxCreate(&doomed, nullptr, 0, dev));

  std::promise<void> current, destroyed;
  auto ready = current.get_future(), proceed = destroyed.get_future();
  std::thread worker([&] {
    device("no_context");
    std::printf("synchronize_no_context %d\n", cuCtxSynchronize());
    check(cuCtxPushCurrent(survivor));
    check(cuCtxPushCurrent(doomed));
    device("before_destroy");
    current.set_value();
    proceed.wait();
    std::printf("synchronize_destroyed %d\n", cuCtxSynchronize());
    CUcontext out = nullptr;
    auto status = cuCtxGetCurrent(&out);
    std::printf("current_after_destroy %d same=%d\n", status, out == doomed);
    status = cuCtxPopCurrent(&out);
    std::printf("pop_after_destroy %d same=%d\n", status, out == doomed);
    device("restored_context");
    std::printf("synchronize_restored %d\n", cuCtxSynchronize());
  });
  ready.wait();
  check(cuCtxDestroy(doomed));
  destroyed.set_value();
  worker.join();
  device("destroyer_context");
  check(cuCtxDestroy(survivor));
}
