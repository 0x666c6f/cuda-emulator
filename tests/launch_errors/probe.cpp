// SPDX-License-Identifier: Apache-2.0
// Compile with nvcc -x cu for the hardware reference, GNU C++ for the isolated replay.
#include <cuda_runtime.h>
#include <cstdio>

#ifdef __CUDACC__
__global__ void empty() {}
using Status = cudaError_t;
static Status peek() { return cudaPeekAtLastError(); }
static Status take() { return cudaGetLastError(); }
static Status synchronize() { return cudaDeviceSynchronize(); }
static Status set_limit(int bytes) {
  return cudaFuncSetAttribute(empty, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
}
#else
#include "validator.h"
#include <cstring>
#include <stdexcept>

using launch_validation::Status;
static launch_validation::Kernel kernel;
static thread_local launch_validation::Errors errors;
static unsigned submitted;

static Status peek() { return errors.peek(); }
static Status take() { return errors.take(); }
static Status synchronize() { return errors.synchronize(); }
static Status set_limit(int bytes) { return errors.record(kernel.set_dynamic_limit(bytes)); }

static Status submit(dim3 grid, dim3 block, size_t smem) {
  return errors.submit(kernel.validate(grid, block, smem), [] {
    ++submitted;  // One invocation of the empty grid, independent of thread count.
    return Status::success;
  });
}

static Status extended(const cudaLaunchConfig_t &cfg) {
  if (cfg.stream || cfg.attrs || cfg.numAttrs)
    throw std::invalid_argument("the replay supports only the default stream and no attributes");
  return submit(cfg.gridDim, cfg.blockDim, cfg.dynamicSmemBytes);
}
#endif

static void record(const char *test, const char *path, Status returned) {
  auto seen = peek();
  auto taken = take();
  auto cleared = peek();
  auto synced = synchronize();
  std::printf("%s %s %d %d %d %d %d\n", test, path, int(returned), int(seen), int(taken), int(cleared), int(synced));
}

static void check(const char *test, dim3 grid, dim3 block, size_t smem = 0) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
#ifdef __CUDACC__
  const void *func = reinterpret_cast<const void *>(empty);
  empty<<<grid, block, smem>>>();
  record(test, "syntax", peek());
  record(test, "basic", cudaLaunchKernel(func, grid, block, nullptr, smem, nullptr));
  record(test, "extended", cudaLaunchKernelExC(&cfg, func, nullptr));
#else
  // Syntax exposes only last error. The two API paths return an immediate status.
  submit(grid, block, smem);
  record(test, "syntax", peek());
  record(test, "basic", submit(grid, block, smem));
  record(test, "extended", extended(cfg));
#endif
}

int main(int argc, char **argv) {
#ifndef __CUDACC__
  const bool seed = argc == 2 && !std::strcmp(argv[1], "--seed-extra-byte");
  if (seed) ++kernel.dynamic_limit;
  else if (argc != 1) return 2;
#endif
  check("single", 1, 1);
  check("partial", 1, 31);
  check("warp", 1, 32);
  check("block-max", 1, 1024);
  check("product-max", 1, {8, 8, 16});
  check("z-max", 1, {1, 1, 64});
  check("grid-x-zero", 0, 32);
  check("grid-y-zero", {1, 0, 1}, 32);
  check("grid-z-zero", {1, 1, 0}, 32);
  check("grid-x", {0x80000000u, 1, 1}, 32);
  check("grid-y", {1, 65536, 1}, 32);
  check("grid-z", {1, 1, 65536}, 32);
  check("block-x-zero", 1, 0);
  check("block-y-zero", 1, {1, 0, 1});
  check("block-z-zero", 1, {1, 1, 0});
  check("block-x", 1, 1025);
  check("block-y", 1, {1, 1025, 1});
  check("block-z", 1, {1, 1, 65});
  check("block-product", 1, {33, 32, 1});
  check("smem-max", 1, 32, 49152);
  check("smem-over", 1, 32, 49153);
  check("optin-before", 1, 32, 101376);
  record("attr-max", "set", set_limit(101376));
  check("optin-after", 1, 32, 101376);
  check("optin-over", 1, 32, 101377);
  record("attr-over", "set", set_limit(101377));
#ifndef __CUDACC__
  if (!seed && submitted != 24) {
    std::fprintf(stderr, "expected 24 accepted launches, got %u\n", submitted);
    return 1;
  }
#endif
}
