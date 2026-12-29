// SPDX-License-Identifier: Apache-2.0
// The same inputs drive the CUDA 13.5 hardware probe and the CPU validator.
#include <cstdio>
#include <cstring>
#include <initializer_list>

#ifdef __CUDACC__
#include <cuda_runtime.h>

__global__ void regular() {}
__global__ void __cluster_dims__(2, 1, 1) fixed() {}

using Function = const void *;
using Attribute = cudaFuncAttribute;
constexpr auto required_width = cudaFuncAttributeRequiredClusterWidth;
constexpr auto nonportable = cudaFuncAttributeNonPortableClusterSizeAllowed;
#else
#include "model.h"

using namespace cluster_test;
using Function = Kernel *;
constexpr auto required_width = Attribute::required_width;
constexpr auto nonportable = Attribute::nonportable;
static Caller caller;
static unsigned submitted;
static bool seed;
static bool alternate_outputs;
#endif

static void inspect(const char *label, Function func) {
#ifdef __CUDACC__
  cudaFuncAttributes a{};
  auto status = cudaFuncGetAttributes(&a, func);
  int regs = a.numRegs, must = a.clusterDimMustBeSet, x = a.requiredClusterWidth;
  int y = a.requiredClusterHeight, z = a.requiredClusterDepth, allowed = a.nonPortableClusterSizeAllowed;
  cudaGetLastError();
#else
  auto status = Status::success;
  int regs = 4, must = func->required_width != 0, x = func->required_width;
  int y = must, z = must, allowed = func->nonportable;
  caller.take();
#endif
  std::printf("metadata %s status=%d regs=%d must=%d required=%dx%dx%d nonportable=%d\n",
              label, int(status), regs, must, x, y, z, allowed);
}

static void set(const char *label, Function func, Attribute id, int value) {
#ifdef __CUDACC__
  auto status = cudaFuncSetAttribute(func, id, value);
  auto last = cudaGetLastError();
#else
  auto status = caller.record(func->set(id, value));
  auto last = caller.take();
#endif
  std::printf("set %s id=%d value=%d status=%d last=%d\n", label, int(id), value, int(status), int(last));
  inspect(label, func);
}

static void query(const char *label, Function func, int width, int mode = -1,
                  int threads = 32, int grid = 0, int smem = 0) {
  if (!grid) grid = width > 0 ? 2 * width : 2;
  int size = -99, count = -99;
#ifdef __CUDACC__
  cudaLaunchAttribute attrs[2]{};
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = threads;
  cfg.dynamicSmemBytes = smem;
  cfg.attrs = attrs;
  if (width >= 0) {
    auto &a = attrs[cfg.numAttrs++];
    a.id = cudaLaunchAttributeClusterDimension;
    a.val.clusterDim = {unsigned(width), 1, 1};
  }
  if (mode == -2) {
    auto &a = attrs[cfg.numAttrs++];
    a.id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    a.val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicyDefault;
  } else if (mode >= 0) {
    auto &a = attrs[cfg.numAttrs++];
    a.id = cudaLaunchAttributePortableClusterSizeMode;
    a.val.portableClusterSizeMode = static_cast<cudaLaunchAttributePortableClusterMode>(mode);
  }
  auto potential = cudaOccupancyMaxPotentialClusterSize(&size, func, &cfg);
  auto pLast = cudaGetLastError();
  auto active = cudaOccupancyMaxActiveClusters(&count, func, &cfg);
  auto aLast = cudaGetLastError();
  auto launch = cudaLaunchKernelExC(&cfg, func, nullptr);
  auto lLast = cudaGetLastError();
  auto sync = cudaDeviceSynchronize();
#else
  if (alternate_outputs) {
    size = 12345;
    count = -777;
  }
  const Config cfg{width, mode, threads, grid, smem};
  const Validator validator = seed ? Validator(11) : Validator();
  auto potential = caller.record(validator.potential(*func, cfg, size));
  auto pLast = caller.take();
  auto active = caller.record(validator.active(*func, cfg, count));
  auto aLast = caller.take();
  auto launch = caller.submit(validator.launch(*func, cfg), [] {
    ++submitted;
    return Status::success;
  });
  auto lLast = caller.take();
  auto sync = caller.synchronize();
#endif
  std::printf("case %s width=%d mode=%d threads=%d grid=%d smem=%d potential=%d,%d,%d active=%d,%d,%d launch=%d,%d sync=%d\n",
              label, width, mode, threads, grid, smem, int(potential), int(pLast), size,
              int(active), int(aLast), count, int(launch), int(lLast), int(sync));
}

int main(int argc, char **argv) {
#ifdef __CUDACC__
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess || p.major != 12 || p.minor != 1 || !p.clusterLaunch) return 2;
  const auto dynamic = reinterpret_cast<const void *>(regular);
  const auto fixed2 = reinterpret_cast<const void *>(fixed);
#else
  seed = argc == 2 && !std::strcmp(argv[1], "--seed-width");
  alternate_outputs = argc == 2 && !std::strcmp(argv[1], "--alternate-outputs");
  if (argc != 1 && !seed && !alternate_outputs) return 2;
  Kernel regular{0}, fixed{2};
  auto dynamic = &regular;
  auto fixed2 = &fixed;
#endif
  inspect("regular", dynamic);
  inspect("fixed", fixed2);
  for (int w : {-1, 0, 1, 2, 3, 4}) query("fixed", fixed2, w);
  set("fixed", fixed2, required_width, 3);
  for (int w : {-1, 0, 1, 2, 3, 4}) query("fixed-after", fixed2, w);
  for (int allowed : {0, 1}) {
    const char *label = allowed ? "allowed" : "portable";
    set(label, dynamic, nonportable, allowed);
    for (int w = -1; w <= 16; ++w) query(label, dynamic, w);
    for (int mode : {-2, 0, 1, 2})
      for (int w : {-1, 2, 8, 9, 12, 13}) query(label, dynamic, w, mode);
    for (int w : {1, 2, 3, 4, 5, 6, 8, 12})
      for (int t : {64, 128, 256, 512, 768, 1024}) query(label, dynamic, w, -1, t);
    for (int grid : {1, 3, 4, 1024}) query(label, dynamic, 2, -1, 32, grid);
    for (int smem : {8192, 24576, 49152, 49153}) query(label, dynamic, 2, -1, 32, 4, smem);
  }
#ifndef __CUDACC__
  if (!seed && submitted != 134) {
    std::fprintf(stderr, "expected 134 accepted launches, got %u\n", submitted);
    return 1;
  }
#endif
}
