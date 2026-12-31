// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <type_traits>

namespace {
constexpr char kPtx[] = ".version 8.5\n.target sm_121\n.address_size 64\n"
                        ".visible .entry cluster_probe() { ret; }\n";
using AttributeID = std::underlying_type_t<CUlaunchAttributeID>;
constexpr AttributeID kPortableClusterSizeMode = 17;

struct GuardedResult {
  unsigned before = 0xface;
  int value;
  unsigned after = 0xfeed;
};

bool run(CUfunction kernel, int sentinel, int guard_fault) {
  int allowed, x, y, z, mode, threads, gx, gy, gz, shared;
  while (std::cin >> allowed >> x >> y >> z >> mode >> threads >> gx >> gy >> gz >> shared) {
    if (cuFuncSetAttribute(kernel, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
                           allowed) != CUDA_SUCCESS) return false;
    CUlaunchAttribute attrs[2]{};
    CUlaunchConfig config{};
    config.gridDimX = gx;
    config.gridDimY = gy;
    config.gridDimZ = gz;
    config.blockDimX = threads;
    config.blockDimY = config.blockDimZ = 1;
    config.sharedMemBytes = shared;
    config.attrs = attrs;
    if (x >= 0) {
      auto& attr = attrs[config.numAttrs++];
      attr.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
      attr.value.clusterDim = {
          static_cast<unsigned>(x), static_cast<unsigned>(y), static_cast<unsigned>(z)};
    }
    if (mode >= 0) {
      auto& attr = attrs[config.numAttrs++];
      // Encode the CUDA 13.5 Driver ABI without converting an out-of-range enum.
      std::memcpy(&attr.id, &kPortableClusterSizeMode, sizeof(attr.id));
      std::memcpy(&attr.value, &mode, sizeof(mode));
    }
    GuardedResult potential{0xface, sentinel, 0xfeed};
    GuardedResult active{0xface, sentinel, 0xfeed};
    auto p = cuOccupancyMaxPotentialClusterSize(&potential.value, kernel, &config);
    auto a = cuOccupancyMaxActiveClusters(&active.value, kernel, &config);
    unsigned* guards[] = {&potential.before, &potential.after, &active.before, &active.after};
    if (guard_fault != 0) *guards[guard_fault - 1] = 0;
    if (potential.before != 0xface || potential.after != 0xfeed ||
        active.before != 0xface || active.after != 0xfeed) return false;
    std::cout << allowed << ' ' << x << ' ' << y << ' ' << z << ' ' << mode << ' ' << threads << ' '
              << gx << ' ' << gy << ' ' << gz << ' ' << shared << ' ' << int(p) << ' ' << potential.value
              << ' ' << int(a) << ' ' << active.value << '\n';
  }
  return std::cin.eof();
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3) return 2;
  const int guard_fault = argc == 3 ? std::atoi(argv[2]) : 0;
  if (argc == 3 && (guard_fault < 1 || guard_fault > 4)) return 2;
  CUdevice device{};
  CUcontext context{};
  CUmodule module{};
  CUfunction kernel{};
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
      cuDevicePrimaryCtxRetain(&context, device) != CUDA_SUCCESS ||
      cuCtxSetCurrent(context) != CUDA_SUCCESS ||
      cuModuleLoadData(&module, kPtx) != CUDA_SUCCESS ||
      cuModuleGetFunction(&kernel, module, "cluster_probe") != CUDA_SUCCESS) {
    std::cerr << "Could not load cluster occupancy probe\n";
    return 3;
  }
  if (!run(kernel, std::atoi(argv[1]), guard_fault)) return 4;
  return cuModuleUnload(module) == CUDA_SUCCESS &&
                 cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS ? 0 : 5;
}
