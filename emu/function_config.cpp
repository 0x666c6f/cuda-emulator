// SPDX-License-Identifier: Apache-2.0
/* A kernel's configuration, as a GB10 keeps it (tests/func_config_installed): cudaFuncSetCacheConfig, cudaFuncSetSharedMemConfig,
 * cudaFuncSetAttribute and what cudaFuncGetAttributes reads back. A kernel is a host entry that a launch can find now (emu::BasicLaunchBinding).
 * The values belong to the kernel, for all host threads. Only the cluster size limit changes later launches; the cache, bank size and carveout
 * are hints that a GB10 accepts and the emulator has no use for. */
#define CUDA_EMU_NO_KERNEL
#include "cuda_emu.h"
#include "cluster.h"
#include "launch_ex.h"
#include "runtime_state.h"

#include <map>
#include <mutex>

namespace {

struct Config {
  int dynamic = 49152, carveout = -1, width = 0, height = 0, depth = 0, policy = 0, non_portable = 0;
};

std::mutex config_mutex;
std::map<const void*, Config>& configs() {
  static std::map<const void*, Config> all;
  return all;
}

constexpr int kMostDynamic = 101376;  // the opt-in limit of a GB10 block

/* A GB10 refuses a null function with cudaErrorInvalidDeviceFunction and any other address that is no kernel with cudaErrorInvalidResourceHandle. */
cudaError_t check_kernel(const void* func) {
  if (emu::launching() || emu::rt::in_host_callback()) return cudaErrorNotPermitted;
  if (!func) return cudaErrorInvalidDeviceFunction;
  if (!emu::BasicLaunchBinding::find(func)) return cudaErrorInvalidResourceHandle;
  return cudaSuccess;
}

}  // namespace

extern "C" cudaError_t CUDARTAPI cudaFuncSetCacheConfig(const void* func, enum cudaFuncCache cacheConfig) {
  using emu::rt::record_error;
  if (const auto status = check_kernel(func)) return record_error(status);
  if (int(cacheConfig) < 0 || int(cacheConfig) > 3) return record_error(cudaErrorInvalidValue);
  return cudaSuccess;  // keeps an earlier error for cudaGetLastError, as a GB10 does
}

extern "C" cudaError_t CUDARTAPI cudaFuncSetSharedMemConfig(const void* func, enum cudaSharedMemConfig config) {
  using emu::rt::record_error;
  if (const auto status = check_kernel(func)) return record_error(status);
  if (int(config) < 0 || int(config) > 2) return record_error(cudaErrorInvalidValue);
  return cudaSuccess;
}

extern "C" cudaError_t CUDARTAPI cudaFuncSetAttribute(const void* func, enum cudaFuncAttribute attr, int value) {
  using emu::rt::record_error;
  if (const auto status = check_kernel(func)) return record_error(status);
  bool valid = false;
  switch (attr) {
    case cudaFuncAttributeMaxDynamicSharedMemorySize: valid = value >= 0 && value <= kMostDynamic; break;
    case cudaFuncAttributePreferredSharedMemoryCarveout: valid = value >= -1 && value <= 100; break;
    case cudaFuncAttributeRequiredClusterWidth:
    case cudaFuncAttributeRequiredClusterHeight:
    case cudaFuncAttributeRequiredClusterDepth: valid = value >= 0; break;  // a GB10 takes any size here and checks it at launch
    case cudaFuncAttributeNonPortableClusterSizeAllowed: valid = true; break;  // and keeps the value as it is
    case cudaFuncAttributeClusterSchedulingPolicyPreference: valid = value >= 0 && value <= 2; break;
    default: valid = false;  // cudaFuncAttributeClusterDimMustBeSet is read-only; a GB10 refuses cudaFuncAttributeSharedMemoryMode here
  }
  if (!valid) return record_error(cudaErrorInvalidValue);
  {
    const std::lock_guard<std::mutex> lock(config_mutex);
    Config& c = configs()[func];
    switch (attr) {
      case cudaFuncAttributeMaxDynamicSharedMemorySize: c.dynamic = value; break;
      case cudaFuncAttributePreferredSharedMemoryCarveout: c.carveout = value; break;
      case cudaFuncAttributeRequiredClusterWidth: c.width = value; break;
      case cudaFuncAttributeRequiredClusterHeight: c.height = value; break;
      case cudaFuncAttributeRequiredClusterDepth: c.depth = value; break;
      case cudaFuncAttributeNonPortableClusterSizeAllowed: c.non_portable = value; break;
      case cudaFuncAttributeClusterSchedulingPolicyPreference: c.policy = value; break;
      default: break;
    }
  }
  if (attr == cudaFuncAttributeNonPortableClusterSizeAllowed) emu::non_portable_clusters(func, value != 0);
  emu::rt::take_last_error();  // on a GB10 a successful cudaFuncSetAttribute clears an earlier error
  return cudaSuccess;
}

extern "C" cudaError_t CUDARTAPI cudaFuncGetAttributes(struct cudaFuncAttributes* attr, const void* func) {
  using emu::rt::record_error;
  if (const auto status = check_kernel(func)) return record_error(status);
  if (!attr) return record_error(cudaErrorInvalidValue);
  Config c;
  {
    const std::lock_guard<std::mutex> lock(config_mutex);
    const auto it = configs().find(func);
    if (it != configs().end()) c = it->second;
  }
  *attr = cudaFuncAttributes{};
  attr->maxThreadsPerBlock = 1024;  // what nvcc knows of registers, static shared and local memory is not known here: 0
  attr->ptxVersion = attr->binaryVersion = 121;
  attr->maxDynamicSharedSizeBytes = c.dynamic;
  attr->preferredShmemCarveout = c.carveout;
  attr->requiredClusterWidth = c.width;
  attr->requiredClusterHeight = c.height;
  attr->requiredClusterDepth = c.depth;
  attr->clusterSchedulingPolicyPreference = c.policy;
  attr->nonPortableClusterSizeAllowed = c.non_portable;
  attr->sharedMemoryMode = cudaSharedMemoryMode(c.dynamic);  // CUDA 13.5 on a GB10 reads back the dynamic limit in this field
  return cudaSuccess;
}
