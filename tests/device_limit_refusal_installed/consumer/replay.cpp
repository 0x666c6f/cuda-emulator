// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>

static_assert(cudaErrorUnsupportedLimit == 215 && cudaErrorInvalidValue == 1, "CUDA limit status");
static_assert(cudaLimitDevRuntimeSyncDepth == 3 && cudaLimitPerBlockMemorySize == 10, "CUDA selectors");

namespace {
constexpr auto sentinel = std::numeric_limits<size_t>::max();

// Fixture-local reference restricted to selectors measured on GB10.
cudaError_t device_reference(cudaLimit selector, size_t& output, bool preserve_on_refusal) {
  switch (selector) {
    case cudaLimitStackSize: output = 1024; break;
    case cudaLimitPrintfFifoSize: output = 2359296; break;
    case cudaLimitMallocHeapSize: output = 8388608; break;
    case cudaLimitDevRuntimeSyncDepth:
      if (!preserve_on_refusal) output = sentinel;
      return cudaErrorUnsupportedLimit;
    case cudaLimitDevRuntimePendingLaunchCount: output = 2048; break;
    case cudaLimitMaxL2FetchGranularity: output = 64; break;
    case cudaLimitPersistingL2CacheSize: output = 4718592; break;
    case cudaLimitPerBlockMemorySize: output = 48; break;
    default: return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}
}

int main(int argc, char** argv) {
  const bool fault = argc == 2 && std::strcmp(argv[1], "--swap-refusal-output-policy") == 0;
  if (argc != 1 && !fault) return 2;
  for (const int selector : {0, 1, 2, 3, 4, 5, 6, 10, 7, 8, 9, 11}) {
    const auto limit = static_cast<cudaLimit>(selector);
    for (const auto initial : {sentinel, sentinel - 1}) {
      auto host_value = initial;
      const auto host_status = cudaDeviceGetLimit(&host_value, limit);
      if (fault && selector == 3) host_value = sentinel;
      std::printf("host %d %zu %d %zu\n", selector, initial, int(host_status), host_value);
      // Unassigned IDs have no device reference.
      if (selector <= 6 || selector == 10) {
        auto device_value = initial;
        const auto device_status = device_reference(limit, device_value, fault);
        std::printf("device %d %zu %d %zu\n", selector, initial, int(device_status), device_value);
      }
    }
  }
}
