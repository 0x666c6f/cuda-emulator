/* launch_ex.h: `cudaLaunchKernelEx` for the CPU, the call behind a launcher that fills in a `cudaLaunchConfig_t`.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Include it explicitly, before or after cuda_builtins.h. It is outside API 1.
 *
 *   - Geometry: the config's grid, block and dynamic shared memory go to `emu::run_grid` as they are.
 *   - Arguments: each is converted to its parameter's type once, before the first thread. Every thread then has its own
 *     copy, so a kernel that writes to a parameter changes neither another thread's nor the caller's.
 *   - Order: the grid is complete when the call returns. Launches run in the order of the calls, whatever their streams.
 *     The programmatic serialization and priority attributes permit a device to overlap or reorder; here they are
 *     accepted and change nothing. A missing wait or stream dependency is therefore not found.
 *   - Clusters: the cluster dimension groups the blocks (cluster.h). The scheduling policy says where a device places them and
 *     changes nothing here. More than 8 blocks need the mode that allows a size that is not portable.
 *   - Refusals: a launch that cannot run stops the process. It does not return an error, because launchers may
 *     discard the result. The call returns 0 (`cudaSuccess`) or not at all. */
#ifndef CUDA_EMU_LAUNCH_EX_H
#define CUDA_EMU_LAUNCH_EX_H

#include <type_traits>

#include "cuda_emu.h"

namespace emu {

void run_grid(dim3 grid, dim3 dims, dim3 cluster, size_t smem, std::function<void()> body, bool non_portable); /* of cluster.h, without its device names */

inline void launch_config(const cudaLaunchConfig_t* config, bool kernel, std::function<void()> body) {
  if (B.cur || launching()) stop("a launch from inside a kernel");
  B.idx = {0, 0, 0}; /* a refusal names no block of the launch before */
  if (!config) stop("a launch without a configuration");
  if (!kernel) stop("a launch without a kernel");
  /* By position: cuda_builtins.h makes macros of the names gridDim and blockDim. */
  const auto& [grid, block, smem, stream, attrs, count] = *config;
  (void)stream;
  if (count && !attrs) stop("launch attributes are counted and not given");
  dim3 cluster(0, 0, 0);
  bool non_portable = false;
  for (unsigned i = 0; i < count; i++) {
    const auto& val = attrs[i].val;
    switch (attrs[i].id) {
      case cudaLaunchAttributeProgrammaticStreamSerialization:
      case cudaLaunchAttributePriority: break;
      case cudaLaunchAttributeClusterDimension: cluster = dim3(val.clusterDim.x, val.clusterDim.y, val.clusterDim.z); break;
      case cudaLaunchAttributeClusterSchedulingPolicyPreference:
        if (unsigned(val.clusterSchedulingPolicyPreference) > cudaClusterSchedulingPolicyLoadBalancing) stop("a cluster scheduling policy the emulator does not have");
        break;
      case cudaLaunchAttributePortableClusterSizeMode:
        if (unsigned(val.portableClusterSizeMode) > cudaLaunchPortableClusterModeAllowNonPortable) stop("a portable cluster mode that CUDA does not have");
        non_portable = val.portableClusterSizeMode == cudaLaunchPortableClusterModeAllowNonPortable;
        break;
      default: stop("a launch attribute the emulator does not have");
    }
  }
  if (!grid.x || !grid.y || !grid.z) stop("a launch of an empty grid");
  if (grid.x > 0x7FFFFFFFu || grid.y > 65535u || grid.z > 65535u) stop("a larger grid than a device takes");
  if (block.x > 1024u) stop("a larger block than a device takes");
  run_grid(grid, block, cluster, smem, std::move(body), non_portable); /* checks the cluster, the rest of the block, and the shared memory */
}

}  // namespace emu

template <class... K, class... A>
inline int cudaLaunchKernelEx(const cudaLaunchConfig_t* config, void (*kernel)(K...), A&&... args) {
  static_assert(sizeof...(K) == sizeof...(A), "a launch passes one argument for each parameter");
  static_assert((std::is_trivially_copyable<K>::value && ...), "a kernel's parameters are plain values");
  [&](K... given) {
    emu::launch_config(config, kernel != nullptr, [&] { kernel(given...); });
  }(std::forward<A>(args)...);
  return 0;
}

#endif /* CUDA_EMU_LAUNCH_EX_H */
