// SPDX-License-Identifier: Apache-2.0
// Launches from inside a kernel, as CUDA's dynamic parallelism has them on a GB10. Opt-in, outside API 1. docs/CUDA_SCOPE.md says what holds.
#ifndef CUDA_EMULATOR_DEVICE_LAUNCH_H
#define CUDA_EMULATOR_DEVICE_LAUNCH_H

#include <functional>

#include "cuda_emu.h"
#include "driver_types.h"

// In place of kernel<<<grid, block, bytes, stream>>>(args) in a kernel: device_launch(grid, block, bytes, stream, [=] { kernel(args); }). The lambda must copy
// what it uses. The launch starts when the running grid is over, in the order of the calls, and with all that it launches itself before the next one.
// Those into cudaStreamTailLaunch come last. Returns cudaErrorInvalidConfiguration for a size that a GB10 does not take, and launches nothing then.
#ifndef cudaStreamTailLaunch
#define cudaStreamTailLaunch ((cudaStream_t)0x3)
#define cudaStreamFireAndForget ((cudaStream_t)0x4)
#endif
namespace emu {
cudaError_t device_launch(dim3 grid, dim3 block, size_t bytes, cudaStream_t stream, std::function<void()> body);
}  // namespace emu

#endif
