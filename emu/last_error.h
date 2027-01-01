// SPDX-License-Identifier: Apache-2.0
// CUDA's two questions about the last error: of this host thread, and in a kernel of the GPU thread (cuda_device_runtime_api.h)
#ifndef CUDA_EMU_LAST_ERROR_H
#define CUDA_EMU_LAST_ERROR_H
#include "runtime_state.h"
#include "cuda_device_runtime_api.h"
namespace emu { bool launching(); }
inline cudaError_t cudaGetLastError() { return emu::launching() ? cuda_emu_device_error(1) : emu::rt::take_last_error(); }
inline cudaError_t cudaPeekAtLastError() { return emu::launching() ? cuda_emu_device_error(0) : emu::rt::peek_last_error(); }
#endif
