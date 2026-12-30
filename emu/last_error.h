// SPDX-License-Identifier: Apache-2.0
// CUDA's two questions about the last error of this host thread
#ifndef CUDA_EMU_LAST_ERROR_H
#define CUDA_EMU_LAST_ERROR_H
#include "runtime_state.h"
inline cudaError_t cudaGetLastError() { return emu::rt::take_last_error(); }
inline cudaError_t cudaPeekAtLastError() { return emu::rt::peek_last_error(); }
#endif
