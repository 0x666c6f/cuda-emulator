// SPDX-License-Identifier: Apache-2.0
// In front of the header of this name in libcu++, which has nothing for a host compiler. It is read as it is, as device code: see cccl_device_begin.h.
#ifndef CUDA_EMU_CCCL_WARP_SHUFFLE_H
#define CUDA_EMU_CCCL_WARP_SHUFFLE_H

#include "../../../cccl_warp.h"
#include_next <cuda/cmath>
#include_next <cuda/std/cstdint>
#include_next <cuda/std/cstring>
#include_next <cuda/std/memory>
#include_next <cuda/std/type_traits>
#include_next <cuda/type_traits>
#include <cuda/__ptx/instructions/get_sreg.h>
#include <cuda/__ptx/instructions/shfl_sync.h>

#include "../../../cccl_device_begin.h"
#include_next <cuda/__warp/warp_shuffle.h>
#include "../../../cccl_device_end.h"

#endif
