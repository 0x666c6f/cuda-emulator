/* dim3.h — CUDA's dim3 alone, for driver_types.h and cuda_core_types.h.
 * SPDX-License-Identifier: Apache-2.0 */
#ifndef CUDA_EMU_DIM3_H
#define CUDA_EMU_DIM3_H

#if defined(__cplusplus) && (defined(CUDA_EMU_ENABLE_VECTORS) || defined(CUDA_EMU_ENABLE_TEXTURES))
#include "vector_types.h"
#endif
#ifndef CUDA_EMU_VECTOR_TYPES_H
struct dim3 {
  unsigned int x, y, z;
#ifdef __cplusplus
  constexpr dim3(unsigned int x_ = 1, unsigned int y_ = 1, unsigned int z_ = 1) : x(x_), y(y_), z(z_) {}
#endif
};
#endif

#endif
