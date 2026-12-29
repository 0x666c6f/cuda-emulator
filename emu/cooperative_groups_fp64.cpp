// SPDX-License-Identifier: Apache-2.0
// Keep the opt-in double intrinsics private. A kernel may have already
// included cuda_builtins.h without enabling them.
#ifndef CUDA_EMU_ENABLE_DOUBLE_RN
#define CUDA_EMU_ENABLE_DOUBLE_RN
#endif
#include "cooperative_groups/details/operations.h"

double cooperative_groups::details::add_double(double a, double b) {
  return __dadd_rn(a, b);
}
