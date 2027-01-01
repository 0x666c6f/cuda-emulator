// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

constexpr uint32_t kWordsPerBlock = 8u;
using TuKernel = void (*)(uint32_t*);

TuKernel tu_kernel_4x1x1();
TuKernel tu_kernel_2x3x1();
TuKernel tu_kernel_2x2x2();
TuKernel tu_kernel_plain();
