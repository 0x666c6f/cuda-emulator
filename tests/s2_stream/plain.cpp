// SPDX-License-Identifier: Apache-2.0
// The other object of linked.cpp: the unchecked launch of the same kernel type.
#include "launch_ex.h"

int plain_launch(const cudaLaunchConfig_t* config, void (*kernel)()) { return cudaLaunchKernelEx(config, kernel); }
