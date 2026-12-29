// SPDX-License-Identifier: Apache-2.0
// Separate translation unit kernels for __cluster_dims__ verification.
#pragma once

using ClusterKernel = void (*)(unsigned*);

ClusterKernel tu_kernel_2x1x1();
ClusterKernel tu_kernel_2x2x1();
ClusterKernel tu_kernel_1x2x2();
ClusterKernel tu_kernel_plain();
