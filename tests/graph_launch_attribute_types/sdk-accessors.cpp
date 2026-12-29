// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime_api.h>
#include <type_traits>

using Get = cudaError_t (CUDARTAPI *)(cudaGraphNode_t, cudaLaunchAttributeID, cudaLaunchAttributeValue*);
using Set = cudaError_t (CUDARTAPI *)(cudaGraphNode_t, cudaLaunchAttributeID, const cudaLaunchAttributeValue*);
static_assert(std::is_same_v<decltype(&cudaGraphKernelNodeGetAttribute), Get>);
static_assert(std::is_same_v<decltype(&cudaGraphKernelNodeSetAttribute), Set>);
