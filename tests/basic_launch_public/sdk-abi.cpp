#include <cuda_runtime_api.h>
#include <type_traits>

#ifdef SEED_WRONG_SIGNATURE
using KernelPointer = void*;
#else
using KernelPointer = const void*;
#endif
using Basic = cudaError_t (CUDARTAPI *)(KernelPointer, dim3, dim3, void**, size_t, cudaStream_t);
static_assert(std::is_same_v<decltype(&cudaLaunchKernel), Basic>,
              "cudaLaunchKernel signature must match CUDA 13.5");

// Emit the reference even when main does not call CUDA.
Basic basic_launch = &cudaLaunchKernel;
int main() { return basic_launch == nullptr; }
