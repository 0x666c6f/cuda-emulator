#include <type_traits>
using Push = unsigned (CUDARTAPI *)(dim3, dim3, size_t, CUstream_st *);
using Pop = cudaError_t (CUDARTAPI *)(dim3 *, dim3 *, size_t *, void *);
static_assert(std::is_same_v<decltype(&__cudaPushCallConfiguration), Push>,
              "push signature must match CUDA 13.5");
static_assert(std::is_same_v<decltype(&__cudaPopCallConfiguration), Pop>,
              "pop signature must match CUDA 13.5");
