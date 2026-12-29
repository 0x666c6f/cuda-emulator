// Every __ldg of CUDA 13.5, one kernel for each type, in source for CUDA alone. device.cu runs it on a GB10 and check.cpp in the emulator.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <type_traits>

// name of the type, components, bytes of a component
#define TYPES(X)                                                                                                                                            \
  X(char, 1, 1) X(char2, 2, 1) X(char4, 4, 1) X(double, 1, 8) X(double2, 2, 8) X(float, 1, 4) X(float2, 2, 4) X(float4, 4, 4) X(half, 1, 2) X(half2, 2, 2) \
  X(int, 1, 4) X(int2, 2, 4) X(int4, 4, 4) X(long, 1, 8) X(longlong, 1, 8) X(longlong2, 2, 8) X(bf16, 1, 2) X(bf162, 2, 2) X(short, 1, 2) X(short2, 2, 2) \
  X(short4, 4, 2) X(schar, 1, 1) X(uchar, 1, 1) X(uchar2, 2, 1) X(uchar4, 4, 1) X(uint, 1, 4) X(uint2, 2, 4) X(uint4, 4, 4) X(ulong, 1, 8)                \
  X(ulonglong, 1, 8) X(ulonglong2, 2, 8) X(ushort, 1, 2) X(ushort2, 2, 2) X(ushort4, 4, 2)
namespace types {
#define SAME(T) typedef ::T T##_t;
SAME(char2) SAME(char4) SAME(double2) SAME(float2) SAME(float4) SAME(half) SAME(half2) SAME(int2) SAME(int4) SAME(longlong2) SAME(short2) SAME(short4) SAME(uchar2) SAME(uchar4)
SAME(uint2) SAME(uint4) SAME(ulonglong2) SAME(ushort2) SAME(ushort4)
#undef SAME
typedef char char_t; typedef double double_t; typedef float float_t; typedef int int_t; typedef long long_t; typedef long long longlong_t; typedef short short_t; typedef signed char schar_t;
typedef __nv_bfloat16 bf16_t; typedef __nv_bfloat162 bf162_t;
typedef unsigned char uchar_t; typedef unsigned int uint_t; typedef unsigned long ulong_t; typedef unsigned long long ulonglong_t; typedef unsigned short ushort_t;
}  // namespace types

// Each thread loads the element of a place of its own, so all elements are read, the first and the last too. A control reads in one thread what its neighbor should.
#ifndef WRONG_THREAD
#define WRONG_THREAD -1
#endif
__device__ __forceinline__ int place(int thread, int threads) { return ((thread == WRONG_THREAD ? thread ^ 1 : thread) * 5 + 3) % threads; }
#define KERNEL(T, n, bytes)                                                                                              \
  __global__ void load_##T(const types::T##_t* in, types::T##_t* out) {                                                  \
    static_assert(sizeof(types::T##_t) == (n) * (bytes), "another size");                                                \
    static_assert(std::is_same<decltype(__ldg(in)), types::T##_t>::value, "another result type than declared");          \
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;                                                            \
    out[thread] = __ldg(in + place(thread, gridDim.x * blockDim.x));                                                     \
  }
TYPES(KERNEL)
#undef KERNEL
