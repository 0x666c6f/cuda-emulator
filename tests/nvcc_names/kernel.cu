// A kernel as it is written for nvcc: no header, switch or name of the emulator. nvcc compiles this file for a GB10 (device.cu), and g++ with `-include nvcc.h` for the CPU (check.cpp).
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <memory>  // these two have __attribute__((__noinline__)), and CUDA's own __noinline__ is there before them
#include <string>

#ifndef __CUDACC__
#error "left out without a word, if it were not for this line"
#endif

__device__ __noinline__ unsigned long long word(unsigned long long v) { return v; }
__device__ unsigned long long word(long long v) { return v; }
__device__ unsigned long long word(unsigned long v) { return v; }
__device__ unsigned long long word(long v) { return v; }
__device__ unsigned long long word(unsigned int v) { return v; }
__device__ unsigned long long word(int v) { return (unsigned int)v; }
__device__ unsigned long long word(float v) { return __float_as_uint(v); }
__device__ unsigned long long word(double v) { return __double_as_longlong(v); }
__device__ unsigned long long word(half v) { return __half_as_ushort(v); }
__device__ unsigned long long word(half2 v) { return __half_as_ushort(__low2half(v)) | (unsigned int)__half_as_ushort(__high2half(v)) << 16; }
__device__ unsigned long long word(__nv_bfloat16 v) { return __bfloat16_as_ushort(v); }
__device__ unsigned long long word(__nv_bfloat162 v) { return __bfloat16_as_ushort(__low2bfloat16(v)) | (unsigned int)__bfloat16_as_ushort(__high2bfloat16(v)) << 16; }
__device__ unsigned long long word(float2 v) { return __float_as_uint(v.x) | (unsigned long long)__float_as_uint(v.y) << 32; }
__device__ unsigned long long word(uint4 v) { return (v.x ^ v.z) | (unsigned long long)(v.y ^ v.w) << 32; }
__device__ unsigned long long word(float4 v) { return word(make_uint4(__float_as_uint(v.x), __float_as_uint(v.y), __float_as_uint(v.z), __float_as_uint(v.w))); }

#define ALL_LANES 0xffffffffu
// Each kind of shuffle, once with CUDA's default width. The last one takes its lane from the input.
#define SHUFFLES(S, T, v)                                      \
  S("__shfl_xor_sync(" #T ")", __shfl_xor_sync(ALL_LANES, v, 5))          \
  S("__shfl_up_sync(" #T ")", __shfl_up_sync(ALL_LANES, v, 3, 32))       \
  S("__shfl_down_sync(" #T ")", __shfl_down_sync(ALL_LANES, v, 7))       \
  S("__shfl_sync(" #T ")", __shfl_sync(ALL_LANES, v, (lane * 11 + 3) & 31))

// name, value. a and b are 64 bits of the input, and x, y are FP32 numbers, u, v FP64, h, i16 FP16, i, j BF16, p, q pairs, all from them.
#define SLOTS(S)                                                                 \
  SHUFFLES(S, int, int(a)) SHUFFLES(S, unsigned, (unsigned int)a)                \
  SHUFFLES(S, long, long(a)) SHUFFLES(S, unsigned_long, (unsigned long)a)        \
  SHUFFLES(S, long_long, (long long)a) SHUFFLES(S, unsigned_long_long, a)        \
  SHUFFLES(S, float, x) SHUFFLES(S, double, u) SHUFFLES(S, short, short(a))      \
  SHUFFLES(S, half, h) SHUFFLES(S, half2, p) SHUFFLES(S, bf16, i) SHUFFLES(S, bf162, q) \
  S("__any_sync", __any_sync(ALL_LANES, a >> 60 == 0)) S("__all_sync", __all_sync(ALL_LANES, a >> 63 == 0))                      \
  S("__ballot_sync", __ballot_sync(ALL_LANES, a & 1)) S("__activemask", __activemask())                                          \
  S("__match_any_sync", __match_any_sync(ALL_LANES, int(a & 3)))                                                                 \
  S("__reduce_add_sync", __reduce_add_sync(ALL_LANES, int(a))) S("__reduce_xor_sync", __reduce_xor_sync(ALL_LANES, (unsigned int)b)) \
  S("__syncthreads_count", __syncthreads_count(int(a & 1))) S("__syncthreads_and", __syncthreads_and(int(a >> 63 == 0)))         \
  S("__syncthreads_or", __syncthreads_or(int(a >> 60 == 0)))                                                                     \
  S("__brev", __brev((unsigned int)a)) S("__clz", __clz(int(a >> (b & 63)))) S("__fns", __fns((unsigned int)a, 0u, 3))           \
  S("__mul64hi", __mul64hi((long long)a, (long long)b)) S("__vabsdiffu4", __vabsdiffu4((unsigned int)a, (unsigned int)b))    \
  S("min", min(int(a), int(b))) S("half_quotient", h / i16) S("max", max((unsigned int)a, (unsigned int)b))                                                  \
  S("__fsub_rn", __fsub_rn(x, y)) S("__fdiv_rn", __fdiv_rn(x, y)) S("__fmaf_rz", __fmaf_rz(x, y, x)) S("__fsqrt_rn", __fsqrt_rn(x)) \
  S("__sinf", __sinf(x)) S("__expf", __expf(x)) S("__log2f", __log2f(x)) S("__powf", __powf(x, y)) S("__tanhf", __tanhf(x)) S("__saturatef", __saturatef(x)) S("__int_as_float", __int_as_float(int(b)))                                                   \
  S("__dadd_rn", __dadd_rn(u, v)) S("__dsub_rn", __dsub_rn(u, v)) S("__dmul_ru", __dmul_ru(u, v)) S("__ddiv_rn", __ddiv_rn(u, v)) \
  S("__longlong_as_double", __longlong_as_double((long long)b)) S("__double2float_rd", __double2float_rd(u))                     \
  S("__fadd2_rn", __fadd2_rn(make_float2(x, y), make_float2(y, y))) S("make_float4", make_float4(x, y, y, 1.5f)) S("alignof", (unsigned int)(alignof(uint2) + 16 * alignof(float2) + 256 * alignof(double2)))                 \
  S("half_product", h * i16) S("half_sum", h + i16) S("hsqrt", hsqrt(h)) S("__hfma2", __hfma2(p, p, p)) S("bf16_product", i * j) S("bf16_sum", i + j) S("bf162_fma", __hfma2(q, q, q))

// cudaLaunchConfig_t has members of these names
struct Shape {
  dim3 gridDim, blockDim;
};

__global__ void unchanged(const unsigned long long* in, unsigned long long* out, int* sum) {
  __shared__ int together;
  const int thread = blockIdx.x * blockDim.x + threadIdx.x, threads = gridDim.x * blockDim.x, lane = threadIdx.x & 31;
  const unsigned long long a = in[2 * thread], b = in[2 * thread + 1];
  const float x = __uint_as_float((unsigned int)a), y = __uint_as_float((unsigned int)b);
  const double u = __longlong_as_double((long long)a), v = __longlong_as_double((long long)b);
  const half h = __ushort_as_half((unsigned short)a), i16 = __ushort_as_half((unsigned short)b);
  const half2 p = __halves2half2(h, i16);
  const __nv_bfloat16 i = __ushort_as_bfloat16((unsigned short)(b >> 16));
  const __nv_bfloat16 j = __ushort_as_bfloat16((unsigned short)(a >> 16));
  const __nv_bfloat162 q = __halves2bfloat162(i, j);
#if __CUDA_ARCH__ >= 1000
  Shape shape;
  shape.gridDim = dim3(gridDim.x), shape.blockDim = dim3(blockDim.x);
  if (shape.blockDim.x * shape.gridDim.x != (unsigned int)threads || cudaRoundNearest != 0) __trap();
#endif
  int slot = 0;
#define STORE(name, value) out[threads * slot++ + thread] = word(value);
  SLOTS(STORE)
#undef STORE
  if (threadIdx.x == 0) together = 0;
  __syncthreads();
  atomicAdd(&together, thread);
  __threadfence_block();
  __syncthreads();
  if (threadIdx.x == 0) atomicMax(sum, together);
}
