// SPDX-License-Identifier: Apache-2.0
// Every small header of the toolkit by its name, and one use of it: CUDA source for nvcc and for the emulator. uses FILE writes the results as text.
// With -DPROBE=n only the header of that number comes, and only its use: so each header stands alone.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#if !defined(PROBE)
#define ON(n) 1
#else
#define ON(n) PROBE == n
#endif
#if ON(0)
#include <builtin_types.h>
#endif
#if ON(1)
#include <common_functions.h>
#endif
#if ON(2)
#include <cuda_stdint.h>
#endif
#if ON(3)
#include <device_atomic_functions.h>
#endif
#if ON(4)
#include <device_double_functions.h>
#endif
#if ON(5)
#include <device_functions.h>
#endif
#if ON(6)
#include <device_launch_parameters.h>
#endif
#if ON(7)
#include <device_types.h>
#endif
#if ON(8)
#include <host_defines.h>
#endif
#if ON(9)
#include <math_functions.h>
#endif
#if ON(10)
#include <sm_20_atomic_functions.h>
#endif
#if ON(11)
#include <sm_20_intrinsics.h>
#endif
#if ON(12)
#include <sm_30_intrinsics.h>
#endif
#if ON(13)
#include <sm_32_atomic_functions.h>
#endif
#if ON(14)
#include <sm_32_intrinsics.h>
#endif
#if ON(15)
#include <sm_35_atomic_functions.h>
#endif
#if ON(16)
#include <sm_60_atomic_functions.h>
#endif
#if ON(17)
#include <sm_61_intrinsics.h>
#endif
#if ON(18)
#include <crt/common_functions.h>
#endif
#if ON(19)
#include <crt/device_double_functions.h>
#endif
#if ON(20)
#include <crt/device_functions.h>
#endif
#if ON(21)
#include <crt/host_defines.h>
#endif
#if ON(22)
#include <crt/math_functions.h>
#endif
#if ON(23)
#include <crt/mma.h>
#endif
#if ON(24)
#include <crt/sm_70_rt.h>
#endif
#if ON(25)
#include <crt/sm_80_rt.h>
#endif
#if ON(26)
#include <crt/sm_90_rt.h>
#endif
#if ON(27)
#include <crt/sm_100_rt.h>
#endif
#if ON(28)
#include <driver_functions.h>
#endif
#if ON(29)
#include <host_config.h>
#endif
#if ON(30)
#include <crt/host_config.h>
#endif
#if ON(31)
#include <sm_35_intrinsics.h>
#endif
#if ON(32)
#include <library_types.h>
#endif
#if ON(33)
#include <math_constants.h>
#endif

#if !defined(__CUDA_RUNTIME_H__) || !defined(__CUDA_RUNTIME_API_H__) || !defined(__DRIVER_TYPES_H__) || !defined(__VECTOR_TYPES_H__)
#error "sources ask by these names whether the headers came"
#endif
struct __align__(32) Aligned { int a; };
struct In { double x; int n; };
struct Out {
  long long* to;
  __device__ void operator()(long long v) { if (threadIdx.x == 0) *to = v; to++; }
};
__shared__ int cells[8];
__global__ void uses(const In* in, long long* to) {
  const double x = in->x;  // 1
  const int n = in->n;     // 1
  int* const cell = cells + 4 * (threadIdx.x != 0);
  Out out = {to};
  (void)x, (void)n;
  __syncthreads();
#if ON(0)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); cudaExtent e = {4, 5, 6}; int3 v = {1, 2, 3}; out(e.depth * 100 + v.z); __syncthreads(); }
#endif
#if ON(1)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); char* p = (char*)malloc(16); memset(p, 7, 16); memcpy(p + 4, p, 4); out(p[5]); free(p); __syncthreads(); }
#endif
#if ON(2)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); out(uint8_t(300) + (int64_t(1) << 40)); __syncthreads(); }
#endif
#if ON(3)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); out(atomicAdd(cell, 5)), out(atomicMax(cell, 9)), out(atomicCAS(cell, 9, 3)), out(*cell); __syncthreads(); }
#endif
#if ON(4)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); out(__dadd_ru(1, x * 0x1p-60) > 1), out(__double2hiint(-x)); __syncthreads(); }
#endif
#if ON(5)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); out(__popc(255 + n)), out(__clz(n)), out(__mulhi(1 << 30, 12 * n)); __syncthreads(); }
#endif
#if ON(6)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); out(__cudaGet_blockDim().x * 1000 + __cudaGet_gridDim().x * 100 + __cudaGet_threadIdx().x + __cudaGet_blockIdx().x + __cudaGet_warpSize()); __syncthreads(); }
#endif
#if ON(7)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); out(cudaRoundNearest), out(cudaRoundZero), out(cudaRoundPosInf), out(cudaRoundMinInf); __syncthreads(); }
#endif
#if ON(8)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); out(alignof(Aligned)); __syncthreads(); }
#endif
#if ON(9)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); out(int(sqrtf(float(x) * 16))), out(abs(-n)), out(umin(n, -1)), out(umax(n, -1)), out(llmin(n, -(1ll << 40))), out(llmax(n, 1ll << 40)), out(ullmin(n, -1)), out(ullmax(n, -1)); __syncthreads(); }
#endif
#if ON(10)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); float* f = (float*)cell; *f = float(x); atomicAdd(f, 1.5f); out(int(*f * 4)); __syncthreads(); }
#endif
#if ON(11)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); out(__fadd_ru(1.f, 0x1p-40f * float(x)) > 1.f), out(__isShared(cell)); __syncthreads(); }
#endif
#if ON(12)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); out(__shfl_sync(~0u, threadIdx.x * 3, 5)), out(__ballot_sync(~0u, threadIdx.x % 3 == 0)), out(__fns(0xF0u, 0, n + 1)); __syncthreads(); }
#endif
#if ON(13)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); unsigned long long* w = (unsigned long long*)(cell + 2); *w = 6; out(atomicOr(w, 1ull << 40)), out(*w); __syncthreads(); }
#endif
#if ON(14)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); out(__funnelshift_l(0x80000000u, n, 4)), out(__ldcg(&in->n)); __syncthreads(); }
#endif
#if ON(15)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); long long* w = (long long*)(cell + 2); *w = 6; out(atomicMin(w, -(1ll << 40))), out(*w); __syncthreads(); }
#endif
#if ON(16)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); out(atomicAdd_system(cell, 5)), out(atomicExch_block(cell, 2)), out(*cell); __syncthreads(); }
#endif
#if ON(17)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); out(__dp4a(0x01020304u, 0x02020202u, unsigned(n))), out(__dp2a_lo(0x00010002, 0x03040506, n)); __syncthreads(); }
#endif
#if ON(18)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); char* p = (char*)malloc(16); memset(p, 7, 16); memcpy(p + 4, p, 4); out(p[5]); free(p); __syncthreads(); }
#endif
#if ON(19)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); out(__ddiv_rd(-1, x * 3) < -1. / 3), out(__double2loint(x + 0x1p-40)); __syncthreads(); }
#endif
#if ON(20)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); out(__brev(n)), out(__ffsll(1ll << 50)), out(__sad(n, 9, 100u)); __syncthreads(); }
#endif
#if ON(21)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); out(alignof(Aligned)); __syncthreads(); }
#endif
#if ON(22)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); out(int(fmaf(float(x), 3.f, 4.f))), out(max(n, 7u) + min(3ll, 9ll)); __syncthreads(); }
#endif
#if ON(23)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); out(sizeof(nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major>) > 0); __syncthreads(); }
#endif
#if ON(24)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); int same; out(__match_any_sync(~0u, threadIdx.x / 8)), out(__match_all_sync(~0u, n, &same)), out(same); __syncthreads(); }
#endif
#if ON(25)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); out(__reduce_add_sync(~0u, int(threadIdx.x))), out(__reduce_max_sync(~0u, threadIdx.x)); __syncthreads(); }
#endif
#if ON(26)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); out(__clusterSizeInBlocks()), out(__clusterDim().x), out(__clusterIdx().x), out(__isCtaShared(cell)); __syncthreads(); }
#endif
#if ON(27)
  { if (threadIdx.x < 2) cell[0] = 4; __syncthreads(); const float2 s = __fadd2_rn(make_float2(float(x), 2), make_float2(3, 4.5f)); out(int(s.x * 100 + s.y * 2)); __syncthreads(); }
#endif
}

#if ON(33)
#define FLOATS(X) \
  X(CUDART_INF_F) X(CUDART_NAN_F) X(CUDART_MIN_DENORM_F) X(CUDART_MAX_NORMAL_F) X(CUDART_NEG_ZERO_F) X(CUDART_ZERO_F) X(CUDART_ONE_F) \
  X(CUDART_SQRT_HALF_F) X(CUDART_SQRT_HALF_HI_F) X(CUDART_SQRT_HALF_LO_F) X(CUDART_SQRT_TWO_F) X(CUDART_THIRD_F) X(CUDART_PIO4_F) X(CUDART_PIO2_F) \
  X(CUDART_3PIO4_F) X(CUDART_2_OVER_PI_F) X(CUDART_SQRT_2_OVER_PI_F) X(CUDART_PI_F) X(CUDART_L2E_F) X(CUDART_L2T_F) X(CUDART_LG2_F) X(CUDART_LGE_F) \
  X(CUDART_LN2_F) X(CUDART_LNT_F) X(CUDART_LNPI_F) X(CUDART_TWO_TO_M126_F) X(CUDART_TWO_TO_126_F) X(CUDART_NORM_HUGE_F) X(CUDART_TWO_TO_23_F) \
  X(CUDART_TWO_TO_24_F) X(CUDART_TWO_TO_31_F) X(CUDART_TWO_TO_32_F) X(CUDART_TRIG_PLOSS_F)
#define DOUBLES(X) \
  X(CUDART_INF) X(CUDART_NAN) X(CUDART_NEG_ZERO) X(CUDART_MIN_DENORM) X(CUDART_ZERO) X(CUDART_ONE) X(CUDART_SQRT_TWO) X(CUDART_SQRT_HALF) \
  X(CUDART_SQRT_HALF_HI) X(CUDART_SQRT_HALF_LO) X(CUDART_THIRD) X(CUDART_TWOTHIRD) X(CUDART_PIO4) X(CUDART_PIO4_HI) X(CUDART_PIO4_LO) X(CUDART_PIO2) \
  X(CUDART_PIO2_HI) X(CUDART_PIO2_LO) X(CUDART_3PIO4) X(CUDART_2_OVER_PI) X(CUDART_PI) X(CUDART_PI_HI) X(CUDART_PI_LO) X(CUDART_SQRT_2PI) \
  X(CUDART_SQRT_2PI_HI) X(CUDART_SQRT_2PI_LO) X(CUDART_SQRT_PIO2) X(CUDART_SQRT_PIO2_HI) X(CUDART_SQRT_PIO2_LO) X(CUDART_SQRT_2OPI) X(CUDART_L2E) \
  X(CUDART_L2E_HI) X(CUDART_L2E_LO) X(CUDART_L2T) X(CUDART_LG2) X(CUDART_LG2_HI) X(CUDART_LG2_LO) X(CUDART_LGE) X(CUDART_LGE_HI) X(CUDART_LGE_LO) \
  X(CUDART_LN2) X(CUDART_LN2_HI) X(CUDART_LN2_LO) X(CUDART_LNT) X(CUDART_LNT_HI) X(CUDART_LNT_LO) X(CUDART_LNPI) X(CUDART_LN2_X_1024) \
  X(CUDART_LN2_X_1025) X(CUDART_LN2_X_1075) X(CUDART_LG2_X_1024) X(CUDART_LG2_X_1075) X(CUDART_TWO_TO_23) X(CUDART_TWO_TO_52) X(CUDART_TWO_TO_53) \
  X(CUDART_TWO_TO_54) X(CUDART_TWO_TO_M54) X(CUDART_TWO_TO_M1022) X(CUDART_TRIG_PLOSS) X(CUDART_DBL2INT_CVT)
__global__ void constants(unsigned long long* to) {
  if (threadIdx.x) return;
#define X(name) { const float v = name; static_assert(sizeof(name) == 4, "FP32"); unsigned w; memcpy(&w, &v, 4); *to++ = w; }
  FLOATS(X)
#undef X
#define X(name) { const double v = name; static_assert(sizeof(name) == 8, "FP64"); memcpy(to++, &v, 8); }
  DOUBLES(X)
#undef X
  *to++ = CUDART_REMQUO_BITS_F, *to = CUDART_REMQUO_MASK_F;
}
#endif
// min and max of every pair of types, and of FP32 and FP64 numbers with their zeros and NaNs. Memory with an alignment.
template <class T> __device__ unsigned long long word(T v) {
  unsigned long long w = 0;
  memcpy(&w, &v, sizeof v);
  return w;
}
template <class T> struct Kind { enum { value = sizeof(T) * 10 + (T(-1) < T(0)) + 2 * (T(1) / T(2) != T(0)) }; };
template <class A, class B> __device__ void ordered(A a, B b, unsigned long long*& to) {
  *to++ = word(min(a, b)), *to++ = word(max(a, b)), *to++ = Kind<decltype(min(a, b))>::value * 100 + Kind<decltype(max(a, b))>::value;
}
template <class A, class B> __device__ void wholes(unsigned long long*& to) {
  ordered(A(5), B(7), to), ordered(A(-1), B(3), to), ordered(A(2), B(-9), to), ordered(A(1ull << (8 * sizeof(A) - 1)), B(1), to);
}
#define WHOLES(X) \
  X(int, int) X(unsigned, unsigned) X(int, unsigned) X(unsigned, int) X(long, long) X(unsigned long, unsigned long) X(long, unsigned long) X(unsigned long, long) X(long long, long long) \
  X(unsigned long long, unsigned long long) X(long long, unsigned long long) X(unsigned long long, long long) X(short, short) X(unsigned char, signed char)
static __global__ void extremes(const unsigned long long* in, int count, unsigned long long* to) {
  if (threadIdx.x) return;
#define X(A, B) wholes<A, B>(to);
  WHOLES(X)
#undef X
  for (int i = 0; i < count; i++)
    for (int k = 0; k < count; k++) {
      double a, b;
      float c, d;
      const unsigned u = unsigned(in[i] >> 32), v = unsigned(in[k] >> 32);
      memcpy(&a, in + i, 8), memcpy(&b, in + k, 8), memcpy(&c, &u, 4), memcpy(&d, &v, 4);
      ordered(a, b, to), ordered(c, d, to), ordered(a, d, to), ordered(c, b, to);
      if (a != a && d != d) to[-6] = to[-5] = 1;  // which of two different NaNs comes out is up to ptxas
      if (c != c && b != b) to[-3] = to[-2] = 1;
    }
}
__managed__ int seen = 5;
extern "C" __global__ __maxnreg__(64) void aligned(unsigned* to) {
  if (threadIdx.x) return;
  seen += 2;
  for (int i = 0; i < 14; i++) {
    const size_t align = i < 13 ? size_t(1) << i : 24;
    char* p = (char*)__nv_aligned_device_malloc(100, align);
    if (p) memset(p, 1, 100);
    to[i] = p ? (size_t(p) % align == 0) + p[99] : 0;
    free(p);
  }
}

template <class T> struct Gpu {
  T* p;
  size_t n;
  explicit Gpu(size_t count) : n(count) { cudaMalloc(&p, n * sizeof(T)), cudaMemset(p, 0, n * sizeof(T)); }
  void in(const T* v) { cudaMemcpy(p, v, n * sizeof(T), cudaMemcpyHostToDevice); }
  void back(T* v) {
    if (cudaMemcpy(v, p, n * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) printf("the kernel failed\n"), exit(1);
  }
  ~Gpu() { cudaFree(p); }
};
#ifdef CUDA_EMULATOR_NVCC_H
#define LAUNCH(f, ...) emu::run_grid(1, 32, 0, [&] { f(__VA_ARGS__); })
#else
#define LAUNCH(f, ...) f<<<1, 32>>>(__VA_ARGS__)
#endif

#ifndef PROBE
int main() {
#ifdef CUDA_EMULATOR_NVCC_H
  alignas(128) static unsigned char region[4096];
  emu::shared_region(region, sizeof region);
#endif
  {
    In in = {1, 1};
    Gpu<In> a(1);
    Gpu<long long> r(128);
    long long v[128];
    a.in(&in);
    LAUNCH(uses, a.p, r.p);
    r.back(v);
    for (int i = 0; i < 128; i++) printf("%lld%s", v[i], i % 16 == 15 ? "\n" : " ");
  }
  {
    Gpu<unsigned long long> r(128);
    unsigned long long v[128];
    LAUNCH(constants, r.p);
    r.back(v);
    for (int i = 0; i < 128; i++) printf("%llx%s", v[i], i % 8 == 7 ? "\n" : " ");
  }
  {
    const unsigned long long top = 0x7FF0000000000000, words[] = {0, 1, 0x36A0000012345678, 0x3FF8000000000000, top, top + 1, top + 0x8000000000123, 0x7F80000000000000, 0x7F80000100000000, 0x7FC0012300000000};
    const int count = 20, all = 14 * 4 * 3 + count * count * 12;
    unsigned long long in[count], v[all];
    for (int i = 0; i < count; i++) in[i] = words[i / 2] | (unsigned long long)(i % 2) << 63;
    Gpu<unsigned long long> a(count), r(all);
    a.in(in);
    LAUNCH(extremes, a.p, count, r.p);
    r.back(v);
    for (int i = 0; i < all; i++) printf("%llx%s", v[i], i % 12 == 11 ? "\n" : " ");
    unsigned made[14];
    Gpu<unsigned> memory(14);
    LAUNCH(aligned, memory.p);
    memory.back(made);
    for (int i = 0; i < 14; i++) printf("%u ", made[i]);
    printf("%d\n", seen);
  }
#define X(name) printf(#name " %d\n", int(name));
   X(CUDA_R_16F) X(CUDA_C_16F) X(CUDA_R_16BF) X(CUDA_C_16BF) X(CUDA_R_32F) X(CUDA_C_32F) X(CUDA_R_64F) X(CUDA_C_64F) X(CUDA_R_4I) X(CUDA_C_4I) \
  X(CUDA_R_4U) X(CUDA_C_4U) X(CUDA_R_8I) X(CUDA_C_8I) X(CUDA_R_8U) X(CUDA_C_8U) X(CUDA_R_16I) X(CUDA_C_16I) X(CUDA_R_16U) X(CUDA_C_16U) X(CUDA_R_32I) \
  X(CUDA_C_32I) X(CUDA_R_32U) X(CUDA_C_32U) X(CUDA_R_64I) X(CUDA_C_64I) X(CUDA_R_64U) X(CUDA_C_64U) X(CUDA_R_8F_E4M3) X(CUDA_R_8F_UE4M3) \
  X(CUDA_R_8F_E5M2) X(CUDA_R_8F_UE8M0) X(CUDA_R_6F_E2M3) X(CUDA_R_6F_E3M2) X(CUDA_R_4F_E2M1) X(CUDA_R_8F_UE5M3) X(CUDA_EMULATION_STRATEGY_DEFAULT) \
  X(CUDA_EMULATION_STRATEGY_PERFORMANT) X(CUDA_EMULATION_STRATEGY_EAGER) X(CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC) \
  X(CUDA_EMULATION_MANTISSA_CONTROL_FIXED) X(CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_DEFAULT) X(CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_NONE) \
  X(CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_INFINITY) X(CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_NAN) X(MAJOR_VERSION) X(MINOR_VERSION) X(PATCH_LEVEL)
  printf("%d %d\n", int(sizeof(cudaDataType)), int(cudaPitchedPtr(make_cudaPitchedPtr(nullptr, 3, 4, 5)).ysize));
}
#endif
