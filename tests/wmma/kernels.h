// SPDX-License-Identifier: Apache-2.0
// CUDA source, the same for nvcc and for the emulator: capture.cu runs it on a GB10 and check.cpp on the CPU.
#ifndef WMMA_KERNELS_H
#define WMMA_KERNELS_H

#include <mma.h>
#include <stdint.h>
#include <string.h>

using namespace nvcuda::wmma;

// One case: three matrices with strides of their own, and where D goes.
struct alignas(32) Input {
  unsigned char a[2048], b[2048], c[2048];
  uint32_t lda, ldb, ldc, ldd, rows_c, rows_d, in_place, unused;
};
struct alignas(32) Output {
  unsigned char d[2048];
  uint32_t fragments[4][32][8];  // the registers of A, B, C and D in each lane
};

template <class F>
__device__ void registers(const F& f, uint32_t (&to)[32][8]) {
  uint32_t words[8] = {};
  memcpy(words, f.x, sizeof f.x);
  for (int i = 0; i < 8; i++) to[threadIdx.x][i] = words[i];
}
template <int EXTRA, class D, class A, class B, class C>
__device__ void multiply(D& d, const A& a, const B& b, const C& c) {
  if constexpr (EXTRA < 0) mma_sync(d, a, b, c);
  else if constexpr (EXTRA == 0) mma_sync(d, a, b, c);
  else if constexpr (EXTRA == 1) mma_sync(d, a, b, c, true);
  else if constexpr (EXTRA == 2) bmma_sync(d, a, b, c);
  else bmma_sync(d, a, b, c, experimental::bmmaBitOpAND, experimental::bmmaAccumulateOpPOPC);
}
template <class S>
struct Memory {
  typedef S type;
};
template <>
struct Memory<precision::tf32> {
  typedef float type;
};
template <>
struct Memory<experimental::precision::s4> {
  typedef void type;
};
template <>
struct Memory<experimental::precision::u4> {
  typedef void type;
};
template <>
struct Memory<experimental::precision::b1> {
  typedef void type;
};

template <int M, int N, int K, class T, class LayoutA, class LayoutB, class D, class C, int EXTRA>
__global__ void product_kernel(const Input* in, Output* out) {
  const Input& x = in[blockIdx.x];
  Output& y = out[blockIdx.x];
  typedef typename Memory<T>::type S;
  fragment<matrix_a, M, N, K, T, LayoutA> a;
  fragment<matrix_b, M, N, K, T, LayoutB> b;
  fragment<accumulator, M, N, K, C> c;
  fragment<accumulator, M, N, K, D> d;
  load_matrix_sync(a, reinterpret_cast<const S*>(x.a), x.lda);
  load_matrix_sync(b, reinterpret_cast<const S*>(x.b), x.ldb);
  load_matrix_sync(c, reinterpret_cast<const C*>(x.c), x.ldc, x.rows_c ? mem_row_major : mem_col_major);
  registers(a, y.fragments[0]);
  registers(b, y.fragments[1]);
  registers(c, y.fragments[2]);
  if constexpr (sizeof(C) == sizeof(D)) {
    if (x.in_place) {
      multiply<EXTRA>(c, a, b, c);
      d = c;
    } else multiply<EXTRA>(d, a, b, c);
  } else multiply<EXTRA>(d, a, b, c);
  registers(d, y.fragments[3]);
  store_matrix_sync(reinterpret_cast<D*>(y.d), d, x.ldd, x.rows_d ? mem_row_major : mem_col_major);
}

// The same with the matrices in shared memory.
template <int M, int N, int K, class T, class LayoutA, class LayoutB, class D, class C, int EXTRA>
__global__ void shared_kernel(const Input* in, Output* out) {
  __shared__ Input x;
  __shared__ uint32_t result[512];
  uint32_t* words = reinterpret_cast<uint32_t*>(&x);
  for (unsigned i = threadIdx.x; i < sizeof x / 4; i += blockDim.x) words[i] = reinterpret_cast<const uint32_t*>(in + blockIdx.x)[i];
  for (unsigned i = threadIdx.x; i < 512; i += blockDim.x) result[i] = 0xA5A5A5A5u;
  __syncthreads();
  typedef typename Memory<T>::type S;
  fragment<matrix_a, M, N, K, T, LayoutA> a;
  fragment<matrix_b, M, N, K, T, LayoutB> b;
  fragment<accumulator, M, N, K, C> c;
  load_matrix_sync(a, reinterpret_cast<const S*>(x.a), x.lda);
  load_matrix_sync(b, reinterpret_cast<const S*>(x.b), x.ldb);
  load_matrix_sync(c, reinterpret_cast<const C*>(x.c), x.ldc, x.rows_c ? mem_row_major : mem_col_major);
  multiply<EXTRA>(c, a, b, c);
  store_matrix_sync(reinterpret_cast<C*>(result), c, x.ldd, x.rows_d ? mem_row_major : mem_col_major);
  __syncthreads();
  for (unsigned i = threadIdx.x; i < 512; i += blockDim.x) reinterpret_cast<uint32_t*>(out[blockIdx.x].d)[i] = result[i];
}

// fill_fragment: the registers of each kind of fragment, for a number in two forms.
template <class F, class V>
__device__ void filled(uint32_t* out, V v) {
  F f;
  fill_fragment(f, v);
  uint32_t words[8] = {};
  memcpy(words, f.x, sizeof f.x);
  for (int i = 0; i < 8; i++) out[8 * threadIdx.x + i] = words[i];
}
__global__ void fill_kernel(const uint32_t* bits, uint32_t* out) {
  const uint32_t v = bits[blockIdx.x];
  uint32_t* to = out + 11 * 256 * blockIdx.x;
  float f;
  memcpy(&f, &v, 4);
  double d;
  const uint64_t wide = uint64_t(v) << 32 | ~v;
  memcpy(&d, &wide, 8);
  __half h;
  __nv_bfloat16 b;
  memcpy(&h, &v, 2), memcpy(&b, &v, 2);
  filled<fragment<matrix_a, 16, 16, 16, __half, row_major>>(to, h);
  filled<fragment<matrix_b, 32, 8, 16, __nv_bfloat16, col_major>>(to + 256, b);
  filled<fragment<matrix_a, 32, 8, 16, signed char, col_major>>(to + 512, (signed char)v);
  filled<fragment<matrix_b, 16, 16, 16, unsigned char, row_major>>(to + 768, (unsigned char)v);
  filled<fragment<matrix_a, 16, 16, 8, precision::tf32, row_major>>(to + 1024, f);
  filled<fragment<matrix_b, 8, 8, 4, double, row_major>>(to + 1280, d);
  filled<fragment<matrix_a, 8, 8, 32, experimental::precision::u4, row_major>>(to + 1536, v);
  filled<fragment<matrix_b, 8, 8, 32, experimental::precision::s4, col_major>>(to + 1792, (int)v);
  filled<fragment<matrix_a, 8, 8, 128, experimental::precision::b1, row_major>>(to + 2048, v);
  filled<fragment<accumulator, 8, 32, 16, int>>(to + 2304, (int)v);
  filled<fragment<accumulator, 16, 16, 16, float>>(to + 2560, f);
}

// __float_to_tf32 of every upper 20 bits, with four lower ends.
__global__ void tf32_kernel(uint32_t first, uint32_t* out) {
  const uint32_t i = first + blockIdx.x * blockDim.x + threadIdx.x, low[] = {0, 1, 0x800, 0xFFF};
  for (int k = 0; k < 4; k++) {
    const uint32_t x = i << 12 | low[k];
    float f;
    memcpy(&f, &x, 4);
    f = __float_to_tf32(f);
    memcpy(&out[4 * (i - first) + k], &f, 4);
  }
}

// C = A B for matrices of `tiles` tiles of 16 x 16 a side, each warp with one tile of C at a time.
template <class T>
__global__ void gemm_kernel(const T* a, const T* b, float* c, int tiles) {
  const int side = 16 * tiles, tile = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, row = tile / tiles, column = tile % tiles;
  if (tile >= tiles * tiles) return;
  fragment<accumulator, 16, 16, 16, float> sum;
  fill_fragment(sum, 0.0f);
  for (int k = 0; k < tiles; k++) {
    fragment<matrix_a, 16, 16, 16, T, row_major> x;
    fragment<matrix_b, 16, 16, 16, T, row_major> y;
    load_matrix_sync(x, a + 16 * row * side + 16 * k, side);
    load_matrix_sync(y, b + 16 * k * side + 16 * column, side);
    mma_sync(sum, x, y, sum);
  }
  for (int i = 0; i < sum.num_elements; i++) sum.x[i] *= 0.5f;
  store_matrix_sync(c + 16 * row * side + 16 * column, sum, side, mem_row_major);
}

#endif
