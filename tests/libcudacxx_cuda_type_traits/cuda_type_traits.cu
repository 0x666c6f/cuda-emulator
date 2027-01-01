// SPDX-License-Identifier: Apache-2.0
// <cuda/type_traits> in a kernel and on the host: is_floating_point_v, is_bitwise_comparable_v, is_trivially_copyable_v, is_vector_type_v,
// is_extended_fp_vector_type_v, vector_size_v and scalar_type_t of 16 types (scalars, CUDA's vector types, arrays, pairs, complex numbers
// and structs with and without padding), and vector_type_t and has_vector_type_v. The same source for nvcc and for the emulator.
// cuda_type_traits IN OUT: IN is not read; OUT gets 18 words of 8 bytes from a kernel, then the same 18 from the host.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/array>
#include <cuda/std/complex>
#include <cuda/std/utility>
#include <cuda/stream>
#include <cuda/type_traits>
#include <cuda_runtime.h>
#include <vector_types.h>
#include <cstdint>
#include <cstdio>
namespace cs = cuda::std;
struct Padded { char c; int i; };
struct Packed { int a, b; };
template <class T, class = void> constexpr uint64_t scalar_size = 0;
template <class T> constexpr uint64_t scalar_size<T, cs::void_t<cuda::scalar_type_t<T>>> = sizeof(cuda::scalar_type_t<T>);
template <class T> __host__ __device__ constexpr uint64_t traits() {  // bits 0-4 the five predicates, 8-15 vector_size_v, 16-23 the scalar's size
  return uint64_t(cuda::is_floating_point_v<T>) | uint64_t(cuda::is_bitwise_comparable_v<T>) << 1 | uint64_t(cuda::is_trivially_copyable_v<T>) << 2 |
         uint64_t(cuda::is_vector_type_v<T>) << 3 | uint64_t(cuda::is_extended_fp_vector_type_v<T>) << 4 | uint64_t(cuda::vector_size_v<T>) << 8 |
         scalar_size<T> << 16;
}
__host__ __device__ inline void all(uint64_t* o) {
  o[0] = traits<float>(); o[1] = traits<double>(); o[2] = traits<int>(); o[3] = traits<char>(); o[4] = traits<bool>();
  o[5] = traits<float4>(); o[6] = traits<int2>(); o[7] = traits<uchar3>(); o[8] = traits<double2>(); o[9] = traits<longlong4>();
  o[10] = traits<Padded>(); o[11] = traits<Packed>(); o[12] = traits<float[3]>(); o[13] = traits<cs::array<int, 2>>();
  o[14] = traits<cs::pair<int, float>>(); o[15] = traits<cs::complex<float>>();
  o[16] = uint64_t(cs::is_same_v<cuda::vector_type_t<float, 4>, float4>) | uint64_t(cs::is_same_v<cuda::vector_type_t<int, 2>, int2>) << 1 |
          uint64_t(cs::is_same_v<cuda::vector_type_t<unsigned char, 3>, uchar3>) << 2 | uint64_t(cs::is_same_v<cuda::vector_type_t<double, 1>, double1>) << 3;
  o[17] = uint64_t(cuda::has_vector_type_v<float, 4>) | uint64_t(cuda::has_vector_type_v<double, 3>) << 1 | uint64_t(cuda::has_vector_type_v<char, 16>) << 2 |
          uint64_t(cuda::has_vector_type_v<Padded, 2>) << 3 | uint64_t(cuda::has_vector_type_v<long long, 4>) << 4;
#ifdef FAULT_SWAP  // two types the other way round
  const uint64_t t = o[5]; o[5] = o[6]; o[6] = t;
#endif
}
struct Kernel { __device__ void operator()(uint64_t* o) const { if (threadIdx.x == 0) all(o); } };
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint64_t* d; uint64_t h[36]; FILE* to = std::fopen(argv[2], "wb");
  if (!to || cudaMalloc(&d, 18 * 8) || cudaMemset(d, 0xC3, 18 * 8)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<32>(), cuda::grid_dims(1)), Kernel{}, d); stream.sync();
  if (cudaMemcpy(h, d, 18 * 8, cudaMemcpyDeviceToHost)) return 1;
  all(h + 18);
  if (std::fwrite(h, 8, 36, to) != 36) return 1;
  return std::fclose(to);
}
