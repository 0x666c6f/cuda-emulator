// SPDX-License-Identifier: Apache-2.0
// <cuda/cmath> in a kernel: cuda::round_down, cuda::neg, cuda::ipow and cuda::prev_power_of_two of int8_t to uint64_t, with edge values.
// (ceil_div, round_up, ilog2, ilog10, isqrt, uabs, mul_hi, fast_mod_div and the other power-of-two functions are in tests/libcudacxx.)
// The same source for nvcc and for the emulator.
// cuda_cmath IN OUT: IN has 4,096 rows of 3 words; OUT gets 32 words of 8 bytes for each row: the 4 functions for each of the 8 types.
#include <cuda/cmath>
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
namespace cs = cuda::std;

template <class T> __device__ void four(uint64_t a, uint64_t b, uint64_t c, uint64_t* o) {
  using U = cs::make_unsigned_t<T>; constexpr T top = cs::numeric_limits<T>::max();
  const T ra = T(a) & top, rb = (T(b) & top) ? T(T(b) & top) : T(1);
#ifdef FAULT_ROUND_UP  // the other way round
  o[0] = U(cuda::round_up(ra, rb));
#else
  o[0] = U(cuda::round_down(ra, rb));
#endif
  o[1] = U(cuda::neg(T(a)));
  if constexpr (cs::is_signed_v<T>) {  // no product that overflows: |base| <= 5 and exponents up to where 5^e still fits
    constexpr int most = sizeof(T) == 1 ? 3 : sizeof(T) == 2 ? 6 : sizeof(T) == 4 ? 13 : 27;
    const T base = T(int(c % 11) - 5); int e = int((c >> 8) % (most + 3)) - 2; if (base == 0 && e < 0) e = 0;
    o[2] = U(cuda::ipow(base, e));
  } else {
    o[2] = U(cuda::ipow(T(c), int((c >> 8) % 70)));
  }
  o[3] = U(cuda::prev_power_of_two(ra));
}
struct Kernel { __device__ void operator()(const uint64_t* in, uint64_t* out) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; const uint64_t* x = in + 3 * r; uint64_t* o = out + 32 * r;
  four<int8_t>(x[0], x[1], x[2], o); four<uint8_t>(x[0], x[1], x[2], o + 4); four<int16_t>(x[0], x[1], x[2], o + 8); four<uint16_t>(x[0], x[1], x[2], o + 12);
  four<int32_t>(x[0], x[1], x[2], o + 16); four<uint32_t>(x[0], x[1], x[2], o + 20); four<int64_t>(x[0], x[1], x[2], o + 24); four<uint64_t>(x[0], x[1], x[2], o + 28);
} };
constexpr uint32_t kThreads = 256, kBlocks = 16, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint64_t *in, *out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<uint64_t> h(kRows * 32);
  if (!from || !to || std::fread(h.data(), 8, kRows * 3, from) != kRows * 3 || cudaMalloc(&in, kRows * 24) || cudaMalloc(&out, kRows * 256) ||
      cudaMemcpy(in, h.data(), kRows * 24, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 256)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const uint64_t*)in, out); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 256, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 8, kRows * 32, to) != kRows * 32) return 1;
  return std::fclose(to);
}
