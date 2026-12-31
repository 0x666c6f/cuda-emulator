// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp8.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {
struct Inputs {
  uint64_t double_bits[2];
  uint32_t float_bits[2];
  uint16_t half_bits[2];
  uint16_t bf16_bits[2];
};

// Negative zero and a positive-zero control, each beside 2^-17.
constexpr Inputs inputs[] = {
    // Exact midpoint.
    {{0x8000000000000000ull, 0x3ee0000000000000ull},
     {0x80000000u, 0x37000000u}, {0x8000u, 0x0080u}, {0x8000u, 0x3700u}},
    {{0x0000000000000000ull, 0x3ee0000000000000ull},
     {0x00000000u, 0x37000000u}, {0x0000u, 0x0080u}, {0x0000u, 0x3700u}},
    // One source ULP above the midpoint.
    {{0x8000000000000000ull, 0x3ee0000000000001ull},
     {0x80000000u, 0x37000001u}, {0x8000u, 0x0081u}, {0x8000u, 0x3701u}},
    {{0x0000000000000000ull, 0x3ee0000000000001ull},
     {0x00000000u, 0x37000001u}, {0x0000u, 0x0081u}, {0x0000u, 0x3701u}},
};
constexpr unsigned words_per_input = 2 * 2 * 4;
constexpr unsigned input_count = sizeof(inputs) / sizeof(inputs[0]);

#ifdef __CUDACC__
__host__ __device__
#endif
void probe(const Inputs& in, uint16_t* out) {
  double d[2];
  float f[2];
  memcpy(d, in.double_bits, sizeof(d));
  memcpy(f, in.float_bits, sizeof(f));
  const __nv_saturation_t saturations[] = {__NV_NOSAT, __NV_SATFINITE};

  for (auto sat : saturations) {
    for (unsigned lo = 0; lo < 2; ++lo) {
      const unsigned hi = 1 - lo;
      *out++ = __nv_cvt_double2_to_fp8x2({d[lo], d[hi]}, sat, __NV_E5M2);
      *out++ = __nv_cvt_float2_to_fp8x2({f[lo], f[hi]}, sat, __NV_E5M2);
      *out++ = __nv_cvt_halfraw2_to_fp8x2({in.half_bits[lo], in.half_bits[hi]}, sat, __NV_E5M2);
      *out++ = __nv_cvt_bfloat16raw2_to_fp8x2({in.bf16_bits[lo], in.bf16_bits[hi]}, sat, __NV_E5M2);
    }
  }
}

#ifdef __CUDACC__
__global__ void capture(const Inputs* in, uint16_t* out) {
  for (unsigned i = 0; i < input_count; ++i) {
    probe(in[i], out + i * words_per_input);
  }
}
#endif
}  // namespace

int main() {
  uint16_t out[input_count * words_per_input];
#ifdef __CUDACC__
  Inputs* in = nullptr;
  uint16_t* device_out = nullptr;
  if (cudaMalloc(&in, sizeof(inputs)) != cudaSuccess ||
      cudaMalloc(&device_out, sizeof(out)) != cudaSuccess ||
      cudaMemcpy(in, &inputs, sizeof(inputs), cudaMemcpyHostToDevice) != cudaSuccess) return 1;
  capture<<<1, 1>>>(in, device_out);
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpy(out, device_out, sizeof(out), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaFree(in) != cudaSuccess || cudaFree(device_out) != cudaSuccess) return 2;
#else
  for (unsigned i = 0; i < input_count; ++i) {
    probe(inputs[i], out + i * words_per_input);
  }
#endif
  return std::fwrite(out, 1, sizeof(out), stdout) == sizeof(out) ? 0 : 3;
}
