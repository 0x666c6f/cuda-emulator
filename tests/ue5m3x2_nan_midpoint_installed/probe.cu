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

// Positive quiet and negative signaling NaNs with payloads, each beside 1.1875.
constexpr Inputs inputs[] = {
    {{0x7ff8000000000042ull, 0x3ff3000000000000ull},
     {0x7fc12345u, 0x3f980000u}, {0x7e55u, 0x3cc0u}, {0x7fc5u, 0x3f98u}},
    {{0xfff0000000000001ull, 0x3ff3000000000000ull},
     {0xff800001u, 0x3f980000u}, {0xfc01u, 0x3cc0u}, {0xff81u, 0x3f98u}},
};
constexpr unsigned words_per_input = 2 * 4 * 2 * 4;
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
  const cudaRoundMode modes[] = {cudaRoundNearest, cudaRoundZero, cudaRoundPosInf, cudaRoundMinInf};

  for (auto sat : saturations) {
    for (auto mode : modes) {
      for (unsigned lo = 0; lo < 2; ++lo) {
        const unsigned hi = 1 - lo;
        *out++ = __nv_cvt_double2_to_ue5m3x2({d[lo], d[hi]}, sat, mode);
        *out++ = __nv_cvt_float2_to_ue5m3x2({f[lo], f[hi]}, sat, mode);
        *out++ = __nv_cvt_half2raw_to_ue5m3x2({in.half_bits[lo], in.half_bits[hi]}, sat, mode);
        *out++ = __nv_cvt_bfloat162raw_to_ue5m3x2({in.bf16_bits[lo], in.bf16_bits[hi]}, sat, mode);
      }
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
