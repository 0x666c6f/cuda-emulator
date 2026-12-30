// SPDX-License-Identifier: Apache-2.0
// Compile with nvcc -arch=sm_121a for GB10 capture, with g++ -I$CUDA/include
// for CUDA host reference, or include from packed.cpp for cuda-emulator CPU replay.
#define __NV_NO_VECTOR_DEPRECATION_DIAG
#include <cuda_fp6.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

constexpr unsigned count = 65536;
// Pairs from small_float/narrow.py combined into 4-lane quads.
struct Input {
  double d[2];
  float f[2];
  unsigned short h[2], b[2];
  unsigned unused[4];
};
struct Codes { uint32_t code[6]; };
struct Values { uint32_t word[5]; };
static_assert(sizeof(Input) == 48 && sizeof(Codes) == 24 && sizeof(Values) == 20);

template <class Packed>
#ifdef __CUDACC__
__global__ void probe(const Input* in, Codes* codes, Values* values) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
#else
void probe(const Input* in, Codes* codes, Values* values, unsigned i) {
#endif
  const unsigned j = (i * 25173u + 13849u) & 65535u;
  const auto& lo = in[i];
  const auto& hi = in[j];
  const __half2 hlo{__ushort_as_half(lo.h[0]), __ushort_as_half(lo.h[1])};
  const __half2 hhi{__ushort_as_half(hi.h[0]), __ushort_as_half(hi.h[1])};
  const __nv_bfloat162 blo{__ushort_as_bfloat16(lo.b[0]), __ushort_as_bfloat16(lo.b[1])};
  const __nv_bfloat162 bhi{__ushort_as_bfloat16(hi.b[0]), __ushort_as_bfloat16(hi.b[1])};
  const float4 f4{lo.f[0], lo.f[1], hi.f[0], hi.f[1]};
  const double4 d4{lo.d[0], lo.d[1], hi.d[0], hi.d[1]};
  const double4_16a d4_16{lo.d[0], lo.d[1], hi.d[0], hi.d[1]};
  const double4_32a d4_32{lo.d[0], lo.d[1], hi.d[0], hi.d[1]};
  codes[i] = {{Packed(hlo, hhi).__x, Packed(blo, bhi).__x, Packed(f4).__x,
               Packed(d4).__x, Packed(d4_16).__x, Packed(d4_32).__x}};
  // Probe 65,536 packed 32-bit encodings sweeping all 65,536 low-half (x,y) pairs
  // and all 65,536 high-half (z,w) pairs via bijection j (covering all 4,096 canonical
  // 6-bit pairs and all high-bit byte combinations 0x40..0xFF).
  Packed a{};
  auto& v = values[i].word;
  v[0] = a.__x;
  a.__x = static_cast<uint32_t>(i) | (static_cast<uint32_t>(j) << 16);
  const float4 of = static_cast<float4>(a);
  memcpy(&v[1], &of.x, sizeof(of.x));
  memcpy(&v[2], &of.y, sizeof(of.y));
  memcpy(&v[3], &of.z, sizeof(of.z));
  memcpy(&v[4], &of.w, sizeof(of.w));
}

template <class Packed>
static void run_one(const std::vector<Input>& in) {
  std::vector<Codes> codes(count);
  std::vector<Values> values(count);
#ifdef __CUDACC__
  Input* d_in = nullptr;
  Codes* d_codes = nullptr;
  Values* d_values = nullptr;
  if (cudaMalloc(&d_in, in.size() * sizeof(Input)) != cudaSuccess ||
      cudaMalloc(&d_codes, codes.size() * sizeof(Codes)) != cudaSuccess ||
      cudaMalloc(&d_values, values.size() * sizeof(Values)) != cudaSuccess ||
      cudaMemcpy(d_in, in.data(), in.size() * sizeof(Input), cudaMemcpyHostToDevice) != cudaSuccess)
    abort();
  probe<Packed><<<count / 256, 256>>>(d_in, d_codes, d_values);
  if (cudaDeviceSynchronize() != cudaSuccess ||
      cudaMemcpy(codes.data(), d_codes, codes.size() * sizeof(Codes), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(values.data(), d_values, values.size() * sizeof(Values), cudaMemcpyDeviceToHost) != cudaSuccess)
    abort();
  cudaFree(d_in);
  cudaFree(d_codes);
  cudaFree(d_values);
#else
  for (unsigned i = 0; i < count; ++i) probe<Packed>(in.data(), codes.data(), values.data(), i);
#endif
  if (fwrite(codes.data(), sizeof(Codes), codes.size(), stdout) != codes.size() ||
      fwrite(values.data(), sizeof(Values), values.size(), stdout) != values.size())
    abort();
}

int main() {
  std::vector<Input> in(count);
  if (fread(in.data(), sizeof(Input), count, stdin) != count) return 1;
  run_one<__nv_fp6x4_e3m2>(in);
  run_one<__nv_fp6x4_e2m3>(in);
  return 0;
}
