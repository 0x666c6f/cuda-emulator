// SPDX-License-Identifier: Apache-2.0
// Compile with nvcc -arch=sm_121a for GB10 capture, with g++ -I$CUDA/include
// for CUDA host reference, or include from packed.cpp for cuda-emulator CPU replay.
#define __NV_NO_VECTOR_DEPRECATION_DIAG
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Packed = __nv_fp8x4_ue5m3;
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
  // and all 65,536 high-half (z,w) pairs via bijection j.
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

#ifdef __CUDACC__
static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(5);
  }
}
#endif

int main() {
  std::vector<Input> inputs(count);
  std::vector<Codes> codes(count);
  std::vector<Values> values(count);
  if (std::fread(inputs.data(), sizeof(Input), count, stdin) != count ||
      std::getc(stdin) != EOF || std::ferror(stdin)) return 2;
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 3;
  std::fprintf(stderr, "GB10 sm_%d%d runtime=%d\n", p.major, p.minor, CUDART_VERSION);
  Input* a;
  Codes* b;
  Values* c;
  check(cudaMalloc(&a, count * sizeof(Input)));
  check(cudaMalloc(&b, count * sizeof(Codes)));
  check(cudaMalloc(&c, count * sizeof(Values)));
  check(cudaMemcpy(a, inputs.data(), count * sizeof(Input), cudaMemcpyHostToDevice));
  check(cudaMemset(b, 0xa5, count * sizeof(Codes)));
  check(cudaMemset(c, 0xa5, count * sizeof(Values)));
  probe<<<count / 128, 128>>>(a, b, c);
  check(cudaGetLastError());
  check(cudaMemcpy(codes.data(), b, count * sizeof(Codes), cudaMemcpyDeviceToHost));
  check(cudaMemcpy(values.data(), c, count * sizeof(Values), cudaMemcpyDeviceToHost));
  check(cudaFree(c));
  check(cudaFree(b));
  check(cudaFree(a));
#else
  for (unsigned i = 0; i < count; ++i) probe(inputs.data(), codes.data(), values.data(), i);
#endif
  return std::fwrite(codes.data(), sizeof(Codes), count, stdout) != count ||
         std::fwrite(values.data(), sizeof(Values), count, stdout) != count || std::fflush(stdout);
}
