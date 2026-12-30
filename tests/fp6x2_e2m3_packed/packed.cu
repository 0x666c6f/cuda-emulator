// SPDX-License-Identifier: Apache-2.0
// Compile with nvcc -arch=sm_121a for GB10 capture, with g++ -I$CUDA/include
// for CUDA host reference, or include from packed.cpp for cuda-emulator CPU replay.
#include <cuda_fp6.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Packed = __nv_fp6x2_e2m3;
constexpr unsigned count = 65536;
// Both elements of each pair from small_float/finite.py.
struct Input {
  double d[2];
  float f[2];
  unsigned short h[2], b[2];
  unsigned unused[4];
};
struct Codes { uint16_t code[4]; };
struct Values { uint32_t word[5]; };
static_assert(sizeof(Input) == 48 && sizeof(Codes) == 8 && sizeof(Values) == 20);

#ifdef __CUDACC__
__global__ void probe(const Input* in, Codes* codes, Values* values) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
#else
void probe(const Input* in, Codes* codes, Values* values, unsigned i) {
#endif
  const auto& x = in[i];
  const __half2 h2{__ushort_as_half(x.h[0]), __ushort_as_half(x.h[1])};
  const __nv_bfloat162 b2{__ushort_as_bfloat16(x.b[0]), __ushort_as_bfloat16(x.b[1])};
  const float2 f2{x.f[0], x.f[1]};
  const double2 d2{x.d[0], x.d[1]};
  codes[i] = {{Packed(h2).__x, Packed(b2).__x, Packed(f2).__x, Packed(d2).__x}};
  // Exhaustively probe all 65,536 16-bit words (covering all 4,096 valid canonical
  // lane pairs (0..63, 0..63) plus every high-bit combination).
  Packed a{};
  auto& v = values[i].word;
  v[0] = a.__x;
  a.__x = static_cast<uint16_t>(i);
  const __half2 oh = static_cast<__half2>(a);
  const __nv_bfloat162 ob = static_cast<__nv_bfloat162>(a);
  const float2 of = static_cast<float2>(a);
  v[1] = static_cast<uint32_t>(__half_as_ushort(oh.x)) | (static_cast<uint32_t>(__half_as_ushort(oh.y)) << 16);
  v[2] = static_cast<uint32_t>(__bfloat16_as_ushort(ob.x)) | (static_cast<uint32_t>(__bfloat16_as_ushort(ob.y)) << 16);
  memcpy(&v[3], &of.x, sizeof(of.x));
  memcpy(&v[4], &of.y, sizeof(of.y));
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
