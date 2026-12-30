// SPDX-License-Identifier: Apache-2.0
// Compile with nvcc -arch=sm_121a for GB10 capture, with g++ -I$CUDA/include
// for CUDA host reference, or include from scalar.cpp for cuda-emulator CPU replay.
#include <cuda_fp8.h>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Scalar = __nv_fp8_ue5m3;
constexpr unsigned count = 65536;
constexpr unsigned code_count = 256;
// First element of each pair from small_float/narrow.py.
struct Input {
  double d[2];
  float f[2];
  unsigned short h[2], b[2];
  unsigned unused[4];
};
struct Codes { unsigned char code[12]; };
struct Values { uint64_t word[18]; };
static_assert(sizeof(Input) == 48 && sizeof(Codes) == 12 && sizeof(Values) == 144);

#ifdef __CUDACC__
__global__ void probe(const Input* in, Codes* codes, Values* values) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
#else
void probe(const Input* in, Codes* codes, Values* values, unsigned i) {
#endif
  const auto& x = in[i];
  const int s = int(i) - 32768;
  const int si = i == 0 ? INT_MIN : i == 1 ? ((1 << 24) + 1) : i == 2 ? (-(1 << 24) - 1) : i == 65535 ? INT_MAX : s;
  const long sl = i == 0 ? LONG_MIN : i == 1 ? ((1L << 24) + 1) : i == 2 ? (-(1L << 24) - 1) : i == 65535 ? LONG_MAX : long(s);
  const long long sll = i == 0 ? LLONG_MIN : i == 1 ? ((1LL << 53) + 1) : i == 2 ? (-(1LL << 53) - 1) : i == 65535 ? LLONG_MAX : static_cast<long long>(s);
  const unsigned ui = i == 1 ? ((1u << 24) + 1u) : i == 2 ? ((1u << 31) + 1u) : i == 65535 ? UINT_MAX : i;
  const unsigned long ul = i == 1 ? ((1UL << 24) + 1UL) : i == 2 ? ((1UL << 31) + 1UL) : i == 65535 ? ULONG_MAX : static_cast<unsigned long>(i);
  const unsigned long long ull = i == 1 ? ((1ULL << 53) + 1ULL) : i == 2 ? ((1ULL << 63) + 1ULL) : i == 65535 ? ULLONG_MAX : static_cast<unsigned long long>(i);
  codes[i] = {{
      Scalar(__ushort_as_half(x.h[0])).__x, Scalar(__ushort_as_bfloat16(x.b[0])).__x,
      Scalar(x.f[0]).__x, Scalar(x.d[0]).__x,
      Scalar(static_cast<short>(s)).__x, Scalar(si).__x, Scalar(sl).__x, Scalar(sll).__x,
      Scalar(static_cast<unsigned short>(i)).__x, Scalar(ui).__x, Scalar(ul).__x, Scalar(ull).__x}};
  if (i >= code_count) return;
  Scalar a{};
  auto& v = values[i].word;
  v[0] = a.__x;
  a.__x = static_cast<unsigned char>(i);
  v[1] = __half_as_ushort(static_cast<__half>(a));
  v[2] = __bfloat16_as_ushort(static_cast<__nv_bfloat16>(a));
  float f = static_cast<float>(a);
  double d = static_cast<double>(a);
  uint32_t bits;
  memcpy(&bits, &f, sizeof(f));
  v[3] = bits;
  memcpy(&v[4], &d, sizeof(d));
  v[5] = static_cast<bool>(a);
  v[6] = static_cast<signed char>(a);
  v[7] = static_cast<short>(a);
  v[8] = static_cast<int>(a);
  v[9] = static_cast<long>(a);
  v[10] = static_cast<long long>(a);
  v[11] = static_cast<unsigned char>(a);
  v[12] = static_cast<unsigned short>(a);
  v[13] = static_cast<unsigned>(a);
  v[14] = static_cast<unsigned long>(a);
  v[15] = static_cast<unsigned long long>(a);
  v[16] = static_cast<char>(a);
  v[17] = CHAR_MIN < 0;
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
  Values values[code_count];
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
  check(cudaMalloc(&c, sizeof(values)));
  check(cudaMemcpy(a, inputs.data(), count * sizeof(Input), cudaMemcpyHostToDevice));
  check(cudaMemset(b, 0xa5, count * sizeof(Codes)));
  check(cudaMemset(c, 0xa5, sizeof(values)));
  probe<<<count / 128, 128>>>(a, b, c);
  check(cudaGetLastError());
  check(cudaMemcpy(codes.data(), b, count * sizeof(Codes), cudaMemcpyDeviceToHost));
  check(cudaMemcpy(values, c, sizeof(values), cudaMemcpyDeviceToHost));
  check(cudaFree(c));
  check(cudaFree(b));
  check(cudaFree(a));
#else
  for (unsigned i = 0; i < count; ++i) probe(inputs.data(), codes.data(), values, i);
#endif
  return std::fwrite(codes.data(), sizeof(Codes), count, stdout) != count ||
         std::fwrite(values, sizeof(values), 1, stdout) != 1 || std::fflush(stdout);
}
