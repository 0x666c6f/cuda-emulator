// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

constexpr unsigned count = 65536, stride = 14;
#ifdef __CUDACC__
__global__ void convert(unsigned* out) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
#else
void convert(unsigned* out, unsigned i) {
#endif
  out += stride * i;
  const auto lo = static_cast<unsigned char>(i);
  const auto p = static_cast<unsigned short>(i);
  for (int index = 0; index != 2; ++index) {
    auto k = index ? __NV_E5M2 : __NV_E4M3;
    *out++ = __nv_cvt_fp8_to_halfraw(lo, k).x;
    auto h = __nv_cvt_fp8x2_to_halfraw2(p, k);
    *out++ = h.x | (unsigned(h.y) << 16);
    *out++ = __nv_cvt_fp8_to_bf16raw(lo, k).x;
    auto b = __nv_cvt_fp8x2_to_bf162raw(p, k);
    *out++ = b.x | (unsigned(b.y) << 16);
  }
  *out++ = __nv_cvt_e8m0_to_bf16raw(lo).x;
  auto s = __nv_cvt_e8m0x2_to_bf162raw(p);
  *out++ = s.x | (unsigned(s.y) << 16);
  *out++ = __nv_cvt_ue5m3_to_halfraw(lo).x;
  auto h = __nv_cvt_ue5m3x2_to_halfraw2(p);
  *out++ = h.x | (unsigned(h.y) << 16);
  *out++ = __nv_cvt_ue5m3_to_bf16raw(lo).x;
  auto b = __nv_cvt_ue5m3x2_to_bf162raw(p);
  *out++ = b.x | (unsigned(b.y) << 16);
}
#ifdef __CUDACC__
static void check(cudaError_t v) {
  if (v != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(v)); std::exit(5); }
}
#endif
int main() {
  std::vector<unsigned> output(stride * count);
#ifdef __CUDACC__
  int n;
  check(cudaGetDeviceCount(&n));
  if (n != 1) return 3;
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  std::fprintf(stderr, "GB10 sm_%d%d runtime=%d\n", p.major, p.minor, CUDART_VERSION);
  unsigned* b;
  check(cudaMalloc(&b, sizeof(unsigned) * output.size()));
  check(cudaMemset(b, 0xa5, sizeof(unsigned) * output.size()));
  convert<<<count / 128, 128>>>(b);
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
  check(cudaMemcpy(output.data(), b, sizeof(unsigned) * output.size(), cudaMemcpyDeviceToHost));
  check(cudaFree(b));
#else
  for (unsigned i = 0; i < count; ++i) convert(output.data(), i);
#endif
  return std::fwrite(output.data(), sizeof(unsigned), output.size(), stdout) != output.size() || std::fflush(stdout);
}
