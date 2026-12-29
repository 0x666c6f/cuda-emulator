// Build the same calls with CUDA 13.5 or the CPU headers.
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct Input {
  double2 d;
  float2 f;
  __half2_raw h;
  __nv_bfloat162_raw b;
  unsigned packed;
  unsigned reserved[3];
};
static_assert(sizeof(Input) == 48);
constexpr unsigned count = 65536, stride = 144;
#ifdef __CUDACC__
__global__ void convert(const Input* in, unsigned* out) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
#else
void convert(const Input* in, unsigned* out, unsigned i) {
#endif
  const auto x = in[i];
  out += stride * i;
  for (int j = 0; j < 2; ++j) {
    auto sat = j ? __NV_SATFINITE : __NV_NOSAT;
    for (int k = 0; k < 2; ++k) {
      auto kind = k ? __NV_E5M2 : __NV_E4M3;
      *out++ = __nv_cvt_double_to_fp8(x.d.x, sat, kind);
      *out++ = __nv_cvt_double2_to_fp8x2(x.d, sat, kind);
      *out++ = __nv_cvt_float_to_fp8(x.f.x, sat, kind);
      *out++ = __nv_cvt_float2_to_fp8x2(x.f, sat, kind);
      *out++ = __nv_cvt_halfraw_to_fp8(__half_raw{x.h.x}, sat, kind);
      *out++ = __nv_cvt_halfraw2_to_fp8x2(x.h, sat, kind);
      *out++ = __nv_cvt_bfloat16raw_to_fp8(__nv_bfloat16_raw{x.b.x}, sat, kind);
      *out++ = __nv_cvt_bfloat16raw2_to_fp8x2(x.b, sat, kind);
    }
    for (int r = 0; r < 4; ++r) {
      auto mode = static_cast<cudaRoundMode>(r);
      *out++ = __nv_cvt_double_to_e8m0(x.d.x, sat, mode);
      *out++ = __nv_cvt_double2_to_e8m0x2(x.d, sat, mode);
      *out++ = __nv_cvt_float_to_e8m0(x.f.x, sat, mode);
      *out++ = __nv_cvt_float2_to_e8m0x2(x.f, sat, mode);
      *out++ = __nv_cvt_bfloat16raw_to_e8m0(__nv_bfloat16_raw{x.b.x}, sat, mode);
      *out++ = __nv_cvt_bfloat162raw_to_e8m0x2(x.b, sat, mode);
      *out++ = __nv_cvt_double_to_ue5m3(x.d.x, sat, mode);
      *out++ = __nv_cvt_double2_to_ue5m3x2(x.d, sat, mode);
      *out++ = __nv_cvt_float_to_ue5m3(x.f.x, sat, mode);
      *out++ = __nv_cvt_float2_to_ue5m3x2(x.f, sat, mode);
      *out++ = __nv_cvt_halfraw_to_ue5m3(__half_raw{x.h.x}, sat, mode);
      *out++ = __nv_cvt_half2raw_to_ue5m3x2(x.h, sat, mode);
      *out++ = __nv_cvt_bfloat16raw_to_ue5m3(__nv_bfloat16_raw{x.b.x}, sat, mode);
      *out++ = __nv_cvt_bfloat162raw_to_ue5m3x2(x.b, sat, mode);
    }
  }
}

#ifdef __CUDACC__
static void check(cudaError_t v) {
  if (v != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(v)); std::exit(5); }
}
#endif
int main() {
  std::vector<Input> input(count);
  std::vector<unsigned> output(stride * count);
  if (std::fread(input.data(), sizeof(Input), count, stdin) != count ||
      std::getc(stdin) != EOF || std::ferror(stdin)) return 2;
#ifdef __CUDACC__
  int n;
  check(cudaGetDeviceCount(&n));
  if (n != 1) return 3;
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  std::fprintf(stderr, "GB10 sm_%d%d runtime=%d\n", p.major, p.minor, CUDART_VERSION);
  Input* a;
  unsigned* b;
  check(cudaMalloc(&a, sizeof(Input) * count));
  check(cudaMalloc(&b, sizeof(unsigned) * output.size()));
  check(cudaMemcpy(a, input.data(), sizeof(Input) * count, cudaMemcpyHostToDevice));
  check(cudaMemset(b, 0xa5, sizeof(unsigned) * output.size()));
  convert<<<count / 128, 128>>>(a, b);
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
  check(cudaMemcpy(output.data(), b, sizeof(unsigned) * output.size(), cudaMemcpyDeviceToHost));
  check(cudaFree(b));
  check(cudaFree(a));
#else
  for (unsigned i = 0; i < count; ++i) convert(input.data(), output.data(), i);
#endif
  return std::fwrite(output.data(), sizeof(unsigned), output.size(), stdout) != output.size() || std::fflush(stdout);
}
