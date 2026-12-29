// Build the same calls with CUDA 13.5 or the CPU headers.
#include <cuda_fp4.h>
#include <cuda_fp6.h>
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
constexpr unsigned count = 65536, stride = 108;
#ifdef __CUDACC__
__global__ void convert(const Input* in, unsigned* out) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
#else
void convert(const Input* in, unsigned* out, unsigned i) {
#endif
  const auto x = in[i];
  out += stride * i;
  const __half_raw h{x.h.x};
  const __nv_bfloat16_raw b{x.b.x};
  for (int k = 0; k < 3; ++k) {
    auto kind = k == 1 ? __NV_E2M3 : __NV_E3M2;
    for (int r = 0; r < 4; ++r) {
      auto mode = static_cast<cudaRoundMode>(r);
      if (k == 0) {
        *out++ = __nv_cvt_double_to_fp4(x.d.x, __NV_E2M1, mode);
        *out++ = __nv_cvt_double2_to_fp4x2(x.d, __NV_E2M1, mode);
        *out++ = __nv_cvt_float_to_fp4(x.f.x, __NV_E2M1, mode);
        *out++ = __nv_cvt_float2_to_fp4x2(x.f, __NV_E2M1, mode);
        *out++ = __nv_cvt_halfraw_to_fp4(h, __NV_E2M1, mode);
        *out++ = __nv_cvt_halfraw2_to_fp4x2(x.h, __NV_E2M1, mode);
        *out++ = __nv_cvt_bfloat16raw_to_fp4(b, __NV_E2M1, mode);
        *out++ = __nv_cvt_bfloat16raw2_to_fp4x2(x.b, __NV_E2M1, mode);
      } else {
        *out++ = __nv_cvt_double_to_fp6(x.d.x, kind, mode);
        *out++ = __nv_cvt_double2_to_fp6x2(x.d, kind, mode);
        *out++ = __nv_cvt_float_to_fp6(x.f.x, kind, mode);
        *out++ = __nv_cvt_float2_to_fp6x2(x.f, kind, mode);
        *out++ = __nv_cvt_halfraw_to_fp6(h, kind, mode);
        *out++ = __nv_cvt_halfraw2_to_fp6x2(x.h, kind, mode);
        *out++ = __nv_cvt_bfloat16raw_to_fp6(b, kind, mode);
        *out++ = __nv_cvt_bfloat16raw2_to_fp6x2(x.b, kind, mode);
      }
    }
    const unsigned p = x.packed;
    if (k == 0) {
      *out++ = __nv_cvt_fp4_to_halfraw(static_cast<unsigned char>(p), __NV_E2M1).x;
      auto a = __nv_cvt_fp4x2_to_halfraw2(p & 255, __NV_E2M1);
      *out++ = a.x | (unsigned(a.y) << 16);
      *out++ = __nv_cvt_fp4_to_bf16raw(static_cast<unsigned char>(p), __NV_E2M1).x;
      auto c = __nv_cvt_fp4x2_to_bf162raw(p & 255, __NV_E2M1);
      *out++ = c.x | (unsigned(c.y) << 16);
    } else {
      *out++ = __nv_cvt_fp6_to_halfraw(static_cast<unsigned char>(p), kind).x;
      auto a = __nv_cvt_fp6x2_to_halfraw2(static_cast<unsigned short>(p), kind);
      *out++ = a.x | (unsigned(a.y) << 16);
      *out++ = __nv_cvt_fp6_to_bf16raw(static_cast<unsigned char>(p), kind).x;
      auto c = __nv_cvt_fp6x2_to_bf162raw(static_cast<unsigned short>(p), kind);
      *out++ = c.x | (unsigned(c.y) << 16);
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
