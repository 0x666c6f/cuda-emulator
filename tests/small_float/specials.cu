// SPDX-License-Identifier: Apache-2.0
// The CUDA 13.5 include chain exposes all three families from cuda_fp4.h.
#include <cuda_fp4.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Each word holds the scalar result and the two-lane result above it.
struct Row { unsigned words[32]; };
static_assert(sizeof(Row) == 128);
constexpr unsigned count = 1u << 25, batch = 1u << 16;

__host__ __device__ static float input(unsigned i) {
  // 23 fraction bits, both signs, exponent all zeroes or all ones.
  unsigned bits = (i & 0x7fffff) | ((i & 0x800000) << 8);
  if (i & 0x1000000) bits |= 0x7f800000;
  float x;
  memcpy(&x, &bits, sizeof(x));
  return x;
}

#ifdef __CUDACC__
__global__ void convert(Row* rows, unsigned base) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
#else
void convert(Row* rows, unsigned base, unsigned i) {
#endif
  const unsigned index = base + i;
  const float2 f{input(index), input(index ^ (count - 1))};
  unsigned* out = rows[i].words;
  for (int r = 0; r < 4; ++r) {
    auto mode = static_cast<cudaRoundMode>(r);
    *out++ = __nv_cvt_float_to_fp4(f.x, __NV_E2M1, mode) |
             (unsigned(__nv_cvt_float2_to_fp4x2(f, __NV_E2M1, mode)) << 8);
    for (int k = 0; k < 2; ++k) {
      auto kind = k ? __NV_E3M2 : __NV_E2M3;
      *out++ = __nv_cvt_float_to_fp6(f.x, kind, mode) |
               (unsigned(__nv_cvt_float2_to_fp6x2(f, kind, mode)) << 8);
    }
    for (int s = 0; s < 2; ++s) {
      auto sat = s ? __NV_SATFINITE : __NV_NOSAT;
      *out++ = __nv_cvt_float_to_e8m0(f.x, sat, mode) |
               (unsigned(__nv_cvt_float2_to_e8m0x2(f, sat, mode)) << 8);
      *out++ = __nv_cvt_float_to_ue5m3(f.x, sat, mode) |
               (unsigned(__nv_cvt_float2_to_ue5m3x2(f, sat, mode)) << 8);
      if (r == 0) {
        for (int k = 0; k < 2; ++k) {
          auto kind = k ? __NV_E5M2 : __NV_E4M3;
          *out++ = __nv_cvt_float_to_fp8(f.x, sat, kind) |
                   (unsigned(__nv_cvt_float2_to_fp8x2(f, sat, kind)) << 8);
        }
      }
    }
  }
}

#ifdef __CUDACC__
static void check(cudaError_t v) {
  if (v != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(v)); std::exit(5); }
}
#endif

int main() {
  std::vector<Row> rows(batch);
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  std::fprintf(stderr, "GB10 sm_%d%d runtime=%d\n", p.major, p.minor, CUDART_VERSION);
  Row* device;
  check(cudaMalloc(&device, batch * sizeof(Row)));
#endif
  // Lossless run encoding avoids writing 4 GiB per replay. Keep the start
  // index and the entire row at each change, followed by the total count.
  Row previous{};
  for (unsigned base = 0; base < count; base += batch) {
#ifdef __CUDACC__
    check(cudaMemset(device, 0xa5, batch * sizeof(Row)));
    convert<<<batch / 128, 128>>>(device, base);
    check(cudaGetLastError());
    check(cudaMemcpy(rows.data(), device, batch * sizeof(Row), cudaMemcpyDeviceToHost));
#else
    for (unsigned i = 0; i < batch; ++i) convert(rows.data(), base, i);
#endif
    for (unsigned i = 0; i < batch; ++i) {
      unsigned index = base + i;
      if (index && !std::memcmp(&previous, &rows[i], sizeof(Row))) continue;
      if (std::fwrite(&index, sizeof(index), 1, stdout) != 1 ||
          std::fwrite(&rows[i], sizeof(Row), 1, stdout) != 1) return 2;
      previous = rows[i];
    }
  }
#ifdef __CUDACC__
  check(cudaFree(device));
#endif
  return std::fwrite(&count, sizeof(count), 1, stdout) != 1 || std::fflush(stdout);
}
