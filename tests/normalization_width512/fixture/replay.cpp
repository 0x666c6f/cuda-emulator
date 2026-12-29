// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "api.h"
#include "cuda_builtins.h"
#endif

constexpr unsigned rows = 11, width = 512, threads = 256, modes = 3;
struct Trace {
  uint32_t partial[8], total, arg, root, split, direct, bf16[2][width];
};
static_assert(sizeof(Trace) == 1037 * 4);

__device__ static float inverse_once(float arg) {
  // FP64 evaluation followed by FP32 conversion. The exact oracle verifies
  // rounding of the selected inputs independently.
#ifdef __CUDACC__
  return __double2float_rn(__ddiv_rn(1.0, __dsqrt_rn(double(arg))));
#else
  return float(1.0 / std::sqrt(double(arg)));
#endif
}

__device__ static uint32_t bf16(float x) {
  const uint32_t w = __float_as_uint(x);
  return (w + 0x7fffu + ((w >> 16) & 1u)) >> 16;
}

__global__ void replay(const uint32_t* input, Trace* output, unsigned order) {
#ifdef __CUDACC__
  __shared__ float partial[8];
#else
  auto* partial = reinterpret_cast<float*>(emu::B.sm);
#endif
  const unsigned lane = threadIdx.x;
  const auto* row = input + blockIdx.x * width;
  Trace& trace = output[blockIdx.x];
  const float x = __uint_as_float(row[lane]);
  const float y = __uint_as_float(row[lane + threads]);
  float sum = __fmaf_rn(y, y, __fmaf_rn(x, x, 0.0f));
  for (int step = 0; step < 5; ++step) {
    const int offset = order == 1 ? 1 << step : 16 >> step;
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, offset));
  }
  if ((lane & 31u) == 0) partial[lane >> 5] = sum;
  __syncthreads();

  float total = 0.0f;
  for (unsigned w = 0; w < 8; ++w)
    total = __fadd_rn(total, partial[order == 2 ? 7-w : w]);

  const float arg = __fadd_rn(__fmul_rn(total, 0x1p-9f), __uint_as_float(0x358637bdu));
#ifdef __CUDACC__
  const float root = __fsqrt_rn(arg);
#else
  const float root = std::sqrt(arg);
#endif
  const float split = __fdiv_rn(1.0f, root);
  const float direct = inverse_once(arg);
  if (lane < 8) trace.partial[lane] = __float_as_uint(partial[lane]);
  if (lane == 0) {
    trace.total = __float_as_uint(total);
    trace.arg = __float_as_uint(arg);
    trace.root = __float_as_uint(root);
    trace.split = __float_as_uint(split);
    trace.direct = __float_as_uint(direct);
  }
  trace.bf16[0][lane] = bf16(__fmul_rn(x, split));
  trace.bf16[0][lane + threads] = bf16(__fmul_rn(y, split));
  trace.bf16[1][lane] = bf16(__fmul_rn(x, direct));
  trace.bf16[1][lane + threads] = bf16(__fmul_rn(y, direct));
}

#ifdef __CUDACC__
static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(3);
  }
}
#endif

int main() {
  uint32_t input[rows * width];
  Trace out[rows * modes];
  if (std::fread(input, sizeof input, 1, stdin) != 1 || std::getc(stdin) != EOF ||
      std::ferror(stdin)) return 2;

#ifdef __CUDACC__
  int count;
  cudaDeviceProp property{};
  check(cudaGetDeviceCount(&count));
  if (count != 1) return 4;
  check(cudaGetDeviceProperties(&property, 0));
  if (property.major != 12 || property.minor != 1) return 4;
  uint32_t* device_input;
  Trace* device_output;
  check(cudaMalloc(&device_input, sizeof input));
  check(cudaMalloc(&device_output, sizeof out));
  check(cudaMemcpy(device_input, input, sizeof input, cudaMemcpyHostToDevice));
  for (unsigned mode = 0; mode < modes; ++mode) {
    replay<<<rows, threads>>>(device_input, device_output + rows * mode, mode);
    check(cudaGetLastError());
  }
  check(cudaMemcpy(out, device_output, sizeof out, cudaMemcpyDeviceToHost));
  check(cudaFree(device_input));
  check(cudaFree(device_output));
#else
  emu::require_build();
  alignas(128) static float shared_data[8 + 1024];
  emu::shared_region(shared_data, sizeof shared_data);
  for (unsigned mode = 0; mode < modes; ++mode)
    emu::run_grid(rows, threads, 8*sizeof(float), [&] { replay(input, out + rows * mode, mode); });
#endif

  return std::fwrite(out, sizeof out, 1, stdout) != 1 || std::fflush(stdout);
}
