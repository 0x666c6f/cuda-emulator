// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 sm_121a GB10 capture harness for <cuda/bit> (gpuq job 833).
#include "cases.h"

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

__global__ void bit_kernel(uint64_t* dst) {
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 32) {
    dst[tid] = libcudacxx_bit_cases::eval_case(tid);
    dst[tid + 32] = libcudacxx_bit_cases::eval_case(tid + 32);
  }
}

static void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(err));
    std::exit(1);
  }
}

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "Usage: %s <output.bin>\n", argv[0]);
    return 2;
  }

  uint64_t* d_out = nullptr;
  uint64_t h_out[libcudacxx_bit_cases::kTotalWords] = {};
  check_cuda(cudaMalloc(&d_out, sizeof(h_out)), "cudaMalloc");
  check_cuda(cudaMemset(d_out, 0, sizeof(h_out)), "cudaMemset");

  bit_kernel<<<1, 32>>>(d_out);
  check_cuda(cudaGetLastError(), "bit_kernel launch");
  check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  check_cuda(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost), "cudaMemcpy");
  check_cuda(cudaFree(d_out), "cudaFree");

  FILE* f = std::fopen(argv[1], "wb");
  if (!f) {
    std::perror("fopen");
    return 1;
  }
  if (std::fwrite(h_out, sizeof(uint64_t), libcudacxx_bit_cases::kTotalWords, f) !=
      libcudacxx_bit_cases::kTotalWords) {
    std::fclose(f);
    return 1;
  }
  std::fclose(f);
  return 0;
}
