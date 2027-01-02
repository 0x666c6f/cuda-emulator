// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 sm_121a GB10 capture source for tests/libcudacxx_pcg_copy (gpuq job 775).
#include "cases.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void pcg_constexpr_copy_kernel(uint64_t* out) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    pcg_constexpr_copy::run_all(out);
  }
}

static void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
    std::exit(2);
  }
}

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <output.bin>\n", argv[0]);
    return 1;
  }
  using namespace pcg_constexpr_copy;
  const size_t bytes = static_cast<size_t>(kTotalWords) * sizeof(uint64_t);
  uint64_t* d_out = nullptr;
  check_cuda(cudaMalloc(&d_out, bytes), "cudaMalloc");
  check_cuda(cudaMemset(d_out, 0, bytes), "cudaMemset");

  pcg_constexpr_copy_kernel<<<1, 32>>>(d_out);
  check_cuda(cudaGetLastError(), "kernel launch");
  check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

  std::vector<uint64_t> h_out(kTotalWords, 0ull);
  check_cuda(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
  check_cuda(cudaFree(d_out), "cudaFree");

  FILE* f = std::fopen(argv[1], "wb");
  if (!f || std::fwrite(h_out.data(), sizeof(uint64_t), h_out.size(), f) != h_out.size()) {
    std::perror("write");
    if (f) std::fclose(f);
    return 3;
  }
  std::fclose(f);
  return 0;
}
