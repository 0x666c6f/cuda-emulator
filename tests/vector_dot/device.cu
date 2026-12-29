// SPDX-License-Identifier: Apache-2.0
#include "evaluate.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(2);
  }
}

__global__ void dot_probe(const Input* in, Output* out, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[i] = evaluate(in[i]);
}

int main() {
  std::vector<Input> in;
  Input item;
  while (std::fread(&item, 1, sizeof item, stdin) == sizeof item) in.push_back(item);
  if (std::ferror(stdin) || in.empty()) return 1;
  std::vector<Output> out(in.size());
  Input* device_in;
  Output* device_out;
  const auto in_bytes = in.size() * sizeof(Input);
  const auto out_bytes = out.size() * sizeof(Output);
  check(cudaMalloc(&device_in, in_bytes));
  check(cudaMalloc(&device_out, out_bytes));
  check(cudaMemcpy(device_in, in.data(), in_bytes, cudaMemcpyHostToDevice));
  dot_probe<<<(in.size() + 255) / 256, 256>>>(device_in, device_out, unsigned(in.size()));
  check(cudaGetLastError());
  check(cudaMemcpy(out.data(), device_out, out_bytes, cudaMemcpyDeviceToHost));
  check(cudaFree(device_in));
  check(cudaFree(device_out));
  return std::fwrite(out.data(), sizeof(Output), out.size(), stdout) != out.size() || std::fflush(stdout) == EOF;
}
