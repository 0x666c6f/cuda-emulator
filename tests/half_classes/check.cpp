// SPDX-License-Identifier: Apache-2.0
// The answers of the emulator, from the same kernel as in device.cu. It includes CUDA's headers by their names alone.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <vector>
#include "api.h"
#include "cuda_builtins.h"
#include "calls.h"

static void kernel(const Input* in, uint64_t* out, uint32_t n, int f) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = answer(f, in[i]);
}
#define C(f, e) #f,
static const char* const kNames[] = {CASES};
#undef C
alignas(128) static unsigned char shared[4096];
int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  const uint32_t n = argc > 1 ? atoi(argv[1]) : 65536;
  std::vector<Input> in(n);
  std::vector<uint64_t> out(n);
  for (uint32_t i = 0; i < n; ++i) in[i] = input(i);
  for (int f = 0; f < kCases; ++f) {
    emu::run_grid((n + 255) / 256, 256, 0, [&] { kernel(in.data(), out.data(), n, f); });
    printf("%s\n", kNames[f]);
    fwrite(out.data(), 8, n, stdout);
  }
}
