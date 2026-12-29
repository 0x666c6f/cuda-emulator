// SPDX-License-Identifier: Apache-2.0
// The answers of the emulator, from the same kernel as in device.cu.
#define CUDA_EMU_ENABLE_VECTORS
#include "api.h"
#include "cuda_builtins.h"
#include "cases.h"

template <class Case> static void kernel(const Input* in, u64* out, u32 n) {
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = Case::answer(in[i]);
}
alignas(128) static unsigned char shared[4096];
int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  const u32 n = argc > 1 ? atoi(argv[1]) : 65536;
  std::vector<Input> in(n);
  std::vector<u64> out(n);
  for (u32 i = 0; i < n; ++i) in[i] = input(i);
#define X(name)                                                                                      \
  emu::run_grid((n + 255) / 256, 256, 0, [&] { kernel<Case_##name>(in.data(), out.data(), n); });    \
  puts(#name), fwrite(out.data(), 8, n, stdout);
  CASES
}
