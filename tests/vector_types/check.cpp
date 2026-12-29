// SPDX-License-Identifier: Apache-2.0
// The answers of the emulator, from the same kernel as in device.cu.
#define __NV_NO_VECTOR_DEPRECATION_DIAG
#include "api.h"
#include "cuda_builtins.h"
#include "cases.h"

template <class Case> void kernel(const Input* in, Facts* facts, Answer* out, uint32_t n) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0) Case::facts(facts);
  if (i < n) Case::answer(in[i], out + i);
}
alignas(128) static unsigned char shared[4096];
int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  const uint32_t n = argc > 1 ? atoi(argv[1]) : 4096;
  std::vector<Input> in(n);
  std::vector<Answer> out(n);
  Facts facts;
  for (uint32_t i = 0; i < n; ++i) in[i] = input(i);
#define RUN(T)                                                                                               \
  memset(out.data(), 0xA5, n * sizeof out[0]);                                                               \
  emu::run_grid((n + 255) / 256, 256, 0, [&] { kernel<Case_##T>(in.data(), &facts, out.data(), n); });         \
  puts(#T), fwrite(&facts, sizeof facts, 1, stdout), fwrite(out.data(), sizeof out[0], n, stdout);
#define X(T, B, N, ALIGN) RUN(T)
  VECTORS
  RUN(dim3)
}
