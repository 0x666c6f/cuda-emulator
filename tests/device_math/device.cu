// SPDX-License-Identifier: Apache-2.0
// The answers of the GPU: CUDA's own functions over the same inputs. Nothing of the emulator is in this file.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "cases.h"
extern "C" __device__ float powif(float, int);

template <int S> __global__ void run(uint32_t* out, unsigned* differ, uint32_t from, bool all) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t v[2];
  ANSWER(S, from + i, all, v, const float* f = reinterpret_cast<const float*>(p))
  if (!same) atomicAdd(differ, 1u);
  constexpr int words = kWords[S];
  for (int k = 0; k < words; ++k) out[i * words + k] = v[k];
}
static void ok(cudaError_t e) {
  if (e != cudaSuccess) fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), exit(3);
}
template <int S> static void launch(int set, uint32_t* d, unsigned* n, uint32_t from, uint32_t blocks, bool all) {
  if (set == S) run<S><<<blocks, 256>>>(d, n, from, all);
  else if constexpr (S + 1 < kSets) launch<S + 1>(set, d, n, from, blocks, all);
}
void answers(int set, uint32_t* out, uint32_t from, uint32_t count, bool all) {
  static uint32_t* d;
  static unsigned* n;
  if (!d) ok(cudaMalloc(&d, 8ull * (count + 255))), ok(cudaMalloc(&n, 4)), ok(cudaMemset(n, 0, 4));
  launch<0>(set, d, n, from, (count + 255) / 256, all);
  ok(cudaGetLastError());
  ok(cudaMemcpy(out, d, 4ull * kWords[set] * count, cudaMemcpyDeviceToHost));
  unsigned differ;
  ok(cudaMemcpy(&differ, n, 4, cudaMemcpyDeviceToHost));
  if (differ) fprintf(stderr, "a long function and its long long one differ, or two names of abs\n"), exit(4);
}
