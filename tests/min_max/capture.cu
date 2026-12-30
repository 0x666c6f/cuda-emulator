// SPDX-License-Identifier: Apache-2.0
// The answers of the GPU: capture > file. Nothing of the emulator is in this file.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "forms.h"
template <class A, class B> struct Same { static const bool value = false; };
template <class A> struct Same<A, A> { static const bool value = true; };
#define X(name, R, A, B, f)                                                                                                             \
  static_assert(Same<decltype(f(A(), B())), R>::value, #name);                                                                          \
  __global__ void run_##name(uint64_t* out, A* a, B* b) { const int i = blockIdx.x * blockDim.x + threadIdx.x; out[i] = word_of(f(a[i], b[i])); }
FORMS(X)
#undef X
static void ok(cudaError_t e) { if (e != cudaSuccess) fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), exit(3); }
int main() {
  const int n = kOperands * kOperands;
  static uint64_t h[kOperands * kOperands];
  uint64_t* out;
  ok(cudaMalloc(&out, sizeof h));
#define X(name, R, A, B, f)                                                                                                             \
  {                                                                                                                                     \
    static A ha[n]; static B hb[n]; A* a; B* b;                                                                                         \
    for (int i = 0; i < n; ++i) ha[i] = Operand<A>::at(i / kOperands), hb[i] = Operand<B>::at(i % kOperands);                           \
    ok(cudaMalloc(&a, sizeof ha)), ok(cudaMalloc(&b, sizeof hb)), ok(cudaMemcpy(a, ha, sizeof ha, cudaMemcpyHostToDevice)), ok(cudaMemcpy(b, hb, sizeof hb, cudaMemcpyHostToDevice)); \
    run_##name<<<n / 256, 256>>>(out, a, b);                                                                                            \
    ok(cudaGetLastError()), ok(cudaMemcpy(h, out, sizeof h, cudaMemcpyDeviceToHost)), ok(cudaFree(a)), ok(cudaFree(b));                 \
    fwrite(h, 1, sizeof h, stdout);                                                                                                     \
  }
  FORMS(X)
}
