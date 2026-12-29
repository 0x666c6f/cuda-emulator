// SPDX-License-Identifier: Apache-2.0
// device CASES OP > words      Only for the cases that manifest.json calls defined. Nothing of the emulator is in this file.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include "kernel.h"

static void ok(cudaError_t e) {
  if (e != cudaSuccess) fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), exit(3);
}
int main(int argc, char** argv) {
  FILE* const f = argc == 3 ? fopen(argv[1], "rb") : nullptr;
  if (!f) return 2;
  std::vector<Case> cases;
  for (Case c; fread(&c, sizeof c, 1, f) == 1;) cases.push_back(c);
  std::vector<uint32_t> out(64 * cases.size(), kUnset);
  Case* a;
  uint32_t* b;
  ok(cudaMalloc(&a, cases.size() * sizeof(Case))), ok(cudaMalloc(&b, 4 * out.size()));
  ok(cudaMemcpy(a, cases.data(), cases.size() * sizeof(Case), cudaMemcpyHostToDevice)), ok(cudaMemcpy(b, out.data(), 4 * out.size(), cudaMemcpyHostToDevice));
  partial<<<uint32_t(cases.size() / kRounds), 32>>>(a, b, uint32_t(atoi(argv[2])));
  ok(cudaGetLastError()), ok(cudaMemcpy(out.data(), b, 4 * out.size(), cudaMemcpyDeviceToHost));
  fwrite(out.data(), 4, out.size(), stdout);
}
