// SPDX-License-Identifier: Apache-2.0
// Ends with 0 if all is as on a GB10 of 29 December 2026: the same answers in both memories, but for the pairs of 16-bit numbers, whose words the other block's memory adds as integers.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "cluster.h"

static void ok(cudaError_t e) {
  if (e != cudaSuccess) fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), exit(3);
}
int main() {
  std::vector<Input> in(kInputs);
  for (uint32_t i = 0; i < kInputs; ++i) in[i] = input(i);
  std::vector<Answer> a(kInputs), b(kInputs);
  Input* din;
  Answer *own, *other;
  ok(cudaMalloc(&din, kInputs * sizeof(Input))), ok(cudaMalloc(&own, kInputs * sizeof(Answer))), ok(cudaMalloc(&other, kInputs * sizeof(Answer)));
  ok(cudaMemcpy(din, in.data(), kInputs * sizeof(Input), cudaMemcpyHostToDevice));
  cudaLaunchAttribute cluster = {};
  cluster.id = cudaLaunchAttributeClusterDimension;
  cluster.val.clusterDim.x = 2, cluster.val.clusterDim.y = cluster.val.clusterDim.z = 1;
  cudaLaunchConfig_t c = {};
  c.gridDim = 2 * kClusters, c.blockDim = kLanes, c.dynamicSmemBytes = 2 * kLanes * sizeof(Word), c.attrs = &cluster, c.numAttrs = 1;
  int functions = 0;
  const int unlike = each<0>([&](auto kernel, const char* name) {
    ok(cudaLaunchKernelEx(&c, kernel, (const Input*)din, own, other));
    ok(cudaMemcpy(a.data(), own, kInputs * sizeof(Answer), cudaMemcpyDeviceToHost)), ok(cudaMemcpy(b.data(), other, kInputs * sizeof(Answer), cudaMemcpyDeviceToHost));
    int n = 0;
    for (uint32_t i = 0; i < kInputs; ++i) n += memcmp(&a[i], &b[i], sizeof(Answer)) != 0;
    int integers = 0;  // of the unlike ones, how many are the sum of the two words as integers
    for (uint32_t i = 0; i < kInputs; ++i) {
      uint32_t w, v, r;
      memcpy(&w, &in[i].word, 4), memcpy(&v, &in[i].value, 4), memcpy(&r, &b[i].behind, 4);
      integers += memcmp(&a[i], &b[i], sizeof(Answer)) && r == w + v;
    }
    if (n) printf("%s: %d unlike, %d of them the sum of two integers\n", name, n, integers);
    if (!strcmp(name, "atomicAdd __half2") || !strcmp(name, "atomicAdd __nv_bfloat162")) n = n != integers || !n;
    ++functions;
    return n;
  });
  printf("%d functions, %u inputs each: %d not as expected\n", functions, kInputs, unlike);
  return unlike != 0;
}
