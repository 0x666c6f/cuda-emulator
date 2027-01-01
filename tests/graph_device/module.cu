// SPDX-License-Identifier: Apache-2.0
// The kernels of driver.cpp. nvcc 13.5 made module.ptx of them: README.md has the command
#include <cuda_runtime.h>
struct Pair {
  char c;
  double d;
};
extern "C" {
__global__ void note(int* list, int id) { list[++list[0]] = id; }
__global__ void show(int* list, char id, Pair p, short last) { list[atomicAdd(list, 1) + 1] = gridDim.x * 1000000 + id * 1000 + p.c * 100 + int(p.d) * 10 + last; }
__global__ void start(int* list, cudaGraphExec_t graph, unsigned long long how, int* answers) {
  list[++list[0]] = 1;
  answers[0] = cudaGraphLaunch(graph, reinterpret_cast<cudaStream_t>(how));
  answers[1] = cudaGetCurrentGraphExec() != nullptr;
  answers[2] = cudaGetCurrentGraphExec() == graph;
}
__global__ void again(int* list, int* left, int* answers) {
  list[++list[0]] = 7;
  if (--*left > 0) answers[0] = cudaGraphLaunch(cudaGetCurrentGraphExec(), cudaStreamGraphTailLaunch);
}
__global__ void change(cudaGraphDeviceNode_t n, int what, int* answers) {
  const Pair p{3, 4};
  const short last = 9;
  alignas(8) char room[2 * sizeof(cudaGraphKernelNodeUpdate)] = {};
  cudaGraphKernelNodeUpdate* const u = reinterpret_cast<cudaGraphKernelNodeUpdate*>(room);
  u[0].node = u[1].node = n;
  u[0].field = cudaGraphKernelNodeFieldParam, u[0].updateData.param.pValue = &last, u[0].updateData.param.offset = 32, u[0].updateData.param.size = 2;
  u[1].field = cudaGraphKernelNodeFieldGridDim, u[1].updateData.gridDim = dim3(what == 5 ? 0 : 2, 1, 1);
  if (what == 0) answers[0] = cudaGraphKernelNodeSetParam(n, 16, &p, sizeof p);
  if (what == 1) answers[0] = cudaGraphKernelNodeSetGridDim(n, dim3(3, 1, 1));
  if (what == 2) answers[0] = cudaGraphKernelNodeSetEnabled(n, false);
  if (what == 3) answers[0] = cudaGraphKernelNodeSetEnabled(n, true);
  if (what == 4 || what == 5) answers[0] = cudaGraphKernelNodeUpdatesApply(u, 2);
  if (what == 6) answers[0] = cudaGraphKernelNodeSetParam(n, 34, &last, 2);
}
}
