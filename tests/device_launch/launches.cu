// SPDX-License-Identifier: Apache-2.0
// Launches from inside a kernel: CUDA source for nvcc -rdc=true -lcudadevrt and for the emulator. launches FILE writes what the kernels left.
#include <stdio.h>
#include <string.h>
#include <vector>
#ifdef CUDA_EMULATOR_NVCC_H
#include "device_launch.h"
#define SHARED(name) int* const name = reinterpret_cast<int*>(emu::B.sm)
#else
#include <cuda_runtime.h>
#define SHARED(name) extern __shared__ int name[]
#endif

constexpr int kLog = 1000;
struct Log { int n, v[kLog]; };
__device__ void put(Log* l, int v) { l->v[atomicAdd(&l->n, 1)] = v; }
#ifdef CUDA_EMULATOR_NVCC_H
#define GO(grid, block, bytes, stream, kernel, args) emu::device_launch(grid, block, bytes, stream, [=] { kernel args; })
#else
#define GO(grid, block, bytes, stream, kernel, args) kernel<<<grid, block, bytes, stream>>>args
#endif

__global__ void say(Log* l, int id) {
  if (threadIdx.x == 0 && blockIdx.x == 0) put(l, id);
}
__global__ void nothing(Log*) {}
__global__ void slow(Log* l, int id, int turns) {
  volatile int x = 0;
  if (threadIdx.x || blockIdx.x) return;
  for (int i = 0; i < turns; i++) x = x + i;
  put(l, id);
}
// A launch is over when those it made are over, and the next one of its stream starts after that.
__global__ void tree(Log* l, int id, int deeper) {
  if (threadIdx.x) return;
  put(l, id);
  if (deeper)
    for (int i = 1; i < 4; i++) GO(1, 1, 0, 0, tree, (l, id * 10 + i, deeper - 1));
}
__global__ void deep(Log* l, int d) {
  if (threadIdx.x) return;
  put(l, d);
  if (d < 40) GO(1, 1, 0, 0, deep, (l, d + 1));
}
// Later launches of a stream are shorter, so the order is not that of the time they take.
__global__ void in_order(Log* l) {
  if (threadIdx.x) return;
  for (int i = 0; i < 12; i++) GO(1, 1, 0, 0, slow, (l, i, (12 - i) * 20000));
}
// Memory of the runtime in the same stream.
__global__ void look(Log* l, const unsigned char* bytes) { put(l, bytes[threadIdx.x] * 1000 + bytes[threadIdx.x + 64]); }
__global__ void between(Log* l, unsigned char* bytes) {
  if (threadIdx.x) return;
  int said[6];
  GO(1, 1, 0, 0, look, (l, bytes));
  said[0] = cudaMemcpyAsync(bytes, bytes + 128, 32, cudaMemcpyDeviceToDevice, 0);
  GO(1, 1, 0, 0, look, (l, bytes));
  said[1] = cudaMemcpyAsync(bytes + 64, bytes, 32, cudaMemcpyDefault, 0);
  GO(1, 1, 0, 0, look, (l, bytes));
  said[2] = cudaMemsetAsync(bytes, 0, 1, 0);
  GO(1, 1, 0, 0, look, (l, bytes));
  said[3] = cudaMemcpyAsync(bytes, bytes + 192, 32, cudaMemcpyHostToDevice, 0), said[4] = cudaMemcpyAsync(bytes, bytes + 192, 0, cudaMemcpyDeviceToDevice, 0);
  said[5] = cudaMemsetAsync(bytes, 0, 0, 0);
  for (int i = 0; i < 6; i++) l->v[500 + i] = said[i] + 100;
}
// A launch in cudaStreamTailLaunch starts when all else of its grid is over.
__global__ void tails(Log* l, int id, int deeper) {
  if (threadIdx.x) return;
  put(l, id);
  if (!deeper) return;
  GO(1, 1, 0, cudaStreamTailLaunch, tails, (l, id * 10 + 7, deeper - 1));
  GO(1, 1, 0, 0, tails, (l, id * 10 + 1, deeper - 1));
  GO(1, 1, 0, 0, tails, (l, id * 10 + 2, 0));
  GO(1, 1, 0, cudaStreamTailLaunch, tails, (l, id * 10 + 8, 0));
}
// Which sizes a launch takes. 9 is cudaErrorInvalidConfiguration.
#ifdef CUDA_EMULATOR_NVCC_H
#define SAYS(grid, block, bytes) put(l, GO(grid, block, bytes, 0, nothing, (l)))
#else
#define SAYS(grid, block, bytes) nothing<<<grid, block, bytes>>>(l), put(l, cudaGetLastError())
#endif
__global__ void sizes(Log* l) {
  if (threadIdx.x) return;
  SAYS(0, 1, 0), SAYS(dim3(1, 0), 1, 0), SAYS(dim3(1, 1, 0), 1, 0), SAYS(1, 0, 0), SAYS(1, dim3(1, 0), 0), SAYS(1, dim3(1, 1, 0), 0);
  SAYS(1, 1025, 0), SAYS(1, dim3(1, 1025), 0), SAYS(1, dim3(1, 1, 65), 0), SAYS(1, dim3(33, 32), 0), SAYS(1, dim3(32, 32), 0), SAYS(1, 1024, 0), SAYS(1, dim3(1, 1, 64), 0);
  SAYS(dim3(1, 65536), 1, 0), SAYS(dim3(1, 1, 65536), 1, 0), SAYS(dim3(0x80000000u), 1, 0);
  SAYS(1, 1, 49152), SAYS(1, 1, 49153), SAYS(1, 1, 101376), SAYS(1, 1, 200000);
}
// What a launch sees of itself: several blocks, a shape, a barrier and shared memory of its own.
struct Job { int id, factor; };
__global__ void child(int* to, Job job) {
  SHARED(shared);
  const int threads = blockDim.x * blockDim.y, n = threadIdx.x + blockDim.x * threadIdx.y;
  shared[n] = n * job.factor + blockIdx.x;
  __syncthreads();
  to[blockIdx.x * threads + n] = shared[threads - 1 - n] * 1000 + job.id * 100 + gridDim.x * 10 + blockDim.y;
}
__global__ void parent(int* to) {  // every thread launches
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const Job job = {n % 7, n + 1};
  GO(2 + n % 3, dim3(5, 1 + n % 4), 20 * sizeof(int), 0, child, (to + n * 100, job));
  __syncthreads();
}
// Splits a range until it is short, and each of the short ones is one launch.
__global__ void split(const int* from, int* to, int low, int high) {
  if (high - low > 50) {
    if (threadIdx.x || blockIdx.x) return;
    const int middle = low + (high - low) * 2 / 5;
    GO(1, 8, 0, 0, split, (from, to, low, middle));
    GO(1, 8, 0, 0, split, (from, to, middle, high));
  } else
    for (int i = low + threadIdx.x; i < high; i += blockDim.x) to[i] = from[i] * 3 + high - low;
}

static FILE* out;
template <class T> void group(const char* name, const T* data, size_t n) {
  char head[64] = {};
  snprintf(head, sizeof head, "%s %zu", name, n * sizeof(T));
  fwrite(head, 1, 64, out), fwrite(data, sizeof(T), n, out);
}
#ifdef CUDA_EMULATOR_NVCC_H
#define HOST(grid, block, kernel, args) emu::run_grid(grid, block, 0, [&] { kernel args; })
#else
#define HOST(grid, block, kernel, args) kernel<<<grid, block>>>args
#endif
int main(int argc, char** argv) {
  if (argc < 2 || !(out = fopen(argv[1], "wb"))) return 2;
#ifdef CUDA_EMULATOR_NVCC_H
  alignas(128) static thread_local unsigned char region[106496];
  emu::shared_region(region, sizeof region);
  if (argc == 3) emu::blocks_together(4, [] { emu::shared_region(region, sizeof region); });
#endif
  static Log h;
  Log* l;
  unsigned char* bytes;
  int *a, *b;
  cudaMalloc(&l, sizeof *l), cudaMalloc(&bytes, 256), cudaMalloc(&a, 9600 * sizeof *a), cudaMalloc(&b, 9600 * sizeof *b);
#define LOGGED(name, ...)                                                                                     \
  cudaMemset(l, 0, sizeof *l);                                                                                \
  __VA_ARGS__;                                                                                                \
  if (cudaDeviceSynchronize() || cudaMemcpy(&h, l, sizeof h, cudaMemcpyDeviceToHost)) return printf(name "\n"), 1; \
  group(name, &h, 1)
  LOGGED("tree", HOST(1, 1, tree, (l, 1, 4)));
  LOGGED("deep", HOST(1, 1, deep, (l, 0)));
  LOGGED("one stream", HOST(1, 1, in_order, (l)));
  for (int i = 0; i < 4; i++) cudaMemset(bytes + 64 * i, i + 1, 64);
  LOGGED("memory between", HOST(1, 1, between, (l, bytes)));
  LOGGED("tails", HOST(1, 1, tails, (l, 1, 3)));
  LOGGED("sizes", HOST(1, 1, sizes, (l)));
  std::vector<int> v(9600);
  cudaMemset(b, 0, 9600 * sizeof *b);
  HOST(3, 32, parent, (b));
  if (cudaDeviceSynchronize() || cudaMemcpy(v.data(), b, 9600 * sizeof *b, cudaMemcpyDeviceToHost)) return printf("parent\n"), 1;
  group("many", v.data(), v.size());
  for (int i = 0; i < 9600; i++) v[i] = i * 7919 % 10007;
  cudaMemcpy(a, v.data(), 9600 * sizeof *a, cudaMemcpyHostToDevice), cudaMemset(b, 0, 9600 * sizeof *b);
  HOST(1, 8, split, (a, b, 0, 9600));
  if (cudaDeviceSynchronize() || cudaMemcpy(v.data(), b, 9600 * sizeof *b, cudaMemcpyDeviceToHost)) return printf("split\n"), 1;
  group("split", v.data(), v.size());
  return fclose(out) ? 3 : 0;
}
