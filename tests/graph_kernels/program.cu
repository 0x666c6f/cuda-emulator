// SPDX-License-Identifier: Apache-2.0
// Kernels in CUDA graphs: added as nodes, recorded from a stream, changed and run. README.md has the commands
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

constexpr int N = 1000;
struct Pack { int add; float scale; short last; };

template <class T, int K>
__global__ void times(T* v, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) v[i] = v[i] * K + T(i % 7);
}
__global__ void packed(int* v, const Pack p, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) v[i] = int(v[i] * p.scale) + p.add - p.last;
}
extern __shared__ int room[];
static __global__ void turned(int* v, int words) {
  if (int(threadIdx.x) < words) room[threadIdx.x] = v[blockIdx.x * blockDim.x + threadIdx.x];
  __syncthreads();
  v[blockIdx.x * blockDim.x + threadIdx.x] = room[(threadIdx.x + 1) % words];
}
template <class... T>
__global__ void sum(int* out, T... v) { out[blockIdx.x] = int((v + ... + 0)); }

static int no_kernel(int x) { return x; }
static int *device, *other;
static cudaStream_t stream, second;

static uint64_t digest(const int* p) {
  std::vector<int> h(N);
  cudaMemcpy(h.data(), p, N * 4, cudaMemcpyDeviceToHost);
  uint64_t d = 1469598103934665603ull;
  for (int x : h) d = (d ^ uint32_t(x)) * 1099511628211ull;
  return d;
}
static void fresh() {
  std::vector<int> h(N);
  for (int i = 0; i < N; i++) h[i] = i * i % 1009;
  cudaMemcpy(device, h.data(), N * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(other, h.data(), N * 4, cudaMemcpyHostToDevice);
}
static void say(const char* what, int e = 0) { printf("%s: %d, last %d, %016llx %016llx\n", what, e, int(cudaGetLastError()), (unsigned long long)digest(device), (unsigned long long)digest(other)); }
template <class F>
static cudaKernelNodeParams kernel(F* f, dim3 grid, dim3 block, void** args, unsigned bytes = 0) {
  cudaKernelNodeParams p{};
  p.func = (void*)f, p.gridDim = grid, p.blockDim = block, p.kernelParams = args, p.sharedMemBytes = bytes;
  return p;
}
static void shape(cudaGraph_t g) {
  size_t nodes = 0, edges = 0;
  cudaGraphGetNodes(g, nullptr, &nodes);
  cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &edges);
  std::vector<cudaGraphNode_t> all(nodes);
  cudaGraphGetNodes(g, all.data(), &nodes);
  int kinds[16] = {};
  for (auto n : all) { cudaGraphNodeType t; cudaGraphNodeGetType(n, &t); kinds[int(t) & 15]++; }
  printf("  %zu nodes, %zu edges, kinds", nodes, edges);
  for (int k = 0; k < 16; k++) if (kinds[k]) printf(" %d: %d", k, kinds[k]);
  printf("\n");
}
static int start(cudaGraphExec_t x, int times = 1) {
  int e = 0;
  for (int i = 0; i < times; i++) e = e ? e : int(cudaGraphLaunch(x, stream));
  cudaStreamSynchronize(stream);
  return e;
}

static void added() {
  fresh();
  cudaGraph_t g;
  cudaGraphExec_t x;
  cudaGraphNode_t a, b, c;
  cudaGraphCreate(&g, 0);
  int n = N, words = 100;
  int* at = device;
  Pack p{5, 1.5f, -3};
  void *first[] = {&at, &n}, *next[] = {&at, &p, &n}, *last[] = {&at, &words};
  auto one = kernel(times<int, 3>, 4, 64, first), two = kernel(packed, 8, 128, next), three = kernel(turned, 10, 100, last, 400);
  int e = cudaGraphAddKernelNode(&a, g, nullptr, 0, &one);
  e += cudaGraphAddKernelNode(&b, g, &a, 1, &two);
  e += cudaGraphAddKernelNode(&c, g, &b, 1, &three);
  n = 1, words = 1, at = nullptr, p = Pack{};  // the nodes have the values from before
  say("added", e);
  shape(g);
  say("made", cudaGraphInstantiate(&x, g, 0));
  say("once", start(x));
  say("twice more", start(x, 2));

  cudaKernelNodeParams got{};
  e = cudaGraphKernelNodeGetParams(b, &got);
  printf("asked: %d, its function %d, grid %u, block %u, bytes %u, own arguments %d, scale %g, n %d\n", e, got.func == (void*)packed, got.gridDim.x, got.blockDim.x, got.sharedMemBytes, got.kernelParams != next,
         got.kernelParams ? static_cast<Pack*>(got.kernelParams[1])->scale : 0, got.kernelParams ? *static_cast<int*>(got.kernelParams[2]) : 0);

  n = 500, at = other, p = {1, 2, 3};
  auto changed = kernel(packed, 8, 128, next);
  say("the graph changed", cudaGraphKernelNodeSetParams(b, &changed));
  say("the old one runs as before", start(x));
  say("the old one changed", cudaGraphExecKernelNodeSetParams(x, b, &changed));
  p.add = 1000;
  say("and runs", start(x));
  cudaGraphNodeSetEnabled(x, a, 0);
  say("without the first", start(x));
  unsigned on = 7;
  cudaGraphNodeGetEnabled(x, a, &on);
  cudaGraphNodeSetEnabled(x, a, 1);
  say("with it", start(x) + int(on));
  auto longer = kernel(turned, 5, 200, last, 800);
  words = 200, at = device;
  say("another shape", cudaGraphExecKernelNodeSetParams(x, c, &longer));
  say("and runs", start(x));
  auto wrong = kernel(times<float, 3>, 5, 200, first);
  n = N;
  say("another function", cudaGraphExecKernelNodeSetParams(x, a, &wrong));
  say("and runs", start(x));

  cudaGraph_t copy, parent;
  cudaGraphNode_t child, inner;
  say("a copy", cudaGraphClone(&copy, g));
  cudaGraphNodeFindInClone(&inner, a, copy);
  auto again = kernel(times<int, 3>, 1, 32, first);
  n = 100, at = other;
  e = cudaGraphKernelNodeSetParams(inner, &again);
  cudaGraphCreate(&parent, 0);
  e += cudaGraphAddChildGraphNode(&child, parent, nullptr, 0, copy);
  cudaGraphExec_t y;
  e += cudaGraphInstantiate(&y, parent, 0);
  say("as a child", e + start(y, 2));
  cudaGraphExecDestroy(y), cudaGraphDestroy(parent), cudaGraphDestroy(copy);

  cudaGraphExecUpdateResultInfo info{};
  const int updated = cudaGraphExecUpdate(x, g, &info);
  say("brought to the graph", updated);
  say("and runs", start(x));
  cudaGraphExecDestroy(x), cudaGraphDestroy(g);
}

static void recorded() {
  fresh();
  cudaGraph_t g;
  cudaGraphExec_t x;
  int e = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
  int n = N;
  times<int, 5><<<4, 64, 0, stream>>>(device, n);
  n = 3;
  packed<<<8, 128, 0, stream>>>(device, Pack{9, 0.5f, 2}, N);
  turned<<<4, 250, 1000, stream>>>(device, 250);
  sum<<<3, 32, 0, stream>>>(other, 1, 2.5f, 'a');
  void* args[] = {&other, &n};
  e += cudaLaunchKernel((void*)times<int, 3>, dim3(2), dim3(32), args, 0, stream);
  cudaStreamCaptureStatus status;
  cudaStreamIsCapturing(stream, &status);
  e += cudaStreamEndCapture(stream, &g);
  cudaStreamSynchronize(stream);
  say("recorded, and nothing ran", e * 10 + int(status));
  shape(g);
  say("made", cudaGraphInstantiate(&x, g, 0));
  say("runs", start(x));
  fresh();
  say("and again", start(x, 3));
  cudaGraphExecDestroy(x), cudaGraphDestroy(g);

  fresh();  // a launch that is wrong spoils the recording
  cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
  times<int, 5><<<4, 64, 0, stream>>>(device, N);
  times<int, 5><<<0, 64, 0, stream>>>(device, N);
  e = cudaGetLastError();
  times<int, 5><<<4, 64, 0, stream>>>(device, N);
  printf("wrong while recording: %d, then %d", e, int(cudaGetLastError()));
  cudaStreamIsCapturing(stream, &status);
  g = nullptr;
  e = cudaStreamEndCapture(stream, &g);
  printf(", status %d, end %d, graph %d\n", int(status), e, g != nullptr);
  cudaStreamSynchronize(stream);
  say("a spoilt recording");
  times<int, 5><<<4, 64, 0, stream>>>(device, N);
  cudaStreamSynchronize(stream);
  say("the stream after it");
  for (int plain = 0; plain < 2; plain++)  // launches beside a stream that records
    for (auto mode : {cudaStreamCaptureModeGlobal, cudaStreamCaptureModeThreadLocal, cudaStreamCaptureModeRelaxed})
      for (int which = 0; which < 4; which++) {
        cudaStream_t records;
        cudaStreamCreateWithFlags(&records, plain ? cudaStreamNonBlocking : cudaStreamDefault);
        cudaStreamBeginCapture(records, mode);
        const cudaStream_t beside[] = {nullptr, cudaStreamLegacy, cudaStreamPerThread, stream};
        times<int, 5><<<4, 64, 0, beside[which]>>>(other, N);
        const int launched = cudaGetLastError();
        g = nullptr;
        const int ended = cudaStreamEndCapture(records, &g), last = cudaGetLastError();
        cudaDeviceSynchronize();
        printf("beside %d, mode %d, stream %d: %d, end %d, last %d, %016llx\n", plain, int(mode), which, launched, ended, last, (unsigned long long)digest(other));
        if (g) cudaGraphDestroy(g);
        cudaStreamDestroy(records);
      }

  fresh();  // two streams that part and meet
  cudaEvent_t begin, end;
  cudaEventCreate(&begin), cudaEventCreate(&end);
  cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
  times<int, 7><<<4, 64, 0, stream>>>(device, N);
  cudaEventRecord(begin, stream);
  cudaStreamWaitEvent(second, begin, 0);
  times<int, 3><<<4, 64, 0, second>>>(other, N);
  packed<<<8, 128, 0, stream>>>(device, Pack{1, 2, 3}, N);
  cudaEventRecord(end, second);
  cudaStreamWaitEvent(stream, end, 0);
  cudaMemcpyAsync(device, other, 400, cudaMemcpyDeviceToDevice, stream);
  times<int, 3><<<4, 64, 0, stream>>>(device, N);
  e = cudaStreamEndCapture(stream, &g);
  shape(g);
  e += cudaGraphInstantiate(&x, g, 0);
  say("two streams", e + start(x));
  times<int, 3><<<4, 64, 0, stream>>>(device, N);  // the stream runs its kernels again
  cudaStreamSynchronize(stream);
  say("after the recording");
  cudaGraphExecDestroy(x), cudaGraphDestroy(g);
  cudaEventDestroy(begin), cudaEventDestroy(end);
}

static void wrong() {
  fresh();
  cudaGraph_t g;
  cudaGraphNode_t a;
  int n = N;
  void* args[] = {&device, &n};
  const auto one = [&](const char* what, cudaKernelNodeParams p) {
    cudaGraphCreate(&g, 0);
    const int e = cudaGraphAddKernelNode(&a, g, nullptr, 0, &p);
    printf("%s: added %d, last %d", what, e, int(cudaGetLastError()));
    if (!e) {
      cudaGraphExec_t x;
      const int m = cudaGraphInstantiate(&x, g, 0);
      printf(", made %d", m);
      if (!m) printf(", runs %d", start(x)), cudaGraphExecDestroy(x);
    }
    printf(", last %d\n", int(cudaGetLastError()));
    cudaGraphDestroy(g);
  };
  auto good = kernel(times<int, 3>, 1, 32, args);
  one("right", good);
  auto p = good;
  p.func = nullptr, one("no function", p);
  p = good, p.func = (void*)no_kernel, one("a function of the host", p);
  p = good, p.gridDim = dim3(0), one("no blocks", p);
  p = good, p.gridDim = dim3(1, 65536), one("too many blocks", p);
  p = good, p.blockDim = dim3(1025), one("a block too wide", p);
  p = good, p.blockDim = dim3(64, 64), one("a block too large", p);
  p = good, p.blockDim = dim3(0), one("no threads", p);
  p = good, p.sharedMemBytes = 49153, one("too much shared memory", p);
  say("no parameters", cudaGraphAddKernelNode(&a, g, nullptr, 0, nullptr));
  const auto two = [&](const char* what, int e) { cudaStreamSynchronize(stream); say(what, e); };
  two("by its address", cudaLaunchKernel((void*)times<int, 3>, dim3(4), dim3(64), args, 0, stream));
  two("a function of the host", cudaLaunchKernel((void*)no_kernel, dim3(4), dim3(64), args, 0, stream));
  two("no blocks", cudaLaunchKernel((void*)times<int, 3>, dim3(0), dim3(64), args, 0, stream));
}

int main() {
  cudaMalloc(&device, N * 4), cudaMalloc(&other, N * 4);
  cudaStreamCreate(&stream), cudaStreamCreate(&second);
  added();
  recorded();
  wrong();
}
