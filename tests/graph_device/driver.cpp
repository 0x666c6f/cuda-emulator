// SPDX-License-Identifier: Apache-2.0
// Kernels of a module that launch graphs and change nodes, in graphs of the driver: driver FILE, where FILE is module.ptx, or what ptxas made of it
#include <cuda.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

#define DO(x) do { if (const int e = (x)) { printf("%s: %d\n", #x, e); exit(1); } } while (0)

static CUdeviceptr list, answers, left;
static CUstream stream;
static CUmodule module;

struct Graph {
  CUgraph g;
  CUgraphNode last;
  int nodes = 0;
  Graph() { DO(cuGraphCreate(&g, 0)); }
  template <class... A>
  Graph& then(const char* name, A... a) {
    void* at[] = {&a...};
    CUDA_KERNEL_NODE_PARAMS p = {};
    DO(cuModuleGetFunction(&p.func, module, name));
    p.gridDimX = p.gridDimY = p.gridDimZ = p.blockDimX = p.blockDimY = p.blockDimZ = 1, p.kernelParams = at;
    const CUgraphNode before = last;
    DO(cuGraphAddKernelNode(&last, g, nodes ? &before : nullptr, nodes != 0, &p));
    nodes++;
    return *this;
  }
  CUgraphExec ready(unsigned flags = CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH | CUDA_GRAPH_INSTANTIATE_FLAG_UPLOAD) {
    CUDA_GRAPH_INSTANTIATE_PARAMS p = {};
    p.flags = flags, p.hUploadStream = stream;
    CUgraphExec x = nullptr;
    const int e = cuGraphInstantiateWithParams(&x, g, &p);
    if (e) printf("  not made: %d, result %d\n", e, int(p.result_out));
    DO(cuStreamSynchronize(stream));
    return x;
  }
};

static void run(const char* what, CUgraphExec x) {
  int h[64], a[3];
  DO(cuMemsetD8(list, 0, sizeof h));
  DO(cuMemsetD8(answers, 255, sizeof a));
  const int e = cuGraphLaunch(x, stream), f = cuStreamSynchronize(stream);
  DO(cuMemcpyDtoH(h, list, sizeof h));
  DO(cuMemcpyDtoH(a, answers, sizeof a));
  printf("%s: %d %d, answers %d %d %d, ran", what, e, f, a[0], a[1], a[2]);
  for (int i = 1; i <= h[0] && i < 64; i++) printf(" %d", h[i]);
  printf("\n");
}

struct Pair {
  char c;
  double d;
};

int main(int, char** words) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  CUdevice device;
  CUcontext context;
  DO(cuInit(0));
  DO(cuDeviceGet(&device, 0));
  DO(cuDevicePrimaryCtxRetain(&context, device));
  DO(cuCtxSetCurrent(context));
  std::ifstream file(words[1], std::ios::binary);
  std::vector<char> image{std::istreambuf_iterator<char>(file), {}};
  image.push_back(0);
  DO(cuModuleLoadData(&module, image.data()));
  DO(cuMemAlloc(&list, 256));
  DO(cuMemAlloc(&answers, 16));
  DO(cuMemAlloc(&left, 4));
  DO(cuStreamCreate(&stream, 0));

  const unsigned long long tail = 0x0100000000000000;
  const CUgraphExec child = Graph().then("note", list, 50).then("note", list, 51).ready();
  const CUgraphExec for_host = Graph().then("note", list, 60).ready(0);
  const CUgraphExec late = Graph().then("note", list, 70).ready(CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH);
  const auto parent = [&](CUgraphExec x, unsigned long long how, unsigned flags = 6) { return Graph().then("start", list, x, how, answers).then("note", list, 2).ready(flags); };
  run("a tail", parent(child, tail));
  run("a tail of a graph for the host", parent(child, tail, 0));
  run("a tail of a tail", parent(parent(child, tail), tail));
  run("no stream", parent(child, 0));
  run("no graph", parent(nullptr, tail));
  run("a graph for the host", parent(for_host, tail));
  run("not uploaded", parent(late, tail));
  DO(cuGraphUpload(late, stream));
  DO(cuStreamSynchronize(stream));
  run("uploaded", parent(late, tail));
  DO(cuMemsetD32(left, 4, 1));
  run("itself", Graph().then("again", list, left, answers).then("note", list, 8).ready());
  Graph().ready();
  Graph with_empty;
  DO(cuGraphAddEmptyNode(&with_empty.last, with_empty.g, nullptr, 0));
  with_empty.ready();

  for (int what = 0; what < 7; what++) {
    Graph g;
    g.then("show", list, char(1), Pair{1, 2}, short(7));
    const CUgraphNode shown = g.last;
    CUkernelNodeAttrValue v;
    memset(&v, 0, sizeof v);
    v.deviceUpdatableKernelNode.deviceUpdatable = 1;
    DO(cuGraphKernelNodeSetAttribute(shown, CU_KERNEL_NODE_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE, &v));
    g.then("change", v.deviceUpdatableKernelNode.devNode, what, answers);
    const CUgraphExec x = g.ready(CUDA_GRAPH_INSTANTIATE_FLAG_UPLOAD);
    printf("%d ", what);
    run("before a change", x);
    run("  after it", x);
    if (!what) {
      CUgraphExec y;
      printf("  a second executable graph %d", int(cuGraphInstantiate(&y, g.g, 0)));
      CUgraph copy;
      printf(", a copy %d", int(cuGraphClone(&copy, g.g)));
      printf(", destroy %d\n", int(cuGraphDestroyNode(shown)));
    }
  }
}
