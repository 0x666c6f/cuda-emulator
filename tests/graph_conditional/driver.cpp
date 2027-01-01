// SPDX-License-Identifier: Apache-2.0
// Conditional nodes and kernel nodes of the driver, with kernels of a module: driver FILE, where FILE is module.ptx, or what ptxas made of it
#include <cuda.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#define DO(x) do { if (const int e = (x)) { printf("%s: %d\n", #x, e); exit(1); } } while (0)

static CUdeviceptr trail, value;
static CUstream stream;
static CUcontext context;

static std::string ran() {
  int h[64];
  DO(cuMemcpyDtoH(h, trail, sizeof h));
  DO(cuMemsetD8(trail, 0, sizeof h));
  std::string s = "ran";
  for (int i = 1; i <= h[0] && i < 64; i++) s += " " + std::to_string(h[i]);
  return h[0] ? s : "ran nothing";
}
static int launch(CUgraphExec x) {
  const int e = cuGraphLaunch(x, stream), f = cuStreamSynchronize(stream);
  return e ? e : f;
}
template <class... A>
static CUgraphNodeParams kernel(CUfunction f, void** at, A&... a) {
  size_t i = 0;
  ((at[i++] = &a), ...);
  CUgraphNodeParams p = {CU_GRAPH_NODE_TYPE_KERNEL};
  p.kernel.func = f, p.kernel.kernelParams = at;
  p.kernel.gridDimX = p.kernel.gridDimY = p.kernel.gridDimZ = p.kernel.blockDimX = p.kernel.blockDimY = p.kernel.blockDimZ = 1;
  return p;
}

int main(int, char** words) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  CUdevice device;
  DO(cuInit(0));
  DO(cuDeviceGet(&device, 0));
  DO(cuDevicePrimaryCtxRetain(&context, device));
  DO(cuCtxSetCurrent(context));
  std::ifstream file(words[1], std::ios::binary);
  std::vector<char> image{std::istreambuf_iterator<char>(file), {}};
  image.push_back(0);
  CUmodule module;
  DO(cuModuleLoadData(&module, image.data()));
  CUfunction note, give, down;
  DO(cuModuleGetFunction(&note, module, "note"));
  DO(cuModuleGetFunction(&give, module, "give"));
  DO(cuModuleGetFunction(&down, module, "down"));
  DO(cuMemAlloc(&trail, 256));
  DO(cuMemAlloc(&value, 4));
  DO(cuMemsetD8(trail, 0, 256));
  DO(cuStreamCreate(&stream, 0));

  void* at[4];
  char id;
  int six = 6;
  for (const CUgraphConditionalNodeType type : {CU_GRAPH_COND_TYPE_IF, CU_GRAPH_COND_TYPE_WHILE, CU_GRAPH_COND_TYPE_SWITCH}) {
    CUgraph g;
    DO(cuGraphCreate(&g, 0));
    CUgraphConditionalHandle h;
    DO(cuGraphConditionalHandleCreate(&h, g, context, 0, 0));
    CUgraphNode first, node, last, inner[3];
    CUgraphNodeParams p = kernel(give, at, h, value);
    DO(cuGraphAddNode(&first, g, nullptr, nullptr, 0, &p));
    const unsigned size = type == CU_GRAPH_COND_TYPE_IF ? 2 : type == CU_GRAPH_COND_TYPE_WHILE ? 1 : 3;
    CUgraphNodeParams c = {CU_GRAPH_NODE_TYPE_CONDITIONAL};
    c.conditional.handle = h, c.conditional.type = type, c.conditional.size = size, c.conditional.ctx = context;
    DO(cuGraphAddNode(&node, g, &first, nullptr, 1, &c));
    for (unsigned i = 0; i < size; i++) {
      id = char(10 + i);
      p = kernel(note, at, trail, id);
      DO(cuGraphAddNode(&inner[i], c.conditional.phGraph_out[i], nullptr, nullptr, 0, &p));
    }
    if (type == CU_GRAPH_COND_TYPE_WHILE) {
      p = kernel(down, at, h, value, trail, six);
      CUgraphNode more;
      DO(cuGraphAddNode(&more, c.conditional.phGraph_out[0], inner, nullptr, 1, &p));
    }
    // The arguments in one block of memory
    struct { CUdeviceptr trail; char id; } block{trail, 99};
    size_t bytes = 9;
    void* extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, &block, CU_LAUNCH_PARAM_BUFFER_SIZE, &bytes, CU_LAUNCH_PARAM_END};
    p = kernel(note, at), p.kernel.kernelParams = nullptr, p.kernel.extra = extra;
    DO(cuGraphAddNode(&last, g, &node, nullptr, 1, &p));
    block.id = 98, id = 97;  // the node has its own
    CUgraphExec x;
    DO(cuGraphInstantiate(&x, g, 0));
    for (unsigned v : {0u, 1u, 2u, 3u}) {
      DO(cuMemsetD32(value, v, 1));
      const int l = launch(x);
      printf("type %d, value %u: %d, %s\n", int(type), v, l, ran().c_str());
    }
    id = 77;
    p = kernel(note, at, trail, id);
    const int e = cuGraphExecNodeSetParams(x, inner[size - 1], &p), k = cuGraphNodeSetParams(inner[size - 1], &c);
    DO(cuMemsetD32(value, size - 1, 1));
    const int l = launch(x);
    printf("  a kernel in the last body: %d %d, %s; the node itself %d\n", e, l, ran().c_str(), k);
    CUgraphNodeType kind;
    DO(cuGraphNodeGetType(node, &kind));
    CUgraph copy;
    CUgraphExec second;
    const int once_more = cuGraphInstantiate(&second, g, 0), copied = cuGraphClone(&copy, g);
    printf("  type %d, once more %d, a copy %d\n", int(kind), once_more, copied);
    DO(cuGraphExecDestroy(x));
    DO(cuGraphDestroy(g));
  }

  // Launches into a stream that records
  CUgraph g;
  DO(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
  for (id = 1; id < 4; id++) {
    const CUgraphNodeParams p = kernel(note, at, trail, id);
    DO(cuLaunchKernel(note, 1, 1, 1, 1, 1, 1, 0, stream, p.kernel.kernelParams, nullptr));
  }
  DO(cuStreamEndCapture(stream, &g));
  size_t nodes = 0;
  DO(cuGraphGetNodes(g, nullptr, &nodes));
  CUgraphExec x;
  DO(cuGraphInstantiate(&x, g, 0));
  const std::string before = ran();
  const int l = launch(x) + launch(x);
  printf("recorded: %zu nodes, %s, then %d %s\n", nodes, before.c_str(), l, ran().c_str());
}
