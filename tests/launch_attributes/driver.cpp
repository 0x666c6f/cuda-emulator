// SPDX-License-Identifier: Apache-2.0
// Launches with attributes through the driver, and nodes of its graphs
#include <cuda.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

static CUdeviceptr o;
static CUstream s;
static CUmodule module;
static CUfunction f(const char* name) {
  CUfunction k = nullptr;
  if (const int r = cuModuleGetFunction(&k, module, name)) printf("%s: %d\n", name, r);
  return k;
}
static void show(int blocks) {
  int h[200];
  cuMemcpyDtoH(h, o, sizeof h);
  for (int i = 0; i < blocks; i++) printf(" %d", h[i]);
  if (h[199]) printf(" ran");
  std::sort(h + 180, h + 180 + h[199]);
  for (int i = 0; i < h[199]; i++) printf(" %d", h[180 + i]);
  printf("\n");
  cuMemsetD32(o, 0, 200);
}
static CUlaunchAttribute with(int id, int a = 0, int b = 0, int c = 0) {
  CUlaunchAttribute at;
  memset(&at, 0, sizeof at);
  at.id = CUlaunchAttributeID(id);
  const int w[] = {a, b, c};
  memcpy(&at.value, w, sizeof w);
  return at;
}
static CUlaunchAttribute event(int id, CUevent e) {
  CUlaunchAttribute at = with(id);
  if (id == CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_EVENT) at.value.programmaticEvent.event = e;
  else at.value.launchCompletionEvent.event = e;
  return at;
}
static int ex(CUlaunchAttribute at, CUfunction k, int blocks, int threads, int id = 0, unsigned shared = 0) {
  CUlaunchConfig c;
  memset(&c, 0, sizeof c);
  c.gridDimX = blocks, c.gridDimY = c.gridDimZ = 1, c.blockDimX = threads, c.blockDimY = c.blockDimZ = 1, c.sharedMemBytes = shared, c.hStream = s, c.attrs = &at, c.numAttrs = 1;
  void* args[] = {&o, &id};
  const int r = cuLaunchKernelEx(&c, k, args, nullptr);
  if (at.id == CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE) printf("[handle %d] ", at.value.deviceUpdatableKernelNode.devNode != nullptr);
  return r;
}
static void said(const char* what, int r, int blocks) {
  printf("%s: %d %d", what, r, int(cuStreamSynchronize(s)));
  show(blocks);
}
static void get(CUgraphNode n, int id) {
  int w[16] = {};
  printf(" %d=%d", id, int(cuGraphKernelNodeGetAttribute(n, CUkernelNodeAttrID(id), reinterpret_cast<CUkernelNodeAttrValue*>(w))));
  printf("(%x,%x,%x)", w[0], w[1], w[2]);
}
static int set(CUgraphNode n, int id, int a, int b = 0, int c = 0) {
  int w[16] = {a, b, c};
  return cuGraphKernelNodeSetAttribute(n, CUkernelNodeAttrID(id), reinterpret_cast<CUkernelNodeAttrValue*>(w));
}
static void run(const char* what, CUgraph g, int blocks) {
  CUgraphExec x;
  CUDA_GRAPH_INSTANTIATE_PARAMS p;
  memset(&p, 0, sizeof p);
  const int r = cuGraphInstantiateWithParams(&x, g, &p);
  printf("%s: %d", what, r);
  if (!r) printf(" %d %d", int(cuGraphLaunch(x, s)), int(cuStreamSynchronize(s)));
  show(blocks);
}

int main(int, char** argv) {
  CUdevice d;
  CUcontext c;
  cuInit(0), cuDeviceGet(&d, 0), cuDevicePrimaryCtxRetain(&c, d), cuCtxSetCurrent(c);
  if (const int r = cuModuleLoad(&module, argv[1])) return printf("no module: %d\n", r), 1;
  cuMemAlloc(&o, 800), cuMemsetD32(o, 0, 200), cuStreamCreate(&s, 0);
  const CUfunction see = f("_Z3seePi"), meet = f("_Z4meetPi"), fixed = f("_Z5fixedPi"), note = f("_Z4notePii"), early = f("_Z5earlyPii"), late = f("_Z4latePii");
  char what[64];
  for (CUfunction k : {see, fixed}) {
    printf("function:");
    for (int id = CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET; id <= CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED; id++) {
      int v = -7;
      const int r = cuFuncGetAttribute(&v, CUfunction_attribute(id), k);
      printf(" %d %d", r, v);
    }
    printf("\n");
  }
  for (int id = 0; id <= 19; id++)
    for (int v : {0, 1, 101}) {
      if (id == 1 || id == 4 || id == 7 || id == 11 || id == 12 || id == 13) continue;
      sprintf(what, "%d with %d", id, v);
      said(what, ex(with(id, v), note, 1, 1, 5), 0);
    }
  for (int v : {0, 1, 2, 3, 8, 12}) sprintf(what, "clusters of %d", v), said(what, ex(with(4, v, 1, 1), see, 8, 32), 8);
  said("clusters of nothing", ex(with(4), see, 8, 32), 8);
  cuFuncSetAttribute(see, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1);
  said("12 allowed", ex(with(4, 12, 1, 1), see, 12, 32), 12);
  void* args[] = {&o};
  said("cooperative", ex(with(2, 1), meet, 6, 32), 6);
  said("cooperative", cuLaunchCooperativeKernel(meet, 6, 1, 1, 32, 1, 1, 0, s, args), 6);
  said("too many blocks", ex(with(2, 1), meet, 1153, 32), 0);
  said("much shared memory", ex(with(2, 1), note, 1, 1, 1, 60000), 0);
  said("declared", cuLaunchKernel(fixed, 6, 1, 1, 32, 1, 1, 0, s, args, nullptr), 6);
  said("declared, 5 blocks", cuLaunchKernel(fixed, 5, 1, 1, 32, 1, 1, 0, s, args, nullptr), 6);
  said("declared and 3", ex(with(4, 3, 1, 1), fixed, 6, 32), 6);
  CUevent timed, e;
  cuEventCreate(&timed, 0), cuEventCreate(&e, CU_EVENT_DISABLE_TIMING);
  for (int id : {7, 12}) {
    said("an event", ex(event(id, e), note, 1, 1, 3), 0);
    said("with a time", ex(event(id, timed), note, 1, 1, 3), 0);
    said("no event", ex(event(id, nullptr), note, 1, 1, 3), 0);
  }
  said("a node that is none", ex(with(13, 1), note, 1, 1, 3), 0);

  CUgraph g;
  CUgraphNode n;
  CUDA_KERNEL_NODE_PARAMS p;
  memset(&p, 0, sizeof p);
  p.func = see, p.gridDimX = 8, p.gridDimY = p.gridDimZ = 1, p.blockDimX = 32, p.blockDimY = p.blockDimZ = 1, p.kernelParams = args;
  cuGraphCreate(&g, 0), cuGraphAddKernelNode(&n, g, nullptr, 0, &p);
  printf("node:");
  for (int id = 0; id <= 19; id++) get(n, id);
  printf("\nset:");
  for (int id = 0; id <= 19; id++)
    if (id != 1 && id != 7 && id != 12 && id != 13) printf(" %d=%d", id, set(n, id, id == 4 ? 3 : 101, 1, 1));
  printf(" %d %d\n", set(n, 2, 0), set(n, 4, 4, 1, 1));
  run("clusters of 4", g, 8);
  p.gridDimX = 6;
  printf("6 blocks: %d\n", int(cuGraphKernelNodeSetParams(n, &p)));

  cuStreamBeginCapture(s, CU_STREAM_CAPTURE_MODE_GLOBAL);
  int r = ex(with(4, 2, 1, 1), see, 8, 32);
  r = r * 1000 + ex(event(12, e), early, 1, 1, 1);
  r = r * 1000 + ex(with(6, 1), late, 1, 1, 2);
  cuStreamWaitEvent(s, e, 0);
  r = r * 1000 + ex(with(13, 1), note, 1, 1, 3);
  printf("recorded: %d %d\n", r, int(cuStreamEndCapture(s, &g)));
  size_t count = 0, edges = 0;
  CUgraphNode nodes[8], a[8], b[8];
  CUgraphEdgeData data[8];
  cuGraphGetNodes(g, nullptr, &count), cuGraphGetNodes(g, nodes, &count);
  memset(data, 0, sizeof data);
  cuGraphGetEdges(g, nullptr, nullptr, nullptr, &edges), cuGraphGetEdges(g, a, b, data, &edges);
  std::string lines[8];  // without the order in which the driver has them
  for (size_t i = 0; i < edges; i++) {
    char line[64];
    sprintf(line, " %d-%d(%d %d %d)", int(std::find(nodes, nodes + count, a[i]) - nodes), int(std::find(nodes, nodes + count, b[i]) - nodes), data[i].from_port, data[i].to_port, data[i].type);
    lines[i] = line;
  }
  std::sort(lines, lines + edges);
  for (const std::string& line : lines) printf("%s", line.c_str());
  printf("\n");
  for (size_t i = 0; i < count; i++, printf("\n"))
    for (int id : {2, 4, 5, 8, 9}) get(nodes[i], id);
  run("recorded", g, 8);
  edges = 0;
  printf("no room: %d %d\n", int(cuGraphGetNodes(g, nodes, &edges)), int(cuGraphGetEdges(g, a, b, data, &edges)));
  printf("clusters of 2 and 4: ");
  CUlaunchAttribute two[] = {with(4, 2, 1, 1), with(11, 4, 1, 1)};
  CUlaunchConfig both;
  memset(&both, 0, sizeof both);
  both.gridDimX = 8, both.gridDimY = both.gridDimZ = 1, both.blockDimX = 32, both.blockDimY = both.blockDimZ = 1, both.hStream = s, both.attrs = two, both.numAttrs = 2;
  said("preferred", cuLaunchKernelEx(&both, see, args, nullptr), 8);

  /* which refused launches end a recording */
  void* extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, args, CU_LAUNCH_PARAM_BUFFER_SIZE, &count, CU_LAUNCH_PARAM_END};
  const char* const names[] = {"clusters that do not fit", "too many blocks", "a value that is none", "an event with a time", "empty", "a block of 2000", "much shared memory", "arguments twice", "no kernel", "declared, 5 blocks"};
  for (int i = 0; i < 10; i++) {
    cuStreamBeginCapture(s, CU_STREAM_CAPTURE_MODE_GLOBAL);
    r = i == 0 ? ex(with(4, 3, 1, 1), see, 8, 32) : i == 1 ? ex(with(2, 1), meet, 1153, 32) : i == 2 ? ex(with(10, 2), note, 1, 1) : i == 3 ? ex(event(7, timed), note, 1, 1)
      : i == 4 ? cuLaunchKernel(see, 0, 1, 1, 32, 1, 1, 0, s, args, nullptr) : i == 5 ? cuLaunchKernel(see, 1, 1, 1, 2000, 1, 1, 0, s, args, nullptr) : i == 6 ? cuLaunchKernel(see, 1, 1, 1, 1, 1, 1, 60000, s, args, nullptr)
      : i == 7 ? cuLaunchKernel(see, 1, 1, 1, 1, 1, 1, 0, s, args, extra) : i == 8 ? cuLaunchKernel(nullptr, 1, 1, 1, 1, 1, 1, 0, s, args, nullptr) : cuLaunchKernel(fixed, 5, 1, 1, 32, 1, 1, 0, s, args, nullptr);
    g = nullptr;
    printf("%s: %d %d\n", names[i], r, int(cuStreamEndCapture(s, &g)));
  }

  /* clusters that the program asks of a kernel */
  const CUfunction_attribute must = CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET, width = CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH, height = CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT, depth = CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH;
  auto launches = [&](const char* w, int first) {
    printf("%s, ", w);
    printf("%d ", first), said("plain", cuLaunchKernel(see, 8, 1, 1, 32, 1, 1, 0, s, args, nullptr), 8);
    said(" clusters of 2", ex(with(4, 2, 1, 1), see, 8, 32), 8);
    said(" clusters of 4", ex(with(4, 4, 1, 1), see, 8, 32), 8);
  };
  launches("must be set", cuFuncSetAttribute(see, must, 1));
  cuFuncSetAttribute(see, must, 0);
  launches("a width", cuFuncSetAttribute(see, width, 2));
  launches("and a height", cuFuncSetAttribute(see, height, 1));
  launches("and a depth", cuFuncSetAttribute(see, depth, 1));
  cuFuncSetAttribute(see, width, 0);
  launches("no width", cuFuncSetAttribute(see, height, 0));
  printf("of a kernel that declares them: %d %d", int(cuFuncSetAttribute(fixed, must, 0)), int(cuFuncSetAttribute(fixed, width, 3)));
  int v = -7;
  cuFuncGetAttribute(&v, width, fixed);
  printf(" %d\n", v);
}
