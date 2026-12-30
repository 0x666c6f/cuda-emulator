// SPDX-License-Identifier: Apache-2.0
// Nodes of a CUDA graph that hold graphs: IF, WHILE and SWITCH. README.md has the commands
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using Handle = cudaGraphConditionalHandle;

__global__ void note(int* trail, int id) { trail[++trail[0]] = id; }
__global__ void give(Handle h, const unsigned* value) { cudaGraphSetConditional(h, *value); }
__global__ void down(Handle h, unsigned* left, int* trail, int id) {
  trail[++trail[0]] = id;
  cudaGraphSetConditional(h, --*left);
}
__global__ void many(Handle h, unsigned value) { cudaGraphSetConditional(h, value); }  // the same value from every thread
__global__ void one_of(Handle h, unsigned value) {
  if (blockIdx.x == 2 && threadIdx.x == 77) cudaGraphSetConditional(h, value);
}
__global__ void twice(Handle h, unsigned first, unsigned second) {
  cudaGraphSetConditional(h, first);
  cudaGraphSetConditional(h, second);
}

static int* trail;       // [0]: how many, then what ran
static unsigned* value;  // two numbers that kernels read
static cudaStream_t stream;

static std::string ran() {
  int h[256];
  cudaMemcpy(h, trail, sizeof h, cudaMemcpyDeviceToHost);
  cudaMemset(trail, 0, sizeof h);
  std::string s = "ran";
  for (int i = 1; i <= h[0] && i < 256; i++) s += " " + std::to_string(h[i]);
  return h[0] ? s : "ran nothing";
}
static void put(unsigned a, unsigned b = 0) {
  const unsigned h[2] = {a, b};
  cudaMemcpy(value, h, 8, cudaMemcpyHostToDevice);
}
static int launch(cudaGraphExec_t x) {
  const int e = cudaGraphLaunch(x, stream), f = cudaStreamSynchronize(stream);
  return e ? e : f;
}
template <class F, class... A>
static int kernel(cudaGraphNode_t* node, cudaGraph_t g, const cudaGraphNode_t* after, F* f, A... a) {
  void* args[] = {&a...};
  cudaGraphNodeParams p = {cudaGraphNodeTypeKernel};
  p.kernel.func = (void*)f;
  p.kernel.gridDim = p.kernel.blockDim = {1, 1, 1};
  p.kernel.kernelParams = args;
  cudaGraphNode_t n = nullptr;
  const int e = cudaGraphAddNode(&n, g, after, nullptr, after ? 1 : 0, &p);
  if (node) *node = n;
  return e;
}
struct Body {
  int error;
  cudaGraphNode_t node;
  cudaGraph_t graph[8];
};
static Body body(cudaGraph_t g, const cudaGraphNode_t* after, Handle h, cudaGraphConditionalNodeType type, unsigned size) {
  Body b{};
  cudaGraphNodeParams p = {cudaGraphNodeTypeConditional};
  p.conditional.handle = h, p.conditional.type = type, p.conditional.size = size;
  b.error = cudaGraphAddNode(&b.node, g, after, nullptr, after ? 1 : 0, &p);
  if (!b.error) for (unsigned i = 0; i < size && i < 8; i++) b.graph[i] = p.conditional.phGraph_out[i];
  return b;
}
static cudaGraph_t graph() { cudaGraph_t g; cudaGraphCreate(&g, 0); return g; }
static Handle handle(cudaGraph_t g, unsigned start = 0, unsigned flags = 0) {
  Handle h = 0;
  const int e = cudaGraphConditionalHandleCreate(&h, g, start, flags);
  if (e) printf("  a handle: %d\n", e);
  return h;
}
static cudaGraphExec_t ready(cudaGraph_t g) {
  cudaGraphExec_t x = nullptr;
  const int e = cudaGraphInstantiate(&x, g, nullptr, nullptr, 0);
  if (e) printf("  instantiate: %d\n", e);
  return x;
}
static size_t nodes(cudaGraph_t g) { size_t n = 0; cudaGraphGetNodes(g, nullptr, &n); return n; }

// A kernel gives the value, a node with `size` graphs reads it, and a kernel follows
static void choice(const char* what, cudaGraphConditionalNodeType type, unsigned size, std::vector<unsigned> values) {
  cudaGraph_t g = graph();
  const Handle h = handle(g);
  cudaGraphNode_t first;
  int e = kernel(&first, g, nullptr, give, h, (const unsigned*)value);
  Body b = body(g, &first, h, type, size);
  if (b.error) { printf("%s: %d\n", what, b.error); cudaGraphDestroy(g); return; }
  for (unsigned i = 0; i < size; i++) e = e ? e : kernel(nullptr, b.graph[i], nullptr, note, trail, int(10 + i));
  e = e ? e : kernel(nullptr, g, &b.node, note, trail, 99);
  cudaGraphExec_t x = ready(g);
  for (unsigned v : values) {
    put(v);
    const int l = launch(x);
    printf("%s, value %u: %d %d, %s\n", what, v, e, l, ran().c_str());
  }
  cudaGraphExecDestroy(x), cudaGraphDestroy(g);
}

static void loops() {
  for (unsigned times : {1u, 3u, 17u}) {
    cudaGraph_t g = graph();
    const Handle h = handle(g, 1, cudaGraphCondAssignDefault);
    Body b = body(g, nullptr, h, cudaGraphCondTypeWhile, 1);
    cudaGraphNode_t n;
    int e = kernel(&n, b.graph[0], nullptr, note, trail, 5);
    e = e ? e : kernel(nullptr, b.graph[0], &n, down, h, value, trail, 6);
    kernel(nullptr, g, &b.node, note, trail, 99);
    cudaGraphExec_t x = ready(g);
    for (int again = 0; again < 2; again++) {
      put(times);
      const int l = launch(x);
      printf("while, %u times: %d %d, %s\n", times, e, l, ran().c_str());
    }
    cudaGraphExecDestroy(x), cudaGraphDestroy(g);
  }
  // A loop in a loop: the inner handle comes from the outer graph, or from the graph of the body
  for (int from_body = 0; from_body < 2; from_body++) {
    cudaGraph_t g = graph();
    const Handle h = handle(g, 1, cudaGraphCondAssignDefault);
    Body outer = body(g, nullptr, h, cudaGraphCondTypeWhile, 1);
    const Handle k = handle(from_body ? outer.graph[0] : g, 1, cudaGraphCondAssignDefault);
    cudaGraphNode_t n;
    int e = kernel(&n, outer.graph[0], nullptr, note, trail, 1);
    Body inner = body(outer.graph[0], &n, k, cudaGraphCondTypeIf, 1);
    printf("a node in a body, handle of the %s: %d %d\n", from_body ? "body" : "graph", e, inner.error);
    if (!inner.error) {
      kernel(nullptr, inner.graph[0], nullptr, note, trail, 2);
      kernel(nullptr, outer.graph[0], &inner.node, down, h, value, trail, 3);
      cudaGraphExec_t x = ready(g);
      put(3);
      const int l = launch(x);
      printf("  %d, %s\n", l, ran().c_str());
      cudaGraphExecDestroy(x);
    }
    cudaGraphDestroy(g);
  }
}

// The start value of a node in a loop: once for the launch, or each time around
static void around() {
  cudaGraph_t g = graph();
  const Handle h = handle(g, 1, cudaGraphCondAssignDefault), k = handle(g, 1, cudaGraphCondAssignDefault);
  Body outer = body(g, nullptr, h, cudaGraphCondTypeWhile, 1);
  Body inner = body(outer.graph[0], nullptr, k, cudaGraphCondTypeIf, 2);
  for (int i = 0; i < 2; i++) kernel(nullptr, inner.graph[i], nullptr, note, trail, 1 + i);
  cudaGraphNode_t n;
  kernel(&n, outer.graph[0], &inner.node, many, k, 0u);
  kernel(nullptr, outer.graph[0], &n, down, h, value, trail, 3);
  cudaGraphExec_t x = ready(g);
  for (int again = 0; again < 2; again++) {
    put(3);
    const int l = launch(x);
    printf("a start value in a loop: %d, %s\n", l, ran().c_str());
  }
  cudaGraphExecDestroy(x), cudaGraphDestroy(g);
}

// What a handle has at a launch: the value that it was made with, or the one that a kernel gave before
static void starts() {
  for (unsigned start : {0u, 1u, 2u}) for (unsigned flags : {0u, 1u}) {
    cudaGraph_t g = graph();
    const Handle h = handle(g, start, flags);
    Body b = body(g, nullptr, h, cudaGraphCondTypeSwitch, 3);
    for (int i = 0; i < 3; i++) kernel(nullptr, b.graph[i], nullptr, note, trail, 10 + i);
    kernel(nullptr, g, &b.node, give, h, (const unsigned*)value);  // after the node
    cudaGraphExec_t x = ready(g);
    printf("start %u, flags %u:", start, flags);
    if (!flags) put(1), launch(x), ran();  // CUDA does not say what the first launch sees
    for (unsigned v : {2u, 1u, 0u}) {
      put(v);
      const int l = launch(x);
      printf(" %d %s, then %u;", l, ran().c_str(), v);
    }
    printf("\n");
    cudaGraphExecDestroy(x), cudaGraphDestroy(g);
  }
}

static void kernels() {
  cudaGraph_t g = graph();
  const Handle h = handle(g), k = handle(g), m = handle(g);
  void* a1[] = {(void*)&h, nullptr};
  unsigned seven = 7, one = 1, two = 2;
  a1[1] = &one;
  cudaKernelNodeParams p{};
  p.func = (void*)many, p.gridDim = {4, 1, 1}, p.blockDim = {128, 1, 1}, p.kernelParams = a1;
  cudaGraphNode_t n[3];
  int e = cudaGraphAddKernelNode(&n[0], g, nullptr, 0, &p);
  void* a2[] = {(void*)&k, &two};
  p.func = (void*)one_of, p.kernelParams = a2;
  e = e ? e : int(cudaGraphAddKernelNode(&n[1], g, &n[0], 1, &p));
  void* a3[] = {(void*)&m, &seven, &one};
  p.func = (void*)twice, p.kernelParams = a3, p.gridDim = p.blockDim = {1, 1, 1};
  e = e ? e : int(cudaGraphAddKernelNode(&n[2], g, &n[1], 1, &p));
  const Handle all[] = {h, k, m};
  cudaGraphNode_t after = n[2];
  for (int i = 0; i < 3; i++) {
    Body b = body(g, &after, all[i], cudaGraphCondTypeSwitch, 3);
    for (int j = 0; j < 3; j++) kernel(nullptr, b.graph[j], nullptr, note, trail, 10 * i + j);
    after = b.node;
  }
  cudaGraphExec_t x = ready(g);
  const int l = launch(x);
  printf("from every thread, from one, twice: %d %d, %s\n", e, l, ran().c_str());
  cudaGraphExecDestroy(x), cudaGraphDestroy(g);

  // Two nodes with one handle
  g = graph();
  const Handle s = handle(g, 1, cudaGraphCondAssignDefault);
  Body b = body(g, nullptr, s, cudaGraphCondTypeIf, 1), c = body(g, &b.node, s, cudaGraphCondTypeIf, 1);
  printf("two nodes with a handle: %d %d", b.error, c.error);
  cudaGraph_t other = graph();
  const Handle t = handle(other);
  const int inside = body(b.graph[0], nullptr, s, cudaGraphCondTypeIf, 1).error, away = body(g, nullptr, t, cudaGraphCondTypeIf, 1).error, again = body(g, nullptr, t, cudaGraphCondTypeIf, 1).error;
  const int home = body(other, nullptr, t, cudaGraphCondTypeIf, 1).error, third = body(other, nullptr, s, cudaGraphCondTypeIf, 1).error;
  printf(", the second in the body %d, both in another graph %d %d, and one in its own %d, and one elsewhere %d\n", inside, away, again, home, third);
  cudaGraphDestroy(g), cudaGraphDestroy(other);
}

// What a body may hold
static void members() {
  static int here[4];
  cudaGraph_t child = graph();
  kernel(nullptr, child, nullptr, note, trail, 44);
  cudaMemsetParams ms{};
  ms.dst = value, ms.value = 9, ms.elementSize = 4, ms.width = 2, ms.height = 1;
  cudaHostNodeParams host{[](void*) { printf("  host\n"); }, nullptr};
  cudaEvent_t event;
  cudaEventCreate(&event);
  cudaMemAllocNodeParams room{};
  room.poolProps.allocType = cudaMemAllocationTypePinned, room.poolProps.location.type = cudaMemLocationTypeDevice, room.bytesize = 64;
  const char* names[] = {"nothing", "empty", "memset", "memcpy", "child", "host", "record", "wait", "to the host", "alloc", "a child with a host node"};
  for (int k = 0; k < 11; k++) {
    cudaGraph_t g = graph();
    Body b = body(g, nullptr, handle(g, 1, cudaGraphCondAssignDefault), cudaGraphCondTypeIf, 1);
    cudaGraph_t in = b.graph[0];
    cudaGraphNode_t n;
    int e = 0;
    if (k == 1) e = cudaGraphAddEmptyNode(&n, in, nullptr, 0);
    if (k == 2) e = cudaGraphAddMemsetNode(&n, in, nullptr, 0, &ms);
    if (k == 3) e = cudaGraphAddMemcpyNode1D(&n, in, nullptr, 0, trail, value, 4, cudaMemcpyDeviceToDevice);
    if (k == 4) e = cudaGraphAddChildGraphNode(&n, in, nullptr, 0, child);
    if (k == 5) e = cudaGraphAddHostNode(&n, in, nullptr, 0, &host);
    if (k == 6) e = cudaGraphAddEventRecordNode(&n, in, nullptr, 0, event);
    if (k == 7) e = cudaGraphAddEventWaitNode(&n, in, nullptr, 0, event);
    if (k == 8) e = cudaGraphAddMemcpyNode1D(&n, in, nullptr, 0, here, value, 4, cudaMemcpyDeviceToHost);
    if (k == 9) e = cudaGraphAddMemAllocNode(&n, in, nullptr, 0, &room);
    if (k == 10) {
      cudaGraph_t other = graph();
      cudaGraphAddHostNode(&n, other, nullptr, 0, &host), e = cudaGraphAddChildGraphNode(&n, in, nullptr, 0, other), cudaGraphDestroy(other);
    }
    cudaGraphExec_t x = nullptr;
    cudaGraphInstantiateParams how{};
    const int i = cudaGraphInstantiateWithParams(&x, g, &how);
    if (i) printf("  refused: result %d, node %d\n", int(how.result_out), how.errNode_out == n);
    put(1);
    const int l = x ? launch(x) : -1;
    unsigned h[2] = {};
    cudaMemcpy(h, value, 8, cudaMemcpyDeviceToHost);
    printf("a body with %s: %d %d %d, %u %u, %s\n", names[k], e, i, l, h[0], h[1], ran().c_str());
    if (x) cudaGraphExecDestroy(x);
    cudaGraphDestroy(g);
  }
  cudaGraphDestroy(child), cudaEventDestroy(event);
}

static void questions() {
  cudaGraph_t g = graph(), other = graph();
  const Handle h = handle(g, 1, cudaGraphCondAssignDefault), foreign = handle(other);
  Handle none = 0;
  const int h1 = cudaGraphConditionalHandleCreate(&none, g, 5, 0), h2 = cudaGraphConditionalHandleCreate(&none, g, 0, 2), h3 = cudaGraphConditionalHandleCreate(&none, nullptr, 0, 0);
  printf("handles: %d %d %d\n", h1, h2, h3);
  printf("no handle: %d\n", body(g, nullptr, 0, cudaGraphCondTypeIf, 1).error);
  printf("a handle of another graph: %d\n", body(g, nullptr, foreign, cudaGraphCondTypeIf, 1).error);
  for (int type = 0; type < 4; type++) {
    printf("type %d, sizes:", type);
    for (unsigned size : {0u, 1u, 2u, 3u, 8u}) printf(" %d", body(g, nullptr, handle(g), cudaGraphConditionalNodeType(type), size).error);
    printf("\n");
  }
  cudaGraphDestroy(g);
  g = graph();
  const Handle k = handle(g, 1, cudaGraphCondAssignDefault);
  Body b = body(g, nullptr, k, cudaGraphCondTypeIf, 2);
  cudaGraphNodeType type;
  int e = cudaGraphNodeGetType(b.node, &type);
  printf("its type: %d %d, %zu nodes in the graph, %zu in the body\n", e, int(type), nodes(g), nodes(b.graph[0]));
  kernel(nullptr, b.graph[0], nullptr, note, trail, 1);
  cudaGraph_t copy = nullptr;
  const int c1 = cudaGraphClone(&copy, g), c0 = cudaGraphClone(&copy, b.graph[0]);
  cudaGraphNode_t child;
  const int c2 = cudaGraphAddChildGraphNode(&child, other, nullptr, 0, g), c3 = cudaGraphAddChildGraphNode(&child, other, nullptr, 0, b.graph[0]);
  printf("a copy %d, a child %d, the body as a child %d, a copy of the body %d\n", c1, c2, c3, c0);
  cudaGraphExec_t x = nullptr, y = nullptr, z = nullptr;
  const int i0 = cudaGraphInstantiate(&z, b.graph[0], nullptr, nullptr, 0), i1 = cudaGraphInstantiate(&x, g, nullptr, nullptr, 0), i2 = cudaGraphInstantiate(&y, g, nullptr, nullptr, 0);
  printf("instantiate: the body %d, the graph %d, once more %d\n", i0, i1, i2);
  int l = launch(x);
  printf("  %d, %s\n", l, ran().c_str());
  const int d = cudaGraphExecDestroy(x);
  const int i3 = cudaGraphInstantiate(&y, g, nullptr, nullptr, 0);
  l = i3 ? -1 : launch(y);
  printf("  after the end of the first: %d %d %d, %s\n", d, i3, l, ran().c_str());
  const int d1 = cudaGraphDestroy(b.graph[0]);
  printf("destroy the body: %d, %zu nodes\n", d1, nodes(b.graph[0]));
  const int d2 = cudaGraphDestroyNode(b.node);
  printf("destroy the node: %d, %zu nodes\n", d2, nodes(g));
  printf("its handle once more: %d\n", body(g, nullptr, k, cudaGraphCondTypeIf, 1).error);
  cudaGraphNodeParams change = {cudaGraphNodeTypeConditional};
  change.conditional.handle = handle(g), change.conditional.type = cudaGraphCondTypeIf, change.conditional.size = 1;
  const Body late = body(g, nullptr, handle(g), cudaGraphCondTypeIf, 1);
  printf("set its parameters: %d, in the executable graph %d\n", int(cudaGraphNodeSetParams(late.node, &change)), y ? int(cudaGraphExecNodeSetParams(y, b.node, &change)) : -1);
  if (y) { l = launch(y); printf("  %d, %s\n", l, ran().c_str()); cudaGraphExecDestroy(y); }
  cudaGraph_t guest = graph();
  Body one = body(guest, nullptr, handle(guest, 1, cudaGraphCondAssignDefault), cudaGraphCondTypeIf, 1);
  kernel(nullptr, one.graph[0], nullptr, note, trail, 1);
  x = ready(guest);
  // The executable graph has its own bodies
  kernel(nullptr, one.graph[0], nullptr, note, trail, 77);
  l = launch(x);
  printf("a body that grows later: %d, %s\n", l, ran().c_str());
  const int d3 = cudaGraphNodeSetEnabled(x, one.node, 0);
  unsigned on = 7;
  const int d4 = cudaGraphNodeGetEnabled(x, one.node, &on);
  printf("switch it off: %d %d %u\n", d3, d4, on);
  const int d5 = cudaGraphDestroy(guest);
  l = launch(x);
  printf("without its graph: %d %d, %s\n", d5, l, ran().c_str());
  cudaGraphExecDestroy(x);
  cudaGraphDestroy(g), cudaGraphDestroy(other);
}

// Changes of the executable graph
static Body last;
static cudaGraph_t shaped(int id, cudaGraphNode_t* inner, unsigned start = 1, cudaGraphConditionalNodeType type = cudaGraphCondTypeIf, unsigned size = 2) {
  cudaGraph_t g = graph();
  Body b = last = body(g, nullptr, handle(g, start, cudaGraphCondAssignDefault), type, size);
  kernel(inner, b.graph[0], nullptr, note, trail, id);
  if (size > 1) kernel(nullptr, b.graph[1], nullptr, note, trail, id + 1);
  return g;
}
static void changes() {
  cudaGraphNode_t n, m;
  cudaGraph_t g = shaped(20, &n);
  cudaGraphExec_t x = ready(g);
  int id = 33;
  void* args[] = {&trail, &id};
  cudaKernelNodeParams p{};
  p.func = (void*)note, p.gridDim = p.blockDim = {1, 1, 1}, p.kernelParams = args;
  int e = cudaGraphExecKernelNodeSetParams(x, n, &p), l = launch(x);
  printf("a kernel in a body: %d %d, %s\n", e, l, ran().c_str());
  cudaGraphExecUpdateResultInfo info{};
  cudaGraph_t next = shaped(50, &m);
  e = cudaGraphExecUpdate(x, next, &info), l = launch(x);
  printf("update: %d, result %d, launch %d, %s\n", e, int(info.result), l, ran().c_str());
  cudaGraph_t zero = shaped(60, &m, 0);
  e = cudaGraphExecUpdate(x, zero, &info), l = launch(x);
  printf("update to a start of 0: %d, result %d, launch %d, %s\n", e, int(info.result), l, ran().c_str());
  cudaGraph_t other = shaped(70, &m, 1, cudaGraphCondTypeSwitch);
  e = cudaGraphExecUpdate(x, other, &info), l = launch(x);
  printf("update to another type: %d, result %d, launch %d, %s\n", e, int(info.result), l, ran().c_str());
  cudaGraph_t longer = shaped(80, &m);
  kernel(nullptr, last.graph[0], &m, note, trail, 81);
  e = cudaGraphExecUpdate(x, longer, &info), l = launch(x);
  printf("update to a longer body: %d, result %d, launch %d, %s\n", e, int(info.result), l, ran().c_str());
  cudaGraph_t less = shaped(90, &m, 1, cudaGraphCondTypeIf, 1);
  e = cudaGraphExecUpdate(x, less, &info), l = launch(x);
  printf("update to one body: %d, result %d, launch %d, %s\n", e, int(info.result), l, ran().c_str());
  cudaGraphNodeParams c = {cudaGraphNodeTypeKernel};
  id = 34;
  c.kernel.func = (void*)note, c.kernel.gridDim = c.kernel.blockDim = {1, 1, 1}, c.kernel.kernelParams = args;
  e = cudaGraphExecNodeSetParams(x, n, &c), l = launch(x);
  printf("the general way: %d %d, %s\n", e, l, ran().c_str());
  id = 35;
  e = cudaGraphNodeSetParams(n, &c);
  cudaGraphExecDestroy(x), x = ready(g), l = launch(x);
  printf("in the graph: %d %d, %s\n", e, l, ran().c_str());
  cudaGraphExecDestroy(x);
  for (cudaGraph_t old : {g, next, zero, other, longer, less}) cudaGraphDestroy(old);
  // The kernels of the new graph give their value to the new handle
  cudaGraph_t both[2];
  for (int i = 0; i < 2; i++) {
    cudaGraph_t t = both[i] = graph();
    const Handle h = handle(t);
    cudaGraphNode_t first;
    kernel(&first, t, nullptr, give, h, (const unsigned*)(value + i));
    Body b = body(t, &first, h, cudaGraphCondTypeSwitch, 3);
    for (int j = 0; j < 3; j++) kernel(nullptr, b.graph[j], nullptr, note, trail, 10 * i + j);
  }
  x = ready(both[0]);
  put(1, 2);
  l = launch(x);
  printf("before: %d, %s\n", l, ran().c_str());
  e = cudaGraphExecUpdate(x, both[1], &info), l = launch(x);
  printf("after: %d, result %d, launch %d, %s\n", e, int(info.result), l, ran().c_str());
  cudaGraphExec_t y = nullptr;
  const int i = cudaGraphInstantiate(&y, both[1], nullptr, nullptr, 0);
  printf("the graph of an update once more: %d\n", i);
  cudaGraphExecDestroy(x);
  for (cudaGraph_t t : both) cudaGraphDestroy(t);
}

// A stream records into a graph and into the body of its node
static void recorded() {
  cudaStream_t s;
  cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  int e = cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  cudaStreamCaptureStatus status;
  cudaGraph_t g;
  const cudaGraphNode_t* at;
  size_t n;
  cudaStreamGetCaptureInfo(s, &status, nullptr, &g, &at, nullptr, &n);
  const Handle h = handle(g);
  give<<<1, 1, 0, s>>>(h, value);
  cudaStreamGetCaptureInfo(s, &status, nullptr, &g, &at, nullptr, &n);
  cudaGraphNodeParams p = {cudaGraphNodeTypeConditional};
  p.conditional.handle = h, p.conditional.type = cudaGraphCondTypeWhile, p.conditional.size = 1;
  cudaGraphNode_t loop;
  const int a = cudaGraphAddNode(&loop, g, at, nullptr, n, &p);
  const int u = cudaStreamUpdateCaptureDependencies(s, &loop, nullptr, 1, cudaStreamSetCaptureDependencies);
  note<<<1, 1, 0, s>>>(trail, 8);
  const int f = cudaStreamEndCapture(s, &g);
  const int b = cudaStreamBeginCaptureToGraph(s, p.conditional.phGraph_out[0], nullptr, nullptr, 0, cudaStreamCaptureModeGlobal);
  note<<<1, 1, 0, s>>>(trail, 7);
  down<<<1, 1, 0, s>>>(h, value, trail, 6);
  cudaGraph_t in = nullptr;
  const int d = cudaStreamEndCapture(s, &in);
  printf("recorded: %d %d %d %d %d %d, the body %d, %zu and %zu nodes\n", e, a, u, f, b, d, in == p.conditional.phGraph_out[0], nodes(g), nodes(p.conditional.phGraph_out[0]));
  cudaGraphExec_t x = ready(g);
  for (unsigned v : {0u, 1u, 4u}) {
    put(v);
    const int l = launch(x);
    printf("  value %u: %d, %s\n", v, l, ran().c_str());
  }
  cudaGraphExecDestroy(x), cudaGraphDestroy(g);
  // Nobody asks for the graph
  g = graph();
  const int b1 = cudaStreamBeginCaptureToGraph(s, g, nullptr, nullptr, 0, cudaStreamCaptureModeGlobal);
  note<<<1, 1, 0, s>>>(trail, 5);
  const int d1 = cudaStreamEndCapture(s, nullptr), b2 = cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  note<<<1, 1, 0, s>>>(trail, 5);
  const int d2 = cudaStreamEndCapture(s, nullptr);
  const int again = cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  printf("no place for the graph: into one %d %d, %zu nodes, a new one %d %d, once more %d\n", b1, d1, nodes(g), b2, d2, again);
  cudaGraph_t rest = nullptr;
  cudaStreamEndCapture(s, &rest), cudaGraphDestroy(rest), cudaGraphDestroy(g), cudaStreamDestroy(s);
}

// Handles where they have no place. Each in a process of its own, as a fault ends the context
static void alone(const std::string& what) {
  cudaGraph_t home = graph(), guest = graph();
  const Handle far = handle(home, 1, cudaGraphCondAssignDefault), near = handle(guest, 1, cudaGraphCondAssignDefault);
  Body b = body(guest, nullptr, what == "foreign" || what == "foreign, both ready" ? far : near, cudaGraphCondTypeIf, 1);
  kernel(nullptr, b.graph[0], nullptr, note, trail, 1);
  int e = 0, l = 0;
  if (what == "too early") {
    many<<<1, 1, 0, stream>>>(near, 1);
    e = cudaStreamSynchronize(stream);
  } else {
    if (what == "foreign, both ready") {
      Body c = body(home, nullptr, far, cudaGraphCondTypeIf, 1);
      kernel(nullptr, c.graph[0], nullptr, note, trail, 2);
      printf("  the other: %d\n", c.error), ready(home);
    }
    cudaGraphExec_t x = ready(guest);
    if (what == "between") {
      e = launch(x);
      many<<<1, 1, 0, stream>>>(near, 0);
      l = cudaStreamSynchronize(stream);
    } else if (what == "another graph") {
      cudaGraph_t giver = graph();
      kernel(nullptr, giver, nullptr, many, near, 0u);
      e = launch(ready(giver)), l = launch(x);
    } else if (what == "too late") {
      e = launch(x), cudaGraphExecDestroy(x);
      many<<<1, 1, 0, stream>>>(near, 1);
      l = cudaStreamSynchronize(stream);
    } else if (x) l = launch(x);
  }
  printf("%s: %d %d %d", what.c_str(), b.error, e, l);
  if (!e && !l) printf(", %s", ran().c_str());
  printf("\n");
}

int main(int count, char** words) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  cudaMalloc(&trail, 1024), cudaMalloc(&value, 8), cudaStreamCreate(&stream);
  cudaMemset(trail, 0, 1024);
  if (count > 1) return alone(words[1]), 0;
  choice("if", cudaGraphCondTypeIf, 1, {0, 1, 2, 0x80000000u, 0xFFFFFFFFu});
  choice("if and else", cudaGraphCondTypeIf, 2, {0, 1, 7});
  choice("switch of one", cudaGraphCondTypeSwitch, 1, {0, 1});
  choice("switch of five", cudaGraphCondTypeSwitch, 5, {0, 1, 4, 5, 0xFFFFFFFFu, 2});
  loops();
  around();
  starts();
  kernels();
  members();
  questions();
  changes();
  recorded();
  printf("last: %d\n", int(cudaGetLastError()));
}
