// SPDX-License-Identifier: Apache-2.0
// Kernels that launch graphs: when these run, which launches are refused, and which graphs may be launched.
// Each kernel writes its number in a list. Graphs beside others have no order, so their numbers are sorted.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

constexpr unsigned long long TAIL = 0x0100000000000000, FORGET = 0x0200000000000000, SIBLING = 0x0300000000000000;  // the values of the three streams
constexpr unsigned long long HOST = 0, DEVICE = cudaGraphInstantiateFlagDeviceLaunch;
constexpr int ENTRIES = 1024, MANY = 125;

struct Answers {
  int first[4];        // of the first launches, -1 where there was none
  int refused, error;  // the first launch with an error
  int own, inside;     // cudaGetCurrentGraphExec: the graph launched, any graph
};

__global__ void note(int* list, int id) { list[atomicAdd(list, 1) + 1] = id; }

__global__ void slow(int* list, int id) {
  for (int i = 0; i < 4; i++) __nanosleep(1000000);
  list[atomicAdd(list, 1) + 1] = id;
}

__device__ void keep(Answers* a, int i, int error) {
  if (i < 4) a->first[i] = error;
  if (error && a->refused < 0) a->refused = i, a->error = error;
}

__global__ void start(int* list, int id, cudaGraphExec_t graph, unsigned long long how, Answers* a, int times) {
  list[atomicAdd(list, 1) + 1] = id;
  for (int i = 0; i < times; i++) keep(a, i, cudaGraphLaunch(graph, (cudaStream_t)how));
  a->own = cudaGetCurrentGraphExec() == graph, a->inside = cudaGetCurrentGraphExec() != 0;
}

__global__ void start_all(cudaGraphExec_t* graphs, unsigned long long how, Answers* a, int count) {
  for (int i = 0; i < count; i++) keep(a, i, cudaGraphLaunch(graphs[i], (cudaStream_t)how));
}

__global__ void start_self(int* list, int id, int* left, unsigned long long how, int* error) {
  list[atomicAdd(list, 1) + 1] = id;
  if (--*left > 0) *error = cudaGraphLaunch(cudaGetCurrentGraphExec(), (cudaStream_t)how);
}

int *list, *left;
Answers* answers;
cudaStream_t stream;

struct Graph {
  cudaGraph_t graph;
  cudaGraphNode_t last;
  size_t nodes = 0;
  Graph() { cudaGraphCreate(&graph, 0); }
  template <class... P, class... A>
  Graph& then(void (*kernel)(P...), A... a) {
    [&](P... p) {
      void* arguments[] = {&p...};
      cudaKernelNodeParams node{};
      node.func = (void*)kernel, node.gridDim = node.blockDim = dim3(1, 1, 1), node.kernelParams = arguments;
      const cudaGraphNode_t before = nodes ? last : nullptr;
      if (const int e = cudaGraphAddKernelNode(&last, graph, nodes ? &before : nullptr, nodes != 0, &node)) printf("a node: %d\n", e);
      nodes++;
    }(a...);
    return *this;
  }
  cudaGraphExec_t ready(unsigned long long flags = DEVICE, bool upload = true) {
    cudaGraphExec_t x = nullptr;
    cudaGraphInstantiateParams p{};
    p.flags = flags | (flags && upload ? cudaGraphInstantiateFlagUpload : 0), p.uploadStream = stream;
    if (const int e = cudaGraphInstantiateWithParams(&x, graph, &p)) printf("the graph: %d %d\n", e, int(p.result_out));
    cudaStreamSynchronize(stream);
    return x;
  }
};

void run(const char* what, cudaGraphExec_t graph, bool in_order = true, int times = 1) {
  int h[ENTRIES], error = 0;
  cudaMemset(list, 0, sizeof h);
  memset(answers, -1, sizeof *answers);
  for (int i = 0; i < times; i++) error = std::max(error, int(cudaGraphLaunch(graph, stream)));
  const int after = cudaStreamSynchronize(stream);
  cudaMemcpy(h, list, sizeof h, cudaMemcpyDeviceToHost);
  const Answers& a = *answers;
  printf("%s: %d %d, launches %d %d %d %d, refused %d with %d, own %d in %d, ran", what, error, after, a.first[0], a.first[1], a.first[2], a.first[3], a.refused, a.error, a.own, a.inside);
  if (!in_order) std::sort(h + 1, h + 1 + h[0]);
  if (h[0] > 40) printf(" %d kernels", h[0]);
  else for (int i = 1; i <= h[0]; i++) printf(" %d", h[i]);
  printf("\n");
}

/* A graph whose first kernel launches `graph`, and whose second comes behind it */
cudaGraphExec_t parent(cudaGraphExec_t graph, unsigned long long how, int times = 1, unsigned long long flags = DEVICE, void (*second)(int*, int) = note) {
  return Graph().then(start, list, 1, graph, how, answers, times).then(second, list, 2).ready(flags);
}
cudaGraphExec_t line(std::initializer_list<int> ids, unsigned long long flags = DEVICE, bool upload = true) {
  Graph g;
  for (int id : ids) g.then(note, list, id);
  return g.ready(flags, upload);
}

void order() {
  const cudaGraphExec_t child = line({50, 51}), other = line({60});
  run("a tail", parent(child, TAIL));
  run("a tail of a graph for the host", parent(child, TAIL, 1, HOST));
  run("a tail of a slow graph", parent(child, TAIL, 1, DEVICE, slow));
  run("the same tail three times", parent(child, TAIL, 3));
  run("two tails", Graph().then(start, list, 1, child, TAIL, answers, 1).then(start, list, 2, other, TAIL, answers, 1).then(note, list, 3).ready());
  run("tails of a tail", Graph().then(start, list, 10, parent(line({70}), TAIL), TAIL, answers, 1).then(start, list, 11, line({80}), TAIL, answers, 1).ready());
  run("forget", parent(child, FORGET), false);
  run("forget, from a graph for the host", parent(child, FORGET, 1, HOST), false);
  run("forget twice", parent(child, FORGET, 2), false);
  run("forget, then a tail", Graph().then(start, list, 1, child, FORGET, answers, 1).then(start, list, 2, other, TAIL, answers, 1).then(slow, list, 3).ready(), false);
  run("a sibling of the outermost graph", parent(child, SIBLING), false);
  run("a sibling, from a graph for the host", parent(child, SIBLING, 1, HOST), false);
  run("a sibling of one beside", parent(parent(child, SIBLING), FORGET), false);
  run("a tail of one beside", parent(parent(child, TAIL), FORGET), false);
  run("beside a tail", parent(parent(child, FORGET), TAIL), false);
  const cudaGraphExec_t x = parent(child, TAIL);
  run("two launches", x, true, 2);
  run("again", x);
}

void itself() {
  const auto set = [&](int n) { *left = n; };
  const cudaGraphExec_t tail = Graph().then(start_self, list, 7, left, TAIL, &answers->first[0]).then(note, list, 8).ready();
  set(5), run("itself as a tail", tail);
  set(1), run("not once more", tail);
  set(300), run("300 times", tail);
  set(5), run("itself, forget", Graph().then(start_self, list, 7, left, FORGET, &answers->first[0]).ready());
  const cudaGraphExec_t sibling = Graph().then(start_self, list, 7, left, SIBLING, &answers->first[0]).ready();
  set(5), run("itself as a sibling", sibling);
  set(3), run("itself as a tail, twice", Graph().then(start_self, list, 7, left, TAIL, &answers->first[0]).then(start_self, list, 8, left, TAIL, &answers->first[1]).ready());
}

void refused() {
  const cudaGraphExec_t child = line({50, 51});
  run("no graph", parent(nullptr, TAIL));
  run("no stream", parent(child, 0));
  run("stream 3", parent(child, 3));
  run("a graph for the host", parent(line({50}, HOST), TAIL));
  const cudaGraphExec_t late = line({50}, DEVICE, false);
  run("not uploaded", parent(late, TAIL));
  printf("upload: %d\n", int(cudaGraphUpload(late, stream)));
  cudaStreamSynchronize(stream);
  run("uploaded", parent(late, TAIL));
  const cudaGraphExec_t launched = line({50}, DEVICE, false);
  run("a launch of the host", launched);
  run("behind it", parent(launched, TAIL));
  run("over, once more", Graph().then(start, list, 1, child, FORGET, answers, 1).then(slow, list, 2).then(start, list, 3, child, FORGET, answers, 1).ready(), false);
  run("over, then as a tail", Graph().then(start, list, 1, child, FORGET, answers, 1).then(slow, list, 2).then(start, list, 3, child, TAIL, answers, 1).ready(), false);
  run("a tail already", Graph().then(start, list, 1, child, TAIL, answers, 1).then(start, list, 3, child, FORGET, answers, 1).ready());
}

void many() {
  cudaGraphExec_t* graphs;
  cudaMallocManaged(&graphs, MANY * sizeof *graphs);
  for (int i = 0; i < MANY; i++) graphs[i] = line({100 + i});
  for (int n : {119, 120, 121, MANY}) {
    printf("%d ", n);
    run("forget", Graph().then(start_all, graphs, FORGET, answers, n).then(slow, list, 2).ready());
  }
  run("siblings", Graph().then(start_all, graphs, SIBLING, answers, MANY).then(slow, list, 2).ready());
  run("tails", Graph().then(start_all, graphs, TAIL, answers, MANY).then(note, list, 2).ready());
}

/* What a graph for the device may hold */
void nodes() {
  const char* const names[] = {"nothing", "an empty node", "the record of an event", "the wait for an event", "memory", "a copy", "a graph of a kernel", "a graph of a host function", "a host function", "a condition", "a memory set"};
  cudaEvent_t event;
  cudaEventCreate(&event);
  static int here[4];
  const cudaHostNodeParams host{[](void*) {}, nullptr};
  for (int k = 0; k < 11; k++) {
    Graph g;
    cudaGraphNode_t n = nullptr;
    int added = 0;
    if (k == 1) added = cudaGraphAddEmptyNode(&n, g.graph, nullptr, 0);
    if (k == 2) added = cudaGraphAddEventRecordNode(&n, g.graph, nullptr, 0, event);
    if (k == 3) added = cudaGraphAddEventWaitNode(&n, g.graph, nullptr, 0, event);
    if (k == 4) {
      cudaMemAllocNodeParams p{};
      p.poolProps.allocType = cudaMemAllocationTypePinned, p.poolProps.location.type = cudaMemLocationTypeDevice, p.bytesize = 64;
      added = cudaGraphAddMemAllocNode(&n, g.graph, nullptr, 0, &p);
    }
    if (k == 5) added = cudaGraphAddMemcpyNode1D(&n, g.graph, nullptr, 0, here, list + 100, 4, cudaMemcpyDeviceToHost);
    if (k == 6) added = cudaGraphAddChildGraphNode(&n, g.graph, nullptr, 0, Graph().then(note, list, 44).graph);
    if (k == 7) {
      Graph inner;
      cudaGraphNode_t m;
      cudaGraphAddHostNode(&m, inner.graph, nullptr, 0, &host);
      added = cudaGraphAddChildGraphNode(&n, g.graph, nullptr, 0, inner.graph);
    }
    if (k == 8) added = cudaGraphAddHostNode(&n, g.graph, nullptr, 0, &host);
    if (k == 9) {
      cudaGraphNodeParams p = {cudaGraphNodeTypeConditional};
      cudaGraphConditionalHandleCreate(&p.conditional.handle, g.graph, 1, cudaGraphCondAssignDefault);
      p.conditional.type = cudaGraphCondTypeIf, p.conditional.size = 1;
      added = cudaGraphAddNode(&n, g.graph, nullptr, nullptr, 0, &p);
      Graph body;
      body.graph = p.conditional.phGraph_out[0];
      body.then(note, list, 45);
    }
    if (k == 10) {
      cudaMemsetParams p{};
      p.dst = list + 1, p.value = 5, p.elementSize = 4, p.width = p.height = 1;
      added = cudaGraphAddMemsetNode(&n, g.graph, nullptr, 0, &p);
    }
    cudaGraphExec_t x = nullptr;
    cudaGraphInstantiateParams p{};
    p.flags = DEVICE | cudaGraphInstantiateFlagUpload, p.uploadStream = stream;
    const int made = cudaGraphInstantiateWithParams(&x, g.graph, &p);
    cudaStreamSynchronize(stream);
    printf("%s: %d, %d with result %d, names the node: %d\n", names[k], added, made, int(p.result_out), n && p.errNode_out == n);
    if (!made) run("  as a tail", parent(x, TAIL));
  }
}

int main(int count, char** given) {
  cudaMalloc(&list, ENTRIES * sizeof *list);
  cudaMallocManaged(&answers, sizeof *answers);
  cudaMallocManaged(&left, sizeof *left);
  cudaStreamCreate(&stream);
  if (count > 1) {  // no graph runs this kernel
    cudaMemset(list, 0, ENTRIES * sizeof *list);
    memset(answers, -1, sizeof *answers);
    start<<<1, 1, 0, stream>>>(list, 1, line({50}), TAIL, answers, 1);
    printf("%d", int(cudaGetLastError()));
    printf(" %d, %d\n", int(cudaStreamSynchronize(stream)), answers->first[0]);
    return 0;
  }
  order();
  itself();
  refused();
  many();
  nodes();
}
