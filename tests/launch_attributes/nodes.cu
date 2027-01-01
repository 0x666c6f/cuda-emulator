// SPDX-License-Identifier: Apache-2.0
// The attributes of kernel nodes: set, recorded and changed. With an argument it changes the clusters of an executable graph
#include "host.h"

static void CUDART_CB nothing(void*) {}
static cudaGraph_t make() {
  cudaGraph_t g;
  cudaGraphCreate(&g, 0);
  return g;
}

int main(int argc, char**) {
  start();
  char what[64];
  cudaGraph_t g = make();
  cudaGraphNode_t n = add(g, see, 8, 32, o);
  if (argc > 1) {
    cudaGraphExec_t x;
    cudaGraphExecUpdateResultInfo i{};
    cudaGraphInstantiate(&x, g, 0);
    set(n, 4, words(2, 1, 1));
    printf("other clusters: %d %d\n", int(cudaGraphExecUpdate(x, g, &i)), int(i.result));
    return 0;
  }
  for (int id = 0; id <= 19; id++) {  // which bytes it writes
    unsigned char b[sizeof(Value)];
    memset(b, 0xAB, sizeof b);
    printf("get %d: %d", id, int(cudaGraphKernelNodeGetAttribute(n, cudaKernelNodeAttrID(id), reinterpret_cast<Value*>(b))));
    for (int i = 0; i < 32; i++)
      if (b[i] != 0xAB) printf(" %d:%x", i, b[i]);
    printf("\n");
  }
  for (int id = 0; id <= 19; id++)
    for (int v : {-3, -1, 0, 1, 2, 100, 101}) {
      if (id == 1 || id == 7 || id == 12 || id == 13) continue;
      cudaGraphNode_t m = add(make(), see, 8, 32, o);
      printf("set %d to %d: %d,", id, v, set(m, id, id == 4 || id == 11 ? words(v, 1, 1) : words(v)));
      get(m, id);
      printf("\n");
    }
  const int shapes[][3] = {{1, 1, 1}, {2, 1, 1}, {8, 1, 1}, {3, 1, 1}, {16, 1, 1}, {0, 0, 0}, {2, 2, 1}, {0, 1, 1}};
  for (auto& c : shapes) {
    g = make();
    n = add(g, see, dim3(8, 2), 32, o);
    printf("clusters of %d %d: %d\n", c[0], c[1], set(n, 4, words(c[0], c[1], c[2])));
    run(" graph", g, 16);
  }
  g = make();
  n = add(g, meet, 6, 32, o);
  run("not cooperative", g, 6);
  printf("set %d\n", set(n, 2, words(1)));
  run("cooperative", g, 6);
  n = add(make(), only, 5000, 32, o);
  printf("too many blocks %d\n", set(n, 2, words(1)));

  g = make();  // declared
  n = add(g, fixed, 6, 32, o);
  get(n, 4), printf("\n");
  run("declared", g, 6);
  for (int v : {1, 2, 3}) printf("declared, set %d: %d\n", v, set(n, 4, words(v, 1, 1)));
  run("declared", g, 6);
  add(make(), fixed, 5, 32, o), printf("\n");

  /* recorded */
  cudaLaunchAttribute a[] = {cluster(4), with(cudaLaunchAttributePriority, words(-1))};
  void* args[] = {&o};
  record();
  int r = ex(a, see, 8, 32, o);
  r = r * 1000 + cudaLaunchCooperativeKernel(meet, 6, 32, args, 0, s);
  fixed<<<4, 32, 0, s>>>(o + 100);
  g = recorded("three launches", r);
  graph("three", g), run("three", g, 8);
  cudaStream_t old = s;
  cudaStreamCreateWithPriority(&s, 0, -2);
  record();
  note<<<1, 1, 0, s>>>(o, 1);
  graph("priority of the stream", recorded("a stream with a priority", 0));
  s = old;
  for (int id = 0; id <= 19; id++) {
    if (id == 7 || id == 12) continue;
    cudaLaunchAttribute one[] = {id == 11 ? with(11, words(1, 1, 1)) : with(id, words())};
    record();
    sprintf(what, "recorded with %d", id);
    recorded(what, ex(one, note, 1, 1, o, 1));
  }
  record();
  recorded("too many blocks", cudaLaunchCooperativeKernel(only, 5000, 32, args, 0, s));
  cudaLaunchAttribute three[] = {cluster(3)};
  record();
  recorded("clusters that do not fit", ex(three, see, 8, 32, o));
  cudaLaunchAttribute node[] = {with(13, words(1))};
  record();
  r = ex(node, note, 1, 1, o, 1);
  g = recorded("a node for kernels", r);
  printf("handle %d\n", node[0].val.deviceUpdatableKernelNode.devNode != nullptr), graph("a node for kernels", g);
  record();
  recorded("with a handle before", ex(node, note, 1, 1, o, 1));

  /* edges */
  cudaLaunchAttribute serial[] = {with(6, words(1))}, not_serial[] = {with(6, words(0))};
  record();
  cudaMemsetAsync(o, 0, 720, s);
  r = ex(serial, early, 1, 1, o, 1);
  r = r * 1000 + ex(serial, late, 1, 1, o, 2);
  r = r * 1000 + ex(not_serial, note, 1, 1, o, 3);
  g = recorded("programmatic", r);
  graph("programmatic", g), run("programmatic", g, 0);
  for (int id : {7, 12}) {
    cudaEvent_t e, behind;
    cudaStream_t other;
    cudaEventCreateWithFlags(&e, cudaEventDisableTiming), cudaEventCreate(&behind), cudaStreamCreate(&other);
    cudaLaunchAttribute with_event[] = {event(id, e)};
    record();
    r = ex(with_event, early, 1, 1, o, 1);
    r = r * 1000 + cudaStreamWaitEvent(other, e, 0);
    late<<<1, 1, 0, other>>>(o, 2);
    cudaEventRecord(behind, other), cudaStreamWaitEvent(s, behind, 0);
    note<<<1, 1, 0, s>>>(o, 3);
    g = recorded("an event", r);
    graph("an event", g), run("an event", g, 0);
  }
  for (int from : {0, 1, 2})  // a kernel, an empty node, a function of the host
    for (int to : {0, 1})
      for (int port = 0; port < 4; port++)
        for (int in = 0; in < 2; in++)
          for (int type = 0; type < 3; type++) {
            cudaHostNodeParams host{nothing, nullptr};
            cudaGraphNode_t x, y;
            g = make();
            if (from == 0) x = add(g, note, 1, 1, o, 1);
            else if (from == 1) cudaGraphAddEmptyNode(&x, g, nullptr, 0);
            else cudaGraphAddHostNode(&x, g, nullptr, 0, &host);
            if (to == 0) y = add(g, note, 1, 1, o, 1);
            else cudaGraphAddEmptyNode(&y, g, nullptr, 0);
            cudaGraphEdgeData d{};
            d.from_port = port, d.to_port = in, d.type = type;
            cudaGraphNodeParams p{};
            int one = 1;
            void* both[] = {&o, &one};
            p.type = to ? cudaGraphNodeTypeEmpty : cudaGraphNodeTypeKernel;
            if (!to) p.kernel.func = (void*)note, p.kernel.gridDim = 1, p.kernel.blockDim = 1, p.kernel.kernelParams = both;
            const int e = cudaGraphAddDependencies(g, &x, &y, &d, 1), added = cudaGraphAddNode(&y, g, &x, &d, 1, &p);
            size_t count = 0;
            cudaGraphGetNodes(g, nullptr, &count);
            if (!e || !added) printf("edge %d-%d (%d %d %d): %d, new node %d, %zu nodes\n", from, to, port, in, type, e, added, count);
          }

  g = make();  // a list without a place for one node or edge
  for (int nodes : {0, 1, 2}) {
    if (nodes) n = add(g, note, 1, 1, o, 1);
    for (size_t room : {0, 1, 3}) {
      cudaGraphNode_t x[4], y[4];
      cudaGraphEdgeData d[4];
      size_t c = room;
      printf("%d nodes, room for %zu: %d", nodes, room, int(cudaGraphGetNodes(g, x, &c))), printf(" %zu", c), c = room;
      printf(", roots %d", int(cudaGraphGetRootNodes(g, x, &c))), printf(" %zu", c), c = room;
      printf(", edges %d", int(cudaGraphGetEdges(g, x, y, d, &c))), printf(" %zu", c), c = room;
      if (nodes) printf(", before %d", int(cudaGraphNodeGetDependencies(n, x, d, &c))), printf(" %zu", c), c = room;
      if (nodes) printf(", behind %d", int(cudaGraphNodeGetDependentNodes(n, x, d, &c))), printf(" %zu", c);
      printf("\n");
    }
  }

  /* changes */
  g = make();
  n = add(g, see, 8, 32, o);
  cudaGraphNode_t m = add(g, note, 1, 1, o, 5);
  set(n, 4, words(2, 1, 1));
  cudaGraphExec_t x;
  cudaGraphInstantiate(&x, g, 0);
  auto go = [&](const char* w, int first) { printf("%s: %d run %d", w, first, int(cudaGraphLaunch(x, s))), printf(" %d", int(cudaStreamSynchronize(s))), show(8); };
  cudaKernelNodeParams p{};
  p.func = (void*)see, p.gridDim = 4, p.blockDim = 32, p.kernelParams = args;
  go("other grid", cudaGraphExecKernelNodeSetParams(x, n, &p));
  p.gridDim = 3;
  go("grid of 3", cudaGraphExecKernelNodeSetParams(x, n, &p));
  printf("grid of 3 for the node: %d\n", int(cudaGraphKernelNodeSetParams(n, &p)));
  for (int id : {8, 14, 5, 2}) {
    cudaGraphExecUpdateResultInfo i{};
    const int before = set(n, id, words(id == 8 ? -1 : 1)), u = cudaGraphExecUpdate(x, g, &i);
    printf("update %d: %d, %d %d %d\n", id, before, u, int(i.result), i.errorNode == n);
  }
  go("after the updates", 0);
  cudaGraph_t copy;
  cudaGraphClone(&copy, g), graph("clone", copy);
  printf("attributes to a grid of 9: %d", int(cudaGraphKernelNodeCopyAttributes(add(g, see, 9, 32, o), n)));
  printf(" to another kernel %d", int(cudaGraphKernelNodeCopyAttributes(add(g, see, 16, 32, o), n)));
  printf(" from it %d\n", int(cudaGraphKernelNodeCopyAttributes(n, m)));
  graph("copied", g);
}
