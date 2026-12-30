// SPDX-License-Identifier: Apache-2.0
// What the two programs print: results, attributes of nodes, edges
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstring>
#include "kernels.h"

inline int* o;
inline cudaStream_t s;
inline void start() { cudaMalloc(&o, 800), cudaMemset(o, 0, 800), cudaStreamCreate(&s); }
inline void show(int blocks) {  // the words of the blocks, then the numbers of the kernels, sorted if they have no order
  int h[200];
  cudaMemcpy(h, o, sizeof h, cudaMemcpyDeviceToHost);
  for (int i = 0; i < blocks; i++) printf(" %d", h[i]);
  if (h[199]) printf(" ran");
  std::sort(h + 180, h + 180 + h[199]);
  for (int i = 0; i < h[199]; i++) printf(" %d", h[180 + i]);
  printf("\n");
  cudaMemset(o, 0, sizeof h);
}

using Value = cudaLaunchAttributeValue;
inline Value words(int a = 0, int b = 0, int c = 0) {
  Value v;
  memset(&v, 0, sizeof v);
  const int w[] = {a, b, c};
  memcpy(&v, w, sizeof w);
  return v;
}
inline cudaLaunchAttribute with(int id, Value v) {
  cudaLaunchAttribute a;
  memset(&a, 0, sizeof a);
  a.id = cudaLaunchAttributeID(id), a.val = v;
  return a;
}
inline cudaLaunchAttribute cluster(int x, int y = 1, int z = 1) { return with(cudaLaunchAttributeClusterDimension, words(x, y, z)); }
inline cudaLaunchAttribute event(int id, cudaEvent_t e) {
  Value v = words();
  if (id == cudaLaunchAttributeProgrammaticEvent) v.programmaticEvent.event = e;
  else v.launchCompletionEvent.event = e;
  return with(id, v);
}
// A launch with attributes
template <int N, class... P, class... A>
int ex(cudaLaunchAttribute (&at)[N], void (*f)(P...), dim3 grid, dim3 block, A... a) {
  cudaLaunchConfig_t c{};
  c.gridDim = grid, c.blockDim = block, c.stream = s, c.attrs = at, c.numAttrs = N;
  return cudaLaunchKernelEx(&c, f, a...);
}
// Its two results, the last error, and what the blocks wrote
inline void said(const char* what, int r, int blocks) {
  const int q = cudaStreamSynchronize(s);
  printf("%s: %d %d last %d", what, r, q, int(cudaGetLastError()));
  show(blocks);
}
template <class... P, class... A>
cudaGraphNode_t add(cudaGraph_t g, void (*f)(P...), dim3 grid, dim3 block, A... a) {
  void* args[] = {&a...};
  cudaKernelNodeParams p{};
  p.func = (void*)f, p.gridDim = grid, p.blockDim = block, p.kernelParams = args;
  cudaGraphNode_t n = nullptr;
  if (const int r = cudaGraphAddKernelNode(&n, g, nullptr, 0, &p)) printf("[added %d]", r);
  return n;
}
inline int set(cudaGraphNode_t n, int id, Value v) { return cudaGraphKernelNodeSetAttribute(n, cudaKernelNodeAttrID(id), &v); }
inline void get(cudaGraphNode_t n, int id) {
  Value v = words();
  printf(" %d=%d", id, int(cudaGraphKernelNodeGetAttribute(n, cudaKernelNodeAttrID(id), &v)));
  int w[8], last = 8;
  memcpy(w, &v, sizeof w);
  while (last && !w[last - 1]) last--;
  if (id == cudaLaunchAttributeDeviceUpdatableKernelNode) last = w[0] ? 1 : 0;  // then a handle
  for (int i = 0; i < last; i++) printf(i ? ",%x" : "(%x", w[i]);
  printf(last ? ")" : "");
}
inline void graph(const char* what, cudaGraph_t g) {
  size_t n = 0, e = 0;
  cudaGraphGetNodes(g, nullptr, &n), cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &e);
  cudaGraphNode_t nodes[8], a[16], b[16];
  cudaGraphEdgeData d[16];
  memset(d, 0, sizeof d);
  cudaGraphGetNodes(g, nodes, &n), cudaGraphGetEdges(g, a, b, d, &e);
  printf("%s: %zu nodes", what, n);
  for (size_t i = 0; i < e; i++) printf(", %d-%d(%d %d %d)", int(std::find(nodes, nodes + n, a[i]) - nodes), int(std::find(nodes, nodes + n, b[i]) - nodes), d[i].from_port, d[i].to_port, d[i].type);
  printf("\n");
  for (size_t i = 0; i < n; i++) {
    cudaGraphNodeType t;
    cudaGraphNodeGetType(nodes[i], &t);
    if (t != cudaGraphNodeTypeKernel) continue;
    printf(" node %zu:", i);
    for (int id : {2, 4, 5, 8, 9, 10, 13, 14}) get(nodes[i], id);
    printf("\n");
  }
}
// Instantiates a graph and runs it
inline void run(const char* what, cudaGraph_t g, int blocks) {
  cudaGraphExec_t x = nullptr;
  cudaGraphInstantiateParams p{};
  const int r = cudaGraphInstantiateWithParams(&x, g, &p);
  printf("%s: %d %d", what, r, int(p.result_out));
  if (!r) printf(" run %d", int(cudaGraphLaunch(x, s))), printf(" %d", int(cudaStreamSynchronize(s))), cudaGraphExecDestroy(x);
  show(blocks);
}
inline void record() { cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal); }
inline cudaGraph_t recorded(const char* what, int r) {
  cudaGraph_t g = nullptr;
  const int e = cudaStreamEndCapture(s, &g);
  printf("%s: %d end %d\n", what, r, e);
  cudaGetLastError();
  return e ? nullptr : g;
}
