// SPDX-License-Identifier: Apache-2.0
// Launches with attributes, cooperative ones, and kernels that declare their clusters
#include "host.h"

int main() {
  start();
  char what[64];
  meet<<<6, 32, 0, s>>>(o);  // first: on a GB10 all launches of a program say behind a cooperative one that they are cooperative too
  said("plain", 0, 6);
  for (int id = 0; id <= 19; id++)  // each value that is a number
    for (int v : {-3, -1, 0, 1, 2, 4, 100, 101}) {
      if (id == 1 || id == 4 || id == 7 || id == 11 || id == 12 || id == 13) continue;
      cudaLaunchAttribute a[] = {with(id, words(v))};
      sprintf(what, "%d with %d", id, v);
      said(what, ex(a, note, 1, 1, o, 5), 0);
    }
  for (int id : {4, 11})
    for (int v : {1, 2, 3, 8, 12, 16, 0}) {
      cudaLaunchAttribute a[] = {with(id, words(v, 1, 1))};
      sprintf(what, "%d of %d", id, v);
      said(what, ex(a, see, 24, 32, o), 24);
    }
  for (int id : {4, 11}) {
    cudaLaunchAttribute a[] = {with(id, words())};
    sprintf(what, "%d of nothing", id);
    said(what, ex(a, see, 4, 32, o), 4);
  }
  cudaLaunchAttribute twice[] = {cluster(2), cluster(3)};
  said("two dimensions", ex(twice, see, 6, 32, o), 6);
  const int shapes[][6] = {{2, 1, 1, 4, 1, 1}, {2, 1, 1, 2, 1, 1}, {4, 1, 1, 2, 1, 1}, {2, 1, 1, 3, 1, 1}, {2, 1, 1, 12, 1, 1}, {2, 1, 1, 4, 1, 2}, {2, 1, 1, 0, 1, 1}, {2, 1, 1, 0, 0, 0}, {2, 1, 1, 4, 2, 1}, {3, 1, 1, 4, 1, 1}};
  for (auto& c : shapes) {  // a dimension and the one that is preferred to it, at once and recorded
    cudaLaunchAttribute a[] = {cluster(c[0], c[1], c[2]), with(11, words(c[3], c[4], c[5]))};
    sprintf(what, "%d,%d,%d and %d,%d,%d", c[0], c[1], c[2], c[3], c[4], c[5]);
    said(what, ex(a, see, 24, 32, o), 24);
    record();
    if (cudaGraph_t g = recorded(what, ex(a, see, 24, 32, o))) graph(what, g), run(what, g, 24), cudaGetLastError();
  }
  cudaLaunchAttribute larger[] = {with(11, words(4, 1, 1))};
  said("declared and preferred", ex(larger, fixed, 8, 32, o), 8);
  cudaFuncSetAttribute(see, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchAttribute twelve[] = {cluster(12)};
  said("12 allowed", ex(twelve, see, 24, 32, o), 24);
  for (int by : {49152, 49153}) {
    cudaLaunchAttribute a[] = {with(cudaLaunchAttributeCooperative, words(1))}, c[] = {cluster(1)};
    cudaLaunchConfig_t l{};
    l.gridDim = 1, l.blockDim = 1, l.dynamicSmemBytes = by, l.stream = s, l.numAttrs = 1;
    l.attrs = a;
    sprintf(what, "cooperative with %d bytes", by);
    said(what, cudaLaunchKernelEx(&l, note, o, 5), 0);
    l.attrs = c;
    sprintf(what, "cluster with %d bytes", by);
    said(what, cudaLaunchKernelEx(&l, note, o, 5), 0);
  }

  void* args[] = {&o};
  said("cooperative", cudaLaunchCooperativeKernel(meet, 6, 32, args, 0, s), 6);
  said("too many blocks", cudaLaunchCooperativeKernel(only, 1153, 32, args, 0, s), 0);
  said("larger blocks", cudaLaunchCooperativeKernel(only, 97, 1024, args, 0, s), 0);
  said("empty", cudaLaunchCooperativeKernel(only, dim3(0, 1, 1), 32, args, 0, s), 0);
  said("a block of 2000", cudaLaunchCooperativeKernel(only, 1, 2000, args, 0, s), 0);
  said("no kernel", cudaLaunchCooperativeKernel((void (*)(int*))nullptr, 1, 32, args, 0, s), 0);
  long long* n;
  cudaMalloc(&n, 104);
  void* place[] = {&n};
  said("numbers", cudaLaunchCooperativeKernel(numbers, dim3(2, 3, 2), dim3(4, 2, 2), place, 0, s), 0);
  long long h[13];
  cudaMemcpy(h, n, sizeof h, cudaMemcpyDeviceToHost);
  for (long long v : h) printf(" %lld", v);
  printf("\n");

  fixed<<<6, 32, 0, s>>>(o);
  said("declared", 0, 6);
  fixed<<<5, 32, 0, s>>>(o);
  said("declared, 5 blocks", 0, 6);
  for (int v : {1, 2, 3}) {
    cudaLaunchAttribute a[] = {cluster(v)};
    sprintf(what, "declared and %d", v);
    said(what, ex(a, fixed, 6, 32, o), 6);
  }

  for (int id : {7, 12})
    for (unsigned flags : {unsigned(cudaEventDisableTiming), 0u}) {
      cudaEvent_t e;
      cudaEventCreateWithFlags(&e, flags);
      cudaLaunchAttribute a[] = {event(id, e)};
      sprintf(what, "event %d flags %u", id, flags);
      said(what, ex(a, note, 1, 1, o, 3), 0);
      printf(" query %d\n", int(cudaEventQuery(e)));
    }
  for (int id : {7, 12}) {
    cudaLaunchAttribute a[] = {event(id, nullptr)};
    said("no event", ex(a, note, 1, 1, o, 3), 0);
  }
  for (int v : {0, 1}) {
    cudaLaunchAttribute a[] = {with(13, words(v))};
    said("a node that is none", ex(a, note, 1, 1, o, 3), 0);
  }
  cudaLaunchAttribute window[] = {with(1, words())};
  said("window", ex(window, note, 1, 1, o, 3), 0);
}
