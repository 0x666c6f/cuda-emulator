// SPDX-License-Identifier: Apache-2.0
// Kernels that change the kernel nodes of a graph: arguments, grids, and whether a node runs.
// The kernel that changes stands before the node, where the same launch shows the change, or behind it, where the next one does.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>

struct Pack {
  char c;
  double d;
  short s;
};
enum Places { ID = 8, PACK = 16, LAST = 40, END = 44 };  // of the parameters of `show`

__global__ void show(int* list, int id, Pack p, int last) { list[atomicAdd(list, 1) + 1] = gridDim.y * 10000000 + gridDim.x * 1000000 + id * 1000 + p.c * 100 + int(p.d) * 10 + last; }

enum What { ONE, TWO, BYTE, OFF, ON, WIDE, SQUARE, ARRAY, PAST_END, FAR, NO_VALUE, NO_BYTES, NO_GRID, LARGE_GRID, NO_NODE, NO_FIELD, SECOND_WRONG, WHATS };
const char* const names[] = {"an argument", "two arguments", "one byte", "off", "on", "a grid of 3", "a grid of 2 by 2", "an array", "at the end", "far behind", "no value", "no bytes", "no grid", "a large grid", "no node", "no field", "the second is wrong"};

__global__ void change(cudaGraphDeviceNode_t n, int what, int* errors, int* list) {
  list[atomicAdd(list, 1) + 1] = -1;
  const int five = 5, nine = 9;
  const char two = 2;
  Pack p;
  p.c = 3, p.d = 4, p.s = 1;
  alignas(8) char room[3 * sizeof(cudaGraphKernelNodeUpdate)];  // the type has no constructor for a kernel
  memset(room, 0, sizeof room);
  cudaGraphKernelNodeUpdate* const u = reinterpret_cast<cudaGraphKernelNodeUpdate*>(room);
  u[0].node = u[1].node = u[2].node = n;
  u[0].field = cudaGraphKernelNodeFieldParam, u[0].updateData.param.pValue = &nine, u[0].updateData.param.offset = LAST, u[0].updateData.param.size = 4;
  u[1].field = cudaGraphKernelNodeFieldGridDim, u[1].updateData.gridDim = dim3(what == SECOND_WRONG ? 0 : 2, 1, 1);
  u[2].field = cudaGraphKernelNodeFieldEnabled, u[2].updateData.isEnabled = 1;
  switch (what) {
    case ONE: errors[0] = cudaGraphKernelNodeSetParam(n, ID, &five, 4); break;
    case TWO:
      errors[0] = cudaGraphKernelNodeSetParam(n, PACK, &p, sizeof p);
      errors[1] = cudaGraphKernelNodeSetParam(n, LAST, &nine, 4);
      break;
    case BYTE: errors[0] = cudaGraphKernelNodeSetParam(n, PACK, &two, 1); break;
    case OFF: errors[0] = cudaGraphKernelNodeSetEnabled(n, false); break;
    case ON: errors[0] = cudaGraphKernelNodeSetEnabled(n, true); break;
    case WIDE: errors[0] = cudaGraphKernelNodeSetGridDim(n, dim3(3, 1, 1)); break;
    case SQUARE: errors[0] = cudaGraphKernelNodeSetGridDim(n, dim3(2, 2, 1)); break;
    case ARRAY:
      errors[0] = cudaGraphKernelNodeUpdatesApply(u, 3);
      errors[1] = cudaGraphKernelNodeUpdatesApply(u, 0);
      break;
    case PAST_END: errors[0] = cudaGraphKernelNodeSetParam(n, END, &nine, 4); break;
    case FAR: errors[0] = cudaGraphKernelNodeSetParam(n, 4096, &nine, 4); break;
    case NO_VALUE: errors[0] = cudaGraphKernelNodeSetParam(n, LAST, nullptr, 4); break;
    case NO_BYTES: errors[0] = cudaGraphKernelNodeSetParam(n, LAST, &nine, 0); break;
    case NO_GRID: errors[0] = cudaGraphKernelNodeSetGridDim(n, dim3(0, 1, 1)); break;
    case LARGE_GRID: errors[0] = cudaGraphKernelNodeSetGridDim(n, dim3(1, 70000, 1)); break;
    case NO_NODE: errors[0] = cudaGraphKernelNodeSetParam(nullptr, LAST, &nine, 4); break;
    case NO_FIELD:
      u[0].field = cudaGraphKernelNodeField(7);
      errors[0] = cudaGraphKernelNodeUpdatesApply(u, 1);
      break;
    case SECOND_WRONG: errors[0] = cudaGraphKernelNodeUpdatesApply(u, 2); break;
  }
}

int *list, *errors;
cudaStream_t stream;

void run(const char* what, cudaGraphExec_t graph) {
  int h[64];
  cudaMemset(list, 0, sizeof h);
  errors[0] = errors[1] = -1;
  const int launched = cudaGraphLaunch(graph, stream), after = cudaStreamSynchronize(stream);
  cudaMemcpy(h, list, sizeof h, cudaMemcpyDeviceToHost);
  printf("%s: %d %d, updates %d %d, ran", what, launched, after, errors[0], errors[1]);
  for (int i = 1; i <= h[0]; i++) printf(" %d", h[i]);
  printf("\n");
}

struct Made {
  cudaGraph_t graph;
  cudaGraphNode_t shown, changes;
  cudaGraphDeviceNode_t device = nullptr;
  cudaGraphExec_t x = nullptr;
  Pack p{1, 2, 3};
  Made(int what, bool before, bool upload = true) {
    cudaGraphCreate(&graph, 0);
    int one = 1, seven = 7;
    void* of_show[] = {&list, &one, &p, &seven};
    cudaKernelNodeParams k{};
    k.func = (void*)show, k.gridDim = k.blockDim = dim3(1, 1, 1), k.kernelParams = of_show;
    int error = cudaGraphAddKernelNode(&shown, graph, nullptr, 0, &k);
    cudaKernelNodeAttrValue v;
    memset(&v, 0, sizeof v);
    v.deviceUpdatableKernelNode.deviceUpdatable = 1;
    error += cudaGraphKernelNodeSetAttribute(shown, cudaKernelNodeAttributeDeviceUpdatableKernelNode, &v);
    device = v.deviceUpdatableKernelNode.devNode;
    void* of_change[] = {&device, &what, &errors, &list};
    k.func = (void*)change, k.kernelParams = of_change;
    error += cudaGraphAddKernelNode(&changes, graph, before ? nullptr : &shown, before ? 0 : 1, &k);
    if (before) error += cudaGraphAddDependencies(graph, &changes, &shown, nullptr, 1);
    cudaGraphInstantiateParams i{};
    i.flags = upload ? cudaGraphInstantiateFlagUpload : 0, i.uploadStream = stream;
    error += cudaGraphInstantiateWithParams(&x, graph, &i);
    cudaStreamSynchronize(stream);
    if (error || !device) printf("not made\n");
  }
};

/* What the functions of the host say of such a node */
void host() {
  Made m(ONE, true);
  run("at first", m.x);
  cudaKernelNodeAttrValue v;
  memset(&v, 0, sizeof v);
  printf("get: %d", int(cudaGraphKernelNodeGetAttribute(m.shown, cudaKernelNodeAttributeDeviceUpdatableKernelNode, &v)));
  printf(", %d, the same %d\n", v.deviceUpdatableKernelNode.deviceUpdatable, v.deviceUpdatableKernelNode.devNode == m.device);
  cudaGraphExec_t y;
  printf("a second executable graph: %d\n", int(cudaGraphInstantiate(&y, m.graph, nullptr, nullptr, 0)));
  cudaGraphExecUpdateResultInfo info{};
  printf("update: %d", int(cudaGraphExecUpdate(m.x, m.graph, &info)));
  printf(", result %d\n", int(info.result));
  v.deviceUpdatableKernelNode.deviceUpdatable = 0;
  printf("take it back: %d\n", int(cudaGraphKernelNodeSetAttribute(m.shown, cudaKernelNodeAttributeDeviceUpdatableKernelNode, &v)));
  cudaGraph_t copy;
  printf("a copy: %d\n", int(cudaGraphClone(&copy, m.graph)));
  printf("the attributes to it: %d\n", int(cudaGraphKernelNodeCopyAttributes(m.shown, m.changes)));
  printf("the attributes from it: %d\n", int(cudaGraphKernelNodeCopyAttributes(m.changes, m.shown)));
  cudaKernelNodeParams k;
  printf("its parameters: %d", int(cudaGraphKernelNodeGetParams(m.shown, &k)));
  printf(", id %d\n", *static_cast<int*>(k.kernelParams[1]));
  int six = 6;
  void* arguments[] = {&list, &six, &m.p, &six};
  k.kernelParams = arguments;
  printf("new parameters: %d\n", int(cudaGraphExecKernelNodeSetParams(m.x, m.shown, &k)));
  run("with them", m.x);
  printf("upload: %d\n", int(cudaGraphUpload(m.x, stream)));
  run("behind it", m.x);
  printf("destroy: %d\n", int(cudaGraphDestroyNode(m.shown)));
}

int main() {
  cudaMalloc(&list, 4096);
  cudaMallocManaged(&errors, 64);
  cudaStreamCreate(&stream);
  for (int what = 0; what < WHATS; what++)
    for (bool before : {true, false}) {
      Made m(what, before);
      printf("%s, ", names[what]);
      run(before ? "before" : "behind", m.x);
      run("  again", m.x);
    }
  Made late(ONE, false, false);
  run("not uploaded", late.x);
  run("  again", late.x);
  Made outside(OFF, true);
  change<<<1, 1, 0, stream>>>(outside.device, ONE, errors, list);
  printf("a kernel in no graph: %d", int(cudaGetLastError()));
  printf(" %d, %d\n", int(cudaStreamSynchronize(stream)), errors[0]);
  Made shown(ON, true);
  change<<<1, 1, 0, stream>>>(shown.device, TWO, errors, list);
  cudaStreamSynchronize(stream);
  run("  its change", shown.x);
  host();
}
