// SPDX-License-Identifier: Apache-2.0
// The host of the program, for nvcc behind the kernels, and for stubs.cpp in place of it
#include <cstdint>
#include <cstdio>
#include <vector>

#include <cuda_profiler_api.h>

static int line(cudaError_t e, int at) {
  if (e) printf("line %d: %s\n", at, cudaGetErrorName(e)), exit(1);
  return 0;
}
#define DO(x) line(x, __LINE__)
template <class T>
struct Memory {
  T* at = nullptr;
  size_t n;
  explicit Memory(size_t count) : n(count) { DO(cudaMalloc(&at, n * sizeof(T))), DO(cudaMemset(at, 0, n * sizeof(T))); }
  std::vector<T> read() const {
    std::vector<T> v(n);
    DO(cudaMemcpy(v.data(), at, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
  void show(const char* name) const {
    const auto v = read();
    uint64_t d = 1469598103934665603ull;
    for (size_t i = 0; i < n * sizeof(T); i++) d = (d ^ reinterpret_cast<const unsigned char*>(v.data())[i]) * 1099511628211ull;
    printf("%s %016llx\n", name, (unsigned long long)d);
  }
};
static void error(const char* what) { printf("%s: %s\n", what, cudaGetErrorName(cudaGetLastError())); }

template <class F>
static void questions(const char* name, F* kernel) {
  const void* const f = reinterpret_cast<const void*>(kernel);
  cudaFuncAttributes a{};
  DO(cudaFuncGetAttributes(&a, f));
  printf("%s: %zu shared, %d threads, at most %d more\n", name, a.sharedSizeBytes, a.maxThreadsPerBlock, a.maxDynamicSharedSizeBytes);
  for (int threads : {32, 256, 1024})
    for (size_t bytes : {size_t(0), size_t(4096), size_t(40000), size_t(49152)}) {
      int blocks = -1;
      const cudaError_t e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, f, threads, bytes);
      printf(" %d", e ? -int(e) : blocks);
    }
  printf("\n");
}

int main() {
  const int n = 1000;
  Memory<float> out(n);
  Memory<int> whole(n);
  RUN(mix<float>, 8, 128)(out.at, n, 1.7f), error("float");
  out.show("mix<float>");
  const int numbers[4] = {5, 6, 7, 8};
  DO(cudaMemcpyToSymbol(seen, numbers, sizeof numbers));
  RUN(mix<int>, dim3(4, 2), dim3(16, 8), 0, cudaStreamPerThread)(whole.at, n, 0.3f), error("int");
  DO(cudaDeviceSynchronize());
  whole.show("mix<int>");
  Pair p{3, 41.9};
  RUN(tell, 2, 64)(whole.at, p), error("tell");
  DO(cudaDeviceSynchronize());
  total++;
  printf("total %d\n", total);
  int back[4];
  DO(cudaMemcpyFromSymbol(back, seen, sizeof back));
  printf("seen %d %d %d %d\n", back[0], back[1], back[2], back[3]);
  void* place = nullptr;
  size_t size = 0;
  DO(cudaGetSymbolAddress(&place, weights)), DO(cudaGetSymbolSize(&size, weights));
  float w[2];
  DO(cudaMemcpy(w, place, size, cudaMemcpyDeviceToHost));
  printf("weights %g %g, %zu bytes\n", w[0], w[1], size);
  printf("too many bytes: %s, %s, %s\n", cudaGetErrorName(cudaMemcpyToSymbol(seen, numbers, 20)), cudaGetErrorName(cudaMemcpyToSymbol(seen, numbers, 8, 12)), cudaGetErrorName(cudaMemcpyFromSymbol(back, seen, 17)));
  static int no_symbol[4];
  printf("no symbol: %s, %s, %s\n", cudaGetErrorName(cudaMemcpyToSymbol(no_symbol, numbers, 16)), cudaGetErrorName(cudaGetSymbolAddress(&place, no_symbol)), cudaGetErrorName(cudaGetSymbolSize(&size, no_symbol)));
  const int more = 100;
  const cudaError_t written = cudaMemcpyToSymbol(total, &more, 4), measured = cudaGetSymbolSize(&size, total);
  printf("managed: %s, %s, %zu bytes\n", cudaGetErrorName(written), cudaGetErrorName(measured), size);
  DO(cudaDeviceSynchronize());
  printf("total %d\n", total);
  RUN(mix<float>, 8, 128)(out.at, n, 1.7f);
  out.show("mix<float> again"), whole.show("tell");

  // Shared memory of the kernel's own and of the launch
  RUN(rooms, 3, 256, 1024)(whole.at), error("rooms");
  whole.show("rooms");
  RUN(rooms, 3, 256, 45056)(whole.at), error("rooms, 45056 more");
  RUN(rooms, 3, 256, 45060)(whole.at), error("rooms, 45060 more");
  RUN(rooms, 3, 256, 49152)(whole.at), error("rooms, 49152 more");
  RUN(rooms, 3, 256, 49156)(whole.at), error("rooms, 49156 more");
  questions("mix", mix<float>), questions("rooms", rooms), questions("large", large);
  DO(cudaFuncSetAttribute(reinterpret_cast<const void*>(rooms), cudaFuncAttributeMaxDynamicSharedMemorySize, 60000));
  RUN(rooms, 3, 256, 60000)(whole.at), error("rooms, 60000 more");
  RUN(rooms, 3, 256, 60004)(whole.at), error("rooms, 60004 more");
  questions("rooms", rooms);
  RUN(large, 1, 32)(whole.at), error("large");
  RUN(large, 1, 32, 20000)(whole.at), error("large, 20000 more");

  // Launches that CUDA refuses
  RUN(rooms, 0, 32)(whole.at), error("no blocks");
  RUN(rooms, 1, 1025)(whole.at), error("1025 threads");
  RUN(rooms, dim3(1, 70000), 32)(whole.at), error("70000 blocks in y");

  // All blocks at once, clusters, and a graph
  {
    int* const at = whole.at;
    int* const to = whole.at + 100;
    void* a[] = {const_cast<int**>(&at), const_cast<int**>(&to)};
    printf("cooperative: %s\n", cudaGetErrorName(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(meet), 40, 32, a, 0, nullptr)));
    whole.show("meet");
    printf("cooperative, 2000 blocks: %s\n", cudaGetErrorName(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(meet), 2000, 32, a, 0, nullptr)));
    for (unsigned blocks : {4u, 8u, 12u, 5u}) {
      cudaLaunchAttribute with{};
      with.id = cudaLaunchAttributeClusterDimension, with.val.clusterDim.x = blocks, with.val.clusterDim.y = with.val.clusterDim.z = 1;
      cudaLaunchConfig_t config{};
      config.gridDim = 24, config.blockDim = 32, config.attrs = &with, config.numAttrs = 1;
      printf("clusters of %u: %s\n", blocks, cudaGetErrorName(cudaLaunchKernelExC(&config, reinterpret_cast<const void*>(ranks), a)));
      whole.show("ranks");
    }
    cudaGetLastError();
    cudaGraph_t graph, recorded;
    cudaGraphNode_t node;
    cudaGraphExec_t ready;
    DO(cudaGraphCreate(&graph, 0));
    cudaKernelNodeParams k{};
    k.func = reinterpret_cast<void*>(rooms), k.gridDim = 3, k.blockDim = 128, k.sharedMemBytes = 512, k.kernelParams = a;
    DO(cudaGraphAddKernelNode(&node, graph, nullptr, 0, &k));
    DO(cudaGraphInstantiate(&ready, graph)), DO(cudaGraphLaunch(ready, nullptr)), DO(cudaDeviceSynchronize());
    whole.show("node");
    cudaStream_t stream;
    DO(cudaStreamCreate(&stream)), DO(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    RUN(mix<int>, 8, 128, 0, stream)(whole.at, n, 2.5f);
    RUN(tell, 1, 32, 0, stream)(whole.at + 5, p);
    DO(cudaStreamEndCapture(stream, &recorded));
    size_t nodes = 0;
    DO(cudaGraphGetNodes(recorded, nullptr, &nodes));
    printf("%zu nodes, total %d\n", nodes, total);
    DO(cudaGraphInstantiate(&ready, recorded)), DO(cudaGraphLaunch(ready, stream)), DO(cudaStreamSynchronize(stream));
    whole.show("recorded");
    printf("total %d\n", total);
  }
  int x;
  printf("a function of the host: %s\n", cudaGetErrorName(cudaLaunchKernel(reinterpret_cast<const void*>(&line), 1, 1, nullptr, 0, nullptr)));
  printf("attributes of one: %s\n", cudaGetErrorName(cudaFuncSetAttribute(reinterpret_cast<const void*>(&line), cudaFuncAttributeMaxDynamicSharedMemorySize, 5)));
  printf("processors %d, %s\n", (cudaDeviceGetAttribute(&x, cudaDevAttrMultiProcessorCount, 0), x), cudaGetErrorName(cudaPeekAtLastError()));
  printf("profiler: %s, %s\n", cudaGetErrorName(cudaProfilerStart()), cudaGetErrorName(cudaProfilerStop()));
  printf("done\n");
}
