// SPDX-License-Identifier: Apache-2.0
// Launches the kernels of module.cu through the driver's functions and prints what they do. The same source for the driver of a GB10, with the module that ptxas made, and for the emulator, with
// the text that nvcc made
#include <cuda.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static CUresult must(CUresult r, int line) {
  const char* text = "";
  if (r) cuGetErrorString(r, &text), printf("line %d: %d %s\n", line, r, text), exit(1);
  return r;
}
#define DO(x) must(x, __LINE__)
static CUmodule module;
static CUfunction kernel(const char* name) {
  CUfunction f;
  DO(cuModuleGetFunction(&f, module, name));
  return f;
}
template <class T>
struct Memory {
  CUdeviceptr at = 0;
  size_t n;
  explicit Memory(size_t count, unsigned char fill = 0) : n(count) { DO(cuMemAlloc(&at, n * sizeof(T))), DO(cuMemsetD8(at, fill, n * sizeof(T))); }
  Memory(const std::vector<T>& v) : Memory(v.size()) { DO(cuMemcpyHtoD(at, v.data(), n * sizeof(T))); }
  std::vector<T> read() const {
    std::vector<T> v(n);
    DO(cuCtxSynchronize());
    DO(cuMemcpyDtoH(v.data(), at, n * sizeof(T)));
    return v;
  }
};
static uint64_t digest(const void* p, size_t n) {
  uint64_t d = 1469598103934665603ull;
  for (size_t i = 0; i < n; i++) d = (d ^ static_cast<const unsigned char*>(p)[i]) * 1099511628211ull;
  return d;
}
template <class T>
static void show(const char* name, const Memory<T>& m) {
  const auto v = m.read();
  printf("%s: %zu values, %016llx\n", name, v.size(), (unsigned long long)digest(v.data(), v.size() * sizeof(T)));
}
template <class... A>
static CUresult run(const char* name, unsigned blocks, unsigned threads, unsigned shared, A... a) {
  void* given[] = {&a...};
  return cuLaunchKernel(kernel(name), blocks, 1, 1, threads, 1, 1, shared, nullptr, given, nullptr);
}

int main(int, char** given) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  std::ifstream file(given[1], std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  CUdevice device;
  CUcontext context;
  DO(cuInit(0)), DO(cuDeviceGet(&device, 0)), DO(cuDevicePrimaryCtxRetain(&context, device)), DO(cuCtxSetCurrent(context));
  DO(cuModuleLoadData(&module, text.data()));

  const int n = 3000;
  std::vector<float> x(n);
  uint32_t seed = 1;
  for (int i = 0; i < n; i++) {
    if (i >= 2000) seed = seed * 1664525u + 1013904223u;
    x[i] = i < 2000 ? (i - 1000) * 0.013f : ldexpf(float(int(seed)), -20 - int(seed >> 27));
  }
  const Memory<float> in(x);
  {
    Memory<float> out(n);
    Memory<double> wide(n);
    DO(run("maths", 24, 128, 0, out.at, wide.at, in.at, n, 1.7f));
    show("maths, float", out), show("maths, double", wide);
    // The same arguments in one buffer
    struct { CUdeviceptr out, wide, in; int n; float a; } packed{out.at, wide.at, in.at, n, 1.7f};
    size_t size = sizeof packed;
    void* extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, &packed, CU_LAUNCH_PARAM_BUFFER_SIZE, &size, CU_LAUNCH_PARAM_END};
    DO(cuMemsetD8(out.at, 0, n * 4));
    DO(cuLaunchKernel(kernel("maths"), 24, 1, 1, 32, 2, 2, 0, nullptr, nullptr, extra));
    show("maths, arguments in a buffer", out);
  }
  {
    struct Mixed { char c; double d; short s[3]; struct { float x, y, z; } f; } m{};
    m.c = -3, m.d = 1.5, m.s[0] = 7, m.s[1] = -9, m.s[2] = 11, m.f = {0.1f, -0.2f, 5};
    Memory<Mixed> out(n);
    DO(run("structures", 30, 100, 0, out.at, m, n));
    show("structures", out);
  }
  {
    Memory<float> out(n);
    DO(run("methods", 24, 125, 0, out.at, n));
    show("methods", out);
  }
  {
    CUdeviceptr chosen, counted, reached;
    size_t bytes, more;
    DO(cuModuleGetGlobal(&chosen, &bytes, module, "chosen")), DO(cuModuleGetGlobal(&counted, &more, module, "counted"));
    DO(cuModuleGetGlobal(&reached, nullptr, module, "reached"));
    const int numbers[8] = {3, 1, 4, 1, 5, 9, 2, 6};
    DO(cuMemcpyHtoD(chosen, numbers, bytes));
    Memory<int> out(n), left(4);
    Memory<unsigned> bins(16);
    DO(run("together", 24, 128, 512, out.at, bins.at, n));
    DO(cuMemcpyDtoD(left.at, counted, more));
    printf("chosen %zu, counted %zu bytes\n", bytes, more);
    show("together", out), show("bins", bins);
    for (int v : left.read()) printf("counted %d\n", v);
    const long long* const host = reinterpret_cast<const long long*>(reached);  // a managed variable, so the host reads it
    printf("reached %lld %lld\n", host[0], host[1]);
    printf("too much shared memory: %d\n", run("together", 24, 128, 60000, out.at, bins.at, n));
    printf("too many threads: %d\n", run("together", 24, 1025, 512, out.at, bins.at, n));
  }
  {
    Memory<int> words(8 * 100), sums(256);
    DO(run("fewer", 1, 100, 0, words.at));
    show("fewer lanes", words);
    DO(run("halves", 1, 256, 0, sums.at));
    show("halves of a block", sums);
  }
  {
    std::vector<uint16_t> a(1024), b(1024);
    for (auto* v : {&a, &b})
      for (auto& h : *v) seed = seed * 1664525u + 1013904223u, h = uint16_t((seed >> 16 & 0x83FF) | (12 + (seed >> 12 & 3)) << 10);
    Memory<uint16_t> out(2048), p(a), q(b);
    DO(run("tiles", 2, 128, 0, out.at, p.at, q.at));
    show("tiles", out);
  }
  {
    // An array and a texture of the runtime: its handle is that of the driver
    const cudaChannelFormatDesc format{32, 0, 0, 0, cudaChannelFormatKindFloat};
    cudaArray_t array;
    cudaTextureObject_t t;
    if (cudaMallocArray(&array, &format, 4, 4) || cudaMemcpy2DToArray(array, 0, 0, x.data(), 16, 16, 4, cudaMemcpyHostToDevice)) return 1;
    cudaResourceDesc what{};
    what.resType = cudaResourceTypeArray, what.res.array.array = array;
    cudaTextureDesc how{};
    how.addressMode[0] = how.addressMode[1] = cudaAddressModeClamp, how.filterMode = cudaFilterModeLinear;
    if (cudaCreateTextureObject(&t, &what, &how, nullptr)) return 1;
    Memory<float> out(200);
    DO(run("image", 2, 128, 0, out.at, t, 200));
    show("image", out);
  }
  {
    Memory<unsigned> out(20, 0xFF), place(20), space(2);
    int rounds = 5;
    void *a[] = {&out.at, &place.at, &rounds}, *b[] = {&space.at};
    // Before the first cooperative launch: a GB10 lets later ones have the workspace of that one
    DO(cuLaunchKernel(kernel("whole_grid"), 20, 1, 1, 64, 1, 1, 0, nullptr, a, nullptr));
    printf("not cooperative: %u\n", out.read()[7]);
    for (unsigned blocks : {1u, 3u, 5000u}) {
      DO(cuLaunchKernel(kernel("workspace"), blocks, 1, 1, 32, 1, 1, 0, nullptr, b, nullptr));
      printf("workspace of %u blocks, not cooperative: %u %u\n", blocks, space.read()[0], space.read()[1]);
    }
    DO(cuLaunchCooperativeKernel(kernel("whole_grid"), 20, 1, 1, 64, 1, 1, 0, nullptr, a));
    show("all blocks at once", out);
    DO(cuLaunchCooperativeKernel(kernel("workspace"), 1, 1, 1, 32, 1, 1, 0, nullptr, b));
    printf("workspace %u %u\n", space.read()[0], space.read()[1]);
    DO(cuLaunchCooperativeKernel(kernel("workspace"), 7, 1, 1, 64, 1, 1, 0, nullptr, b));
    printf("workspace %u %u\n", space.read()[0], space.read()[1]);
    printf("too many blocks: %d\n", cuLaunchCooperativeKernel(kernel("whole_grid"), 5000, 1, 1, 1024, 1, 1, 0, nullptr, a));
  }
  for (unsigned size : {1u, 2u, 4u, 8u, 12u}) {
    Memory<unsigned> out(4 * 24);
    CUlaunchAttribute with{};
    with.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION, with.value.clusterDim.x = size, with.value.clusterDim.y = with.value.clusterDim.z = 1;
    CUlaunchConfig config{};
    config.gridDimX = 24, config.gridDimY = config.gridDimZ = 1, config.blockDimX = 32, config.blockDimY = config.blockDimZ = 1, config.attrs = &with, config.numAttrs = 1;
    void* a[] = {&out.at};
    printf("clusters of %u: %d\n", size, cuLaunchKernelEx(&config, kernel("clusters"), a, nullptr));
    show("clusters", out);
  }
  {
    Memory<unsigned> out(2);
    DO(run("times", 1, 32, 0, out.at));
    printf("times %u %u\n", out.read()[0], out.read()[1]);
    Memory<int> counts(5), sums(64);
    DO(run("says", 1, 32, 0, counts.at, 3));
    for (int v : counts.read()) printf("%d arguments\n", v);
    DO(run("heap", 1, 64, 0, sums.at, 7));
    show("heap", sums);
    std::vector<uint32_t> odd;
    for (uint32_t high : {0u, 0x3F800000u, 0x7F7FE000u, 0x7F800000u, 0x7FC00000u, 0x007FE000u, 0x80000000u, 0xFF800000u, 0xBF802000u})
      for (uint32_t low : {0u, 1u, 0xFFFu, 0x1000u, 0x1001u, 0x1FFFu}) odd.push_back(high | low);
    Memory<uint32_t> bits(odd), rounded(odd.size());
    DO(run("short_numbers", 1, 128, 0, rounded.at, bits.at, int(odd.size())));
    show("short numbers", rounded);
  }
  {
    const int size = 2000;
    Memory<int> counts(6), taken(2 * size);
    DO(run("places", 5, 200, 0, counts.at, taken.at, size));
    const auto n = counts.read(), v = taken.read();
    bool once = true;  // each place up to the count, and none behind it
    for (int i = 0; i < 2 * size; i++) once &= v[i] == (i % size < n[i / size]);
    printf("places %d %d, each taken once: %d, sums %d %d %d %d\n", n[0], n[1], once, n[2], n[3], n[4], n[5]);
  }
  DO(cuModuleUnload(module));
  printf("done\n");
}
