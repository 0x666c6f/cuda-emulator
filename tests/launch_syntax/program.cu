// SPDX-License-Identifier: Apache-2.0
// Launches in the places and with the kernels that C++ allows, and what they do when the configuration is wrong. The same source for nvcc on a GB10 and for the emulator. README.md has the commands
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <vector>

struct Memory {  // 1,024 words that kernels write
  int* p;
  Memory() { cudaMalloc(&p, 4096); clear(); }
  ~Memory() { cudaFree(p); }
  void clear() { cudaMemset(p, 0xC3, 4096); }
  void print(const char* name) {
    const cudaError_t error = cudaGetLastError(); int v[1024]; cudaMemcpy(v, p, 4096, cudaMemcpyDeviceToHost); uint64_t h = 14695981039346656037u;
    for (size_t i = 0; i < sizeof v; i++) h = (h ^ ((unsigned char*)v)[i]) * 1099511628211u;
    printf("%s: %016llx, error %d\n", name, (unsigned long long)h, int(error)); clear();
  }
};
#define ME (blockIdx.x * blockDim.x + threadIdx.x)

__global__ void plain(int* out, int add, float scale) { out[ME] = int(threadIdx.x * scale) + add * int(blockIdx.x + 1); }
__global__ void changes(int* out, int n) { n += threadIdx.x; out += 512; out[ME] = n; }  // each thread's parameters are its own
template <class T> __global__ void of_type(T* out, T value, int n) { if (ME < n) out[ME] = T(value * T(ME)); }
template <int N, class T, class... More> __global__ void many(int* out, T first, More... more) { out[ME] = N + int(first) + (0 + ... + int(more)) + sizeof(T) * 100 + sizeof...(More) * 1000; }
__global__ void overloaded(int* out, int v) { out[ME] = v * 2; }
__global__ void overloaded(int* out, double v) { out[ME] = int(v * 100); }
__global__ void defaults(int* out, int a = 3, short b = 4);
__global__ void defaults(int* out, int a, short b) { out[ME] = a * 10 + b; }
__global__ void nothing() {}
struct alignas(16) Pack { double d; char c[5]; int* out; short s; };
__global__ void packed(Pack p, const Pack q) { p.out[ME] = int(p.d * 2) + p.c[4] + p.s + q.s; }
template <class F> __global__ void applied(int* out, F f) { out[ME] = f(ME); }
template <class T> struct Holder { using type = T; static constexpr int kSeven = 7; };
template <int N, class T> __global__ void held(T* out, T add) { out[ME] = add + N; }
extern "C" __global__ void of_c(int* out) { out[ME] = 77; }
extern "C" { static __global__ void of_c_too(int* out) { out[ME] = 78; } }
static __global__ void of_this_file(int* out) { out[ME] = 79; }
__global__ static void the_other_way(int* out) { out[ME] = 80; }
namespace outer::inner { __global__ void kernel(int* out, unsigned char wrapped) { out[ME] = wrapped; } }
__global__ void shapes(int* out) { if (!threadIdx.x) out[blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)] = blockDim.x + 100 * blockDim.y + 10000 * blockDim.z; }
__global__ void shared_sum(int* out) { extern __shared__ int s[]; const int t = threadIdx.x; s[t] = t * t + blockIdx.x; __syncthreads(); out[ME] = s[(t + 5) % blockDim.x]; }
struct Square { int k; __device__ int operator()(int i) const { return i * i + k; } };

#define LAUNCH(name, ...) name<<<2, 64>>>(__VA_ARGS__)
template <class T, class... A> void from_template(Memory& m, T* p, A... a) {
  of_type<<<4, 32>>>(p, T(3), 100);
  m.print("a kernel by its arguments, in a template");
  held<Holder<Holder<T>>::kSeven, typename Holder<T>::type><<<dim3(1), 32>>>(p, 5);
  m.print("a kernel by dependent names");
  many<sizeof(T), T>
    <<<
      2,  // blocks
      16
    >>>(m.p, a...);
  m.print("a pack of arguments, over several lines");
}
struct Object { int* p; int blocks; void (*pointer)(int*, int, float); int threads() const { return 32; } void go() { pointer<<<blocks, threads()>>>(p, 9, 1); (*this).pointer<<<1, 1>>>(p + 1000, 1, 1); } };
int calls = 0;
int counted(int v) { calls = calls * 10 + v; return v; }
int* counted(int* p, int v) { calls = calls * 10 + v; return p; }

int main() {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  Memory m; cudaStream_t stream; cudaStreamCreate(&stream);
  plain<<<3, 64>>>(m.p, 7, 1.5f); m.print("a function");
  plain<<<3, 64>>>(m.p, 7.9, 2); m.print("numbers that become the parameters' types");
  changes<<<2, 32>>>(m.p, 5); m.print("parameters that threads change");
  LAUNCH(plain, m.p, -1, 0.25f); m.print("from a macro");
  if (m.p) plain<<<1, 32>>>(m.p, 1, 1); else plain<<<1, 32>>>(m.p, 2, 2);
  for (int i = 0; i < 3; i++) plain<<<1, 16, 0, stream>>>(m.p + 100 * (i + 1), i, 1);
  m.print("without braces around it");
  m.p ? plain<<<1, 32>>>(m.p, 11, 1) : nothing<<<1, 1>>>(); m.print("one of two");
  plain<<<1, 32>>>(m.p, 3, 1), plain<<<1, 32>>>(m.p + 64, 4, 1); m.print("two with a comma");
  of_type<double><<<2, 32>>>((double*)m.p, 1, 40); m.print("a template with its types");
  of_type<<<2, 32>>>((float*)m.p, 1.25f, 40); m.print("a template without them");
  many<3, char><<<1, 40>>>(m.p, 'a', 2.9, 1ll, short(4)); m.print("a template with some of them");
  overloaded<<<1, 32>>>(m.p, 21); m.print("an overload for int"); overloaded<<<1, 32>>>(m.p, 0.21); m.print("an overload for double");
  defaults<<<1, 32>>>(m.p); defaults<<<1, 32>>>(m.p + 100, 6); defaults<<<1, 32>>>(m.p + 200, 6, 7); m.print("arguments left out");
  nothing<<<1, 1>>>(); of_type<int><<<1, 32>>>(0, 0, 0); of_type<int><<<1, 32>>>(NULL, 1, 0); m.print("a null pointer that is not used");
  const Pack p{2.5, {1, 2, 3, 4, 5}, m.p, 300}; packed<<<1, 32>>>(p, {0, {}, nullptr, 50}); m.print("structures by value, one in braces");
  applied<<<1, 100>>>(m.p, Square{4}); m.print("a function object");
  outer::inner::kernel<<<1, 32>>>(m.p, 515); ::outer::inner::kernel<<<1, 32>>>(m.p + 32, 516); m.print("names in namespaces");
  of_c<<<1, 32>>>(m.p); of_c_too<<<1, 32>>>(m.p + 32); of_this_file<<<1, 32>>>(m.p + 64); the_other_way<<<1, 32>>>(m.p + 96); m.print("other linkages");
  from_template(m, m.p, 5, 6u, 7.5);
  void (*const pointer)(int*, int, float) = plain; pointer<<<2, 32>>>(m.p, 2, 3); (*pointer)<<<1, 32>>>(m.p + 100, 3, 3); m.print("pointers to a kernel");
  void (*table[])(int*, int, float) = {plain, pointer}; table[calls + 1]<<<1, 32>>>(m.p, 8, 1); m.print("a table of kernels");
  Object o{m.p, 2, plain}; o.go(); o.pointer<<<1, 32>>>(m.p + 200, 1, 1); (&o)->pointer<<<1, 32>>>(m.p + 300, 1, 1); m.print("a member of an object");
  shapes<<<dim3(3, 2, 4), dim3{8, 4, 2}>>>(m.p); shapes<<<uint3{2, 2, 1}, 1>>>(m.p + 500); m.print("three dimensions");
  shared_sum<<<2, 100, 100 * sizeof(int)>>>(m.p); m.print("shared memory");
  const int width = 256; shared_sum<<<width >> 7, (width >> 2) + 1, 4 * ((width >> 2) + 1)>>>(m.p); m.print("a configuration with shifts");

  plain<<<counted(1), counted(2) * 16, counted(3) * 0>>>(counted(m.p, 4), 5, 1); m.print("once each"); printf("the configuration first %d\n", calls / 10 % 10 == 4 || calls % 10 == 4); calls = 0;
  plain<<<0, 32>>>(m.p, 1, 1); m.print("no blocks"); plain<<<1, 0>>>(m.p, 1, 1); m.print("no threads"); plain<<<1, 1025>>>(m.p, 1, 1); m.print("too many threads");
  plain<<<1, dim3(64, 32)>>>(m.p, 1, 1); m.print("too many in two dimensions"); plain<<<dim3(1, 65536), 1>>>(m.p, 1, 1); m.print("a grid that is too wide"); shared_sum<<<1, 32, 49153>>>(m.p); m.print("too much shared memory");
  plain<<<-1, 32>>>(m.p, 1, 1); m.print("fewer than none");
  plain<<<1, 0>>>(m.p, 1, 1); plain<<<1, 32>>>(m.p, 1, 1); const int seen = cudaPeekAtLastError(), taken = cudaGetLastError(); printf("an error stays: %d, then %d\n", seen, taken); m.print("a launch behind an error");
  plain<<<1, 0>>>(m.p, counted(6), 1); printf("arguments of a launch that fails: %d\n", calls); m.print("and its memory");
  plain<<<1, 32, 0, cudaStreamPerThread>>>(m.p, 1, 1); cudaStreamSynchronize(cudaStreamPerThread); m.print("the thread's stream");
  cudaStreamDestroy(stream);
  [[maybe_unused]] const char* text = "plain<<<1, 32>>>(m.p)"; [[maybe_unused]] const char* raw = R"(k<<<1)"; puts(text); puts(raw);
}
