// SPDX-License-Identifier: Apache-2.0
// Kernels as programs have them, for nvcc -ptx. module.ptx is what nvcc 13.5 makes of this file with -arch=sm_121a and nothing else
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <mma.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
namespace cg = cooperative_groups;

__constant__ float weights[4] = {0.5f, -1.25f, 3.0f, 0.1f};
__constant__ int chosen[8];
__device__ int counted[4] = {7, 0, -7, 1};
__managed__ unsigned long long reached[2] = {100, ~0ull};
struct Mixed {
  char c;
  double d;
  short s[3];
  float3 f;
};
struct Shape {
  __device__ virtual float area(float x) const = 0;
};
struct Square : Shape {
  __device__ float area(float x) const override { return x * x; }
};
struct Circle : Shape {
  float turn;
  __device__ explicit Circle(float t) : turn(t) {}
  __device__ float area(float x) const override { return turn * x * x; }
};
static __device__ int number() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ __noinline__ unsigned power(unsigned base, unsigned n) { return n ? (n & 1 ? base * power(base, n - 1) : power(base * base, n / 2)) : 1; }
__device__ __noinline__ Mixed changed(Mixed m, int by) {
  m.d *= by, m.s[by & 1] += short(by), m.f.y -= m.c;
  return m;
}

extern "C" {
// The functions of <math.h>, and sums of products that nvcc makes one rounding of
__global__ void maths(float* out, double* wide, const float* in, int n, float a) {
  const int i = number();
  if (i >= n) return;
  const float x = in[i];
  out[i] = a * x + sinf(x) * weights[i & 3] + expf(-x * x) - logf(fabsf(x)) / sqrtf(1 + x * x) + powf(fabsf(x), 0.3f) + erff(x);
  wide[i] = exp(double(x) * 0.01) * cos(double(x)) + pow(fabs(double(x)), 1.7) / (3.0 + x * x) + tgamma(1 + fabs(double(x)) * 0.01);
}
__global__ void structures(Mixed* out, Mixed given, int n) {
  const int i = number();
  if (i >= n) return;
  Mixed kept[4];
  for (int k = 0; k < 4; k++) kept[k] = changed(given, i + k);
  Mixed m = kept[i & 3];
  switch (i % 7) {
    case 0: m.c = 1; break;
    case 1: m.d += kept[(i + 1) & 3].d; break;
    case 2: m.s[2] = short(power(3, i)); break;
    case 3: m.f.x = float(power(i, 5)); break;
    case 4: m.f = make_float3(1, 2, float(i)); break;
    case 5: m.s[0] ^= 0x55; break;
    default: m.c = char(i);
  }
  out[i].c = m.c, out[i].d = m.d, out[i].f = m.f;
  for (int k = 0; k < 3; k++) out[i].s[k] = m.s[k];
}
__global__ void methods(float* out, int n) {
  const int i = number();
  if (i >= n) return;
  Square square;
  Circle circle(3.14159f);
  const Shape* const shape = i % 3 ? static_cast<const Shape*>(&circle) : &square;
  out[i] = shape->area(0.1f * i);
}
// Variables of the module, atomics, and what a warp and a block have together
__global__ void together(int* out, unsigned* bins, int n) {
  __shared__ int room[128];
  extern __shared__ int more[];
  const int t = threadIdx.x, i = number();
  room[t] = i * 3, more[t] = i ^ 5;
  __syncthreads();
  int sum = room[(t + 1) % blockDim.x] + more[(t + 7) % blockDim.x] + chosen[i & 7];
  if (t & 1) sum += __popc(__ballot_sync(0xAAAAAAAAu, sum & 2)) + __shfl_sync(0xAAAAAAAAu, sum, 3);
  else sum -= __reduce_add_sync(0x55555555u, sum) >> 4;
  if (i < n) out[i] = sum;
  atomicAdd(&bins[unsigned(sum) % 16], 1);
  atomicMax(&counted[i & 3], i);
  atomicAdd(&reached[i & 1], (unsigned long long)sum);
}
// The lanes that run together take their places in a list with one atomic, on three ways and in a loop that they leave one by one. Which lanes these are is up to the device, the places are the same
__device__ int place_in(int* count) {
  const cg::coalesced_group here = cg::coalesced_threads();
  const int first = here.thread_rank() == 0 ? atomicAdd(count, here.size()) : 0;
  return here.shfl(first, 0) + here.thread_rank();
}
__global__ void places(int* counts, int* taken, int size) {
  const int i = number();
  for (int k = 0; k <= i % 5; k++) {
    if (i % 3 == 0) atomicAdd(&taken[place_in(&counts[0])], 1);
    else if ((i ^ k) & 4) atomicAdd(&taken[size + place_in(&counts[1])], 1);
    else {
      const auto label = cg::labeled_partition(cg::coalesced_threads(), (i + k) % 4);
      const int sum = cg::reduce(label, i, cg::plus<int>());
      if (label.thread_rank() == 0) atomicAdd(&counts[2 + (i + k) % 4], sum);
    }
  }
}
// A block of 100 threads, lanes that have ended, and barriers of a part of the block
__global__ void fewer(int* out) {
  const int t = threadIdx.x;
  if (t % 8 == 7) return;
  int v[8] = {int(__ballot_sync(0xFFFFFFFFu, t % 3 == 0)), __all_sync(0xFFFFFFFFu, t < 1000), __any_sync(0xFFFFFFFFu, t == 98), int(__reduce_add_sync(0xFFFFFFFFu, unsigned(t))),
              __shfl_sync(0xFFFFFFFFu, t * 5, 2), int(__match_any_sync(0xFFFFFFFFu, t / 8)), 0, 0};
  int all = 0;
  v[6] = __match_all_sync(0xFFFFFFFFu, 5, &all), v[7] = all;
  for (int k = 0; k < 8; k++) out[8 * t + k] = v[k];
}
__global__ void halves(int* out) {
  __shared__ int room[256];
  const int half = threadIdx.x / 128, t = threadIdx.x % 128;
  int sum = 0;
  for (int k = 0; k < (half ? 5 : 3); k++) {  // each half meets as often as it wants
    room[threadIdx.x] = t * (k + 1);
    asm volatile("barrier.sync %0, 128;" : : "r"(half + 2) : "memory");
    sum = sum * 3 + room[half * 128 + (t + 1) % 128];
    asm volatile("barrier.sync %0, 128;" : : "r"(half + 2) : "memory");
  }
  out[threadIdx.x] = sum;
}
__global__ void tiles(half* out, const half* a, const half* b) {
  using namespace nvcuda::wmma;
  __shared__ half held[32][256];
  fragment<matrix_a, 16, 16, 16, half, row_major> x;
  fragment<matrix_b, 16, 16, 16, half, col_major> y;
  fragment<accumulator, 16, 16, 16, float> z;
  const int w = threadIdx.x / 32;
  load_matrix_sync(x, a + 256 * w, 16);
  load_matrix_sync(y, b + 256 * w, 16);
  fill_fragment(z, 0.25f);
  mma_sync(z, x, y, z);
  fragment<accumulator, 16, 16, 16, half> h;
  for (int k = 0; k < z.num_elements; k++) h.x[k] = __float2half(z.x[k]);
  store_matrix_sync(held[w], h, 16, mem_row_major);
  __syncwarp();
  for (int k = threadIdx.x % 32; k < 256; k += 32) out[256 * (blockIdx.x * (blockDim.x / 32) + w) + k] = held[w][k];
}
__global__ void image(float* out, cudaTextureObject_t t, int n) {
  const int i = number();
  if (i < n) out[i] = tex2D<float>(t, (i % 9) * 0.45f, (i / 9) * 0.31f) + tex2DLod<float>(t, 1.5f, 1.5f, 0);
}
// All blocks at once: each adds to its place, and reads the one of another behind the barrier of the grid
__global__ void whole_grid(unsigned* out, unsigned* place, int rounds) {
  const cg::grid_group grid = cg::this_grid();
  const unsigned block = blockIdx.x, blocks = gridDim.x;
  if (threadIdx.x == 0) out[block] = grid.is_valid() ? 1 : 2;
  if (!grid.is_valid()) return;
  for (int k = 0; k < rounds; k++) {
    if (threadIdx.x == 0) place[block] = out[block] * 3 + k;
    grid.sync();
    if (threadIdx.x == blockDim.x - 1) out[block] += place[(block + 1 + k) % blocks];
    grid.sync();
  }
}
// The size and the word of the barrier that a cooperative launch gives, with one block
__global__ void workspace(unsigned* out) {
  unsigned high, low;
  asm("mov.u32 %0, %%envreg1;" : "=r"(high));
  asm("mov.u32 %0, %%envreg2;" : "=r"(low));
  const unsigned* const at = reinterpret_cast<const unsigned*>((unsigned long long)high << 32 | low);
  if (threadIdx.x == 0) out[0] = at ? at[0] : ~0u, out[1] = at ? at[1] : ~0u;
}
__global__ void clusters(unsigned* out) {
  __shared__ unsigned mine[4];
  const unsigned rank = __clusterRelativeBlockRank(), size = __clusterSizeInBlocks();
  if (threadIdx.x < 4) mine[threadIdx.x] = 1000 * blockIdx.x + threadIdx.x;
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x < 4) out[4 * blockIdx.x + threadIdx.x] = *static_cast<unsigned*>(__cluster_map_shared_rank(&mine[threadIdx.x], int((rank + 1) % size))) * 16 + size;
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
}
__global__ void times(unsigned* out) {
  unsigned long long before, behind, first = clock64();
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(before));
  __nanosleep(20000);
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(behind));
  if (threadIdx.x == 0) out[0] = behind > before, out[1] = clock64() > first;
}
__global__ void says(int* out, int n) {
  if (threadIdx.x) return;
  out[0] = printf("block %d of %d: %s %5.2f %lld\n", blockIdx.x, n, "text", weights[1] * n, 1ll << 40);
  out[1] = printf("[%-5d|%05d|%+d|%x|%#X|%o|%u|%c|%%]\n", 42, -7, 3, 0xBEEFu, 255u, 8u, ~0u, 'x');
  out[2] = printf("[%e %g %.3f %10.4s %ld %hd]\n", 1e-3, 1e20, -0.0, "letters", -5l, 70000);
  out[3] = printf("[%*.*f]\n", 9, 2, 3.14159);
  out[4] = printf("no more\n");
}
// A list on the heap of the device
__global__ void heap(int* out, int n) {
  struct Node {
    Node* next;
    int value;
  };
  Node* list = nullptr;
  for (int k = 0; k < 5; k++) {
    Node* const one = static_cast<Node*>(malloc(sizeof(Node)));
    if (!one) return;
    one->next = list, one->value = k * n + threadIdx.x, list = one;
  }
  int sum = 0;
  while (list) {
    Node* const next = list->next;
    sum = sum * 10 + list->value;
    free(list);
    list = next;
  }
  out[threadIdx.x] = sum;
}
__global__ void short_numbers(float* out, const float* in, int n) {
  const int i = number();
  if (i < n) out[i] = nvcuda::wmma::__float_to_tf32(in[i]);
}
}
