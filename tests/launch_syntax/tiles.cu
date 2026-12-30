// SPDX-License-Identifier: Apache-2.0
// A launch with a grid alone, for a kernel of tiles, beside one with a block. It needs C++20
#include <cuda_tile.h>
#include <cuda_runtime.h>

#include <cstdio>

namespace ct = cuda::tiles;
__tile_global__ void squares(const int* __restrict__ from, int* __restrict__ to, int add) {
  using namespace cuda::tiles::literals;
  const auto b = ct::bid();
  const auto in = ct::partition_view(ct::tensor_span(from, ct::extents<int, 96>{}), ct::shape<16>{}); const auto out = ct::partition_view(ct::tensor_span(to, ct::extents<int, 96>{}), ct::shape<16>{});
  const auto x = in.load(b.x);
  out.store(x * x + add, b.x);
}
__global__ void first(int* to) { to[blockIdx.x * blockDim.x + threadIdx.x] = blockIdx.x * 100 + threadIdx.x; }

int main() {
  int *p, *q, v[96]; cudaMalloc(&p, 384); cudaMalloc(&q, 384); cudaMemset(q, 0, 384);
  first<<<3, 32>>>(p);
  squares<<<6>>>(p, q, 5);
  squares<<<dim3(2)>>>(q, p, -1);
  cudaMemcpy(v, p, 384, cudaMemcpyDeviceToHost); unsigned h = 2166136261u; for (int x : v) h = (h ^ unsigned(x)) * 16777619u; printf("tiles %08x, error %d\n", h, int(cudaGetLastError()));
}
