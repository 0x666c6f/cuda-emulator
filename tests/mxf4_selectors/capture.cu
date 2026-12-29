// SPDX-License-Identifier: Apache-2.0
// Manual capture, one block of 32 lanes per frame. No emulator code.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using U = uint32_t;
struct Lane { U a[4], b[2], sa, sb, c[4]; };
struct Frame { U selector; Lane input[32]; };
struct Result { U selector; U d[32][4]; };
static_assert(sizeof(Frame) == 1540 && sizeof(Result) == 516);

template <int Ba, int Ta, int Bb, int Tb>
__device__ void issue(const Lane& v, U* y) {
  float d0, d1, d2, d3;
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {%15,%16}, %17, {%18,%19};"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(v.a[0]), "r"(v.a[1]), "r"(v.a[2]), "r"(v.a[3]), "r"(v.b[0]), "r"(v.b[1]),
        "f"(__uint_as_float(v.c[0])), "f"(__uint_as_float(v.c[1])),
        "f"(__uint_as_float(v.c[2])), "f"(__uint_as_float(v.c[3])),
        "r"(v.sa), "n"(Ba), "n"(Ta), "r"(v.sb), "n"(Bb), "n"(Tb));
  y[0] = __float_as_uint(d0);
  y[1] = __float_as_uint(d1);
  y[2] = __float_as_uint(d2);
  y[3] = __float_as_uint(d3);
}

__global__ void capture(const Frame* src, Result* dst) {
  const U i = blockIdx.x, l = threadIdx.x;
  const Frame& x = src[i];
  if (l == 0) dst[i].selector = x.selector;
  if (x.selector == 0)
    issue<0, 0, 0, 0>(x.input[l], dst[i].d[l]);
  else
    issue<2, 1, 2, 3>(x.input[l], dst[i].d[l]);
}

static void require(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA failure %s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}

int main() {
  const U n = 12;
  Frame h[n];
  Result r[n];
  if (std::fread(h, 1, sizeof h, stdin) != sizeof h || std::getc(stdin) != EOF || std::ferror(stdin)) return 2;
  for (U i = 0; i < n; ++i)
    if (h[i].selector != (i < n/2 ? 0u : 31u)) return 3;
  int count;
  require(cudaGetDeviceCount(&count));
  if (count != 1) return 4;
  cudaDeviceProp p{};
  require(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 5;
  std::fprintf(stderr, "GB10 cc=%d.%d runtime=%d\n", p.major, p.minor, CUDART_VERSION);
  Frame* src = nullptr;
  Result* dst = nullptr;
  require(cudaMalloc(&src, sizeof h));
  require(cudaMalloc(&dst, sizeof r));
  require(cudaMemcpy(src, h, sizeof h, cudaMemcpyHostToDevice));
  require(cudaMemset(dst, 0xa5, sizeof r));
  capture<<<n, 32>>>(src, dst);
  require(cudaGetLastError());
  require(cudaDeviceSynchronize());
  require(cudaMemcpy(r, dst, sizeof r, cudaMemcpyDeviceToHost));
  require(cudaFree(dst));
  require(cudaFree(src));
  for (U i = 0; i < n; ++i)
    if (std::fwrite(&h[i], 1, sizeof(Frame), stdout) != sizeof(Frame) ||
        std::fwrite(&r[i], 1, sizeof(Result), stdout) != sizeof(Result)) return 6;
  return std::fflush(stdout) != 0;
}
