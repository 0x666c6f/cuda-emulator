#include <cstdint>
#include <cstdio>
#include <cstring>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define DEVICE __device__ __noinline__
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#define DEVICE
#endif

constexpr unsigned blocks = 2, threads = 32, lanes = 8, panels = 6;
struct Record { uint32_t values[4]; };

#define TEST(space, addr, dst)   asm volatile("{ .reg .pred p; isspacep." space " p, %1; selp.u32 %0, 1, 0, p; }"                : "=r"(dst) : "l"(addr))

DEVICE Record query(const void* ptr) {
  Record row;
  TEST("local", ptr, row.values[0]);
  TEST("shared", ptr, row.values[1]);
  TEST("shared::cta", ptr, row.values[2]);
  TEST("shared::cluster", ptr, row.values[3]);
  return row;
}

DEVICE void evaluate(uint8_t* shared, Record* out, int fault) {
  if (threadIdx.x >= lanes) return;
  const unsigned lane = threadIdx.x;
  alignas(16) uint8_t local[32]{};
  const auto here = shared + lane * 32;
  const auto peer = shared + (lane ^ 1u) * 32;
  const auto index = (blockIdx.x * lanes + lane) * panels;
  out[index + 0] = query(fault == 1 ? here : local);
  out[index + 1] = query(local + 15);
  out[index + 2] = query(local + 31);
  out[index + 3] = query(fault == 2 ? local : here);
  out[index + 4] = query(here + 31);
  out[index + 5] = query(peer + 16);
}

#ifdef __CUDACC__
__global__ void kernel(Record* out) {
  extern __shared__ __align__(16) uint8_t shared[];
  evaluate(shared, out, 0);
}
#else
void trap(int mode) {
  alignas(16) uint8_t local[32]{};
  static const uint8_t* peer = nullptr;
  if (threadIdx.x == 0) peer = local + 8;
  __syncthreads();
  if (threadIdx.x == 1) {
    const auto* p = mode == 1 ? peer : reinterpret_cast<const uint8_t*>(uintptr_t(0x24));
    uint32_t word;
    TEST("local", p, word);
  }
}
#endif

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  Record out[blocks * lanes * panels]{};
  constexpr unsigned shared_bytes = lanes * 32;
#ifdef __CUDACC__
  Record* device = nullptr;
  if (cudaMalloc(&device, sizeof(out)) != cudaSuccess) return 3;
  kernel<<<blocks, threads, shared_bytes>>>(device);
  if (cudaDeviceSynchronize() != cudaSuccess ||
      cudaMemcpy(out, device, sizeof(out), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaFree(device) != cudaSuccess) return 4;
#else
  alignas(128) static uint8_t shared[4096 + shared_bytes];
  emu::shared_region(shared, sizeof(shared));
  const int failure = argc == 3 && strncmp(argv[2], "trap", 4) == 0 ? argv[2][4] - '0' : 0;
  const int fault = argc == 3 && strncmp(argv[2], "fault", 5) == 0 ? argv[2][5] - '0' : 0;
  emu::run_grid(dim3(failure ? 1 : blocks), dim3(threads), shared_bytes, [&] {
    if (failure) trap(failure);
    else evaluate(emu::B.sm, out, fault);
  });
#endif
  auto* file = std::fopen(argv[1], "wb");
  if (!file) return 5;
  const auto count = std::fwrite(out, 1, sizeof(out), file);
  const int status = std::fclose(file);
  return count == sizeof(out) && status == 0 ? 0 : 6;
}
