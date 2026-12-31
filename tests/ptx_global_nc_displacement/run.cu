#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define DEVICE __device__
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#define DEVICE
#endif

#include "count.inc"
constexpr unsigned rows = 8, threads = 32;
struct Record { uint64_t words[4]; };
struct alignas(32) Input { uint8_t bytes[96]; };

DEVICE Record read(const uint8_t* from, unsigned slot, int fault) {
  Record out{};
  uint64_t policy;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  switch (slot) {
#include "forms.inc"
  }
  return out;
}

DEVICE void evaluate(const Input* in, Record* out, int fault) {
  const unsigned lane = threadIdx.x, slot = blockIdx.x;
  if (lane < rows) out[slot * rows + lane] = read(in[lane].bytes + 32, slot, fault);
}

#ifdef __CUDACC__
__global__ void kernel(const Input* in, Record* out) { evaluate(in, out, 0); }
#else
void trap(const Input* in, int which) {
  alignas(32) static const uint8_t other[64]{};
  const uint8_t* from = which == 1 ? in[0].bytes + 1 :
                        which == 2 ? in[rows - 1].bytes + 64 : other;
  const uint64_t base = uintptr_t(from) - 33;
  uint64_t a, b, c, d;
  asm volatile("ld.global.nc.v4.b64 {%0, %1, %2, %3}, [%4+33];"
               : "=l"(a), "=l"(b), "=l"(c), "=l"(d) : "l"(base) : "memory");
}
#endif

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  Input in[rows];
  for (unsigned row = 0; row < rows; ++row)
    for (unsigned i = 0; i < sizeof(Input); ++i)
      in[row].bytes[i] = uint8_t(0x87 + 37 * row + 13 * i + (i >> 2));
  std::vector<Record> out(rows * cases);
#ifdef __CUDACC__
  Input* src = nullptr;
  Record* dst = nullptr;
  const size_t bytes = out.size() * sizeof(Record);
  if (cudaMalloc(&src, sizeof(in)) != cudaSuccess || cudaMalloc(&dst, bytes) != cudaSuccess ||
      cudaMemcpy(src, in, sizeof(in), cudaMemcpyHostToDevice) != cudaSuccess) return 3;
  kernel<<<cases, threads>>>(src, dst);
  if (cudaDeviceSynchronize() != cudaSuccess ||
      cudaMemcpy(out.data(), dst, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaFree(src) != cudaSuccess || cudaFree(dst) != cudaSuccess) return 4;
#else
  alignas(128) static uint8_t shared[4096];
  emu::shared_region(shared, sizeof(shared));
  emu::weights(in, sizeof(in) - 16);  // the last +32-byte guard is only half bound
  const int failure = argc == 3 && strncmp(argv[2], "trap", 4) == 0 ? argv[2][4] - '0' : 0;
  const int fault = argc == 3 && strncmp(argv[2], "fault", 5) == 0 ? argv[2][5] - '0' : 0;
  emu::run_grid(dim3(failure ? 1 : cases), dim3(threads), 0, [&] {
    if (failure) trap(in, failure);
    else evaluate(in, out.data(), fault);
  });
#endif
  auto* file = std::fopen(argv[1], "wb");
  if (!file) return 5;
  const auto count = std::fwrite(out.data(), sizeof(Record), out.size(), file);
  const int status = std::fclose(file);
  return count == out.size() && status == 0 ? 0 : 6;
}
