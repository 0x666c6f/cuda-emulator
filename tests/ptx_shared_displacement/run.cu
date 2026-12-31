#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef __CUDACC__
#define HD __device__ __forceinline__
#define NOINLINE __device__ __noinline__
#else
#include "emu/ptx_inline.h"
#define HD inline
#define NOINLINE __attribute__((noinline))
#endif

constexpr unsigned blocks = 2, threads = 32, lanes = 4;
struct Record { uint64_t words[6]; };
static_assert(sizeof(Record) == 48);

HD uint64_t sample(unsigned width, unsigned i) {
  // Adjacent elements alternate signs, and include zeros, subnormals,
  // infinities, finite extrema and distinct quiet/signaling NaNs.
  const uint32_t f32[] = {0, 0x80000000u, 0x80000001u, 0x7f800000u,
    0xff800000u, 0x7f800125u, 0xffc00234u, 0x7f7fffffu};
  const uint64_t f64[] = {0, 0x8000000000000000ull, 0x8000000000000001ull, 0x7ff0000000000000ull,
    0xfff0000000000000ull, 0x7ff0000000000125ull, 0xfff8000000000234ull, 0x7fefffffffffffffull};
  if (width == 8) return f64[i % 8];
  if (width == 4) return f32[i % 8];
  return (i * 73u + 0x81u) ^ (i << 9);
}

template <class T>
HD T cast(uint64_t word) {
  T value;
  if constexpr (sizeof(T) == 8) {
    memcpy(&value, &word, 8);
  } else {
    const uint32_t low = uint32_t(word);
    memcpy(&value, &low, 4);
  }
  return value;
}

template <class T>
HD uint64_t raw(T value) {
  if constexpr (sizeof(T) == 8) {
    uint64_t word;
    memcpy(&word, &value, 8);
    return word;
  } else {
    uint32_t word;
    memcpy(&word, &value, 4);
    return word;
  }
}

HD void prepare(uint8_t* s, unsigned slot, unsigned gid, unsigned width) {
  for (unsigned j = 0; j < sizeof(Record); ++j)
    s[j] = uint8_t(19 * j + 31 * gid + 7 * slot + 0x25);
  if (width == 16) width = 8;
  for (unsigned byte = 0; byte < 16; byte += width) {
    const uint64_t word = sample(width, slot + gid + byte / width + 3);
    for (unsigned j = 0; j < width; ++j)
      s[16 + byte + j] = uint8_t(word >> (j * 8));
  }
}

#include "generated.inc"

HD void evaluate(uint8_t* sm, Record* out, int fault) {
  if (threadIdx.x >= lanes) return;
  const unsigned gid = blockIdx.x * lanes + threadIdx.x;
  all_forms(sm + sizeof(Record) * threadIdx.x, out + gid * slots, gid, fault);
}

#ifdef __CUDACC__
__global__ void kernel(Record* out) {
  extern __shared__ __align__(16) uint8_t sm[];
  evaluate(sm, out, 0);
}
#else
void trap(unsigned which) {
  const uint32_t first = uint32_t(__cvta_generic_to_shared(emu::B.sm));
  uint32_t base = 0;
  if (which == 1) base = first + 12;  // effective address misaligned
  if (which == 2) base = first + lanes * sizeof(Record) - 16;  // aligned one-past
  if (which == 3) base = first - 32;  // effective address before shared memory
  uint32_t a, b, c, d;
  asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4+16];"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(base) : "memory");
}
#endif

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  const unsigned shared_bytes = lanes * sizeof(Record);
  std::vector<Record> result(blocks * lanes * slots);
#ifdef __CUDACC__
  Record* device = nullptr;
  const size_t bytes = result.size() * sizeof(Record);
  if (cudaMalloc(&device, bytes) != cudaSuccess) return 3;
  kernel<<<blocks, threads, shared_bytes>>>(device);
  if (cudaDeviceSynchronize() != cudaSuccess ||
      cudaMemcpy(result.data(), device, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaFree(device) != cudaSuccess) return 4;
#else
  alignas(16) static uint8_t scratch[shared_bytes + 4096];
  emu::B.sm = scratch;
  emu::B.sm_cap = sizeof(scratch);
  emu::device_shared_addresses(argc < 3 || strcmp(argv[2], "host") != 0);
  unsigned which = argc == 3 && strncmp(argv[2], "trap", 4) == 0 ? argv[2][4] - '0' : 0;
  const int fault = argc == 3 && strncmp(argv[2], "fault", 5) == 0 ? argv[2][5] - '0' : 0;
  emu::run_grid(dim3(blocks), dim3(threads), shared_bytes, [&] {
    if (which) trap(which);
    else evaluate(emu::B.sm, result.data(), fault);
  });
#endif
  auto* file = std::fopen(argv[1], "wb");
  if (!file) return 5;
  const auto count = std::fwrite(result.data(), sizeof(Record), result.size(), file);
  const int status = std::fclose(file);
  return count == result.size() && status == 0 ? 0 : 6;
}
