// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups/reduce.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace cg = cooperative_groups;
namespace reduce_probe {
using Word = unsigned long long;
constexpr unsigned rows = 32, cases = 4, columns = 30, blocks = (6 + 32) * cases;

template<class T, class Bits>
__device__ T from_bits(Bits bits) {
  static_assert(sizeof(T) == sizeof(Bits));
  T value;
  memcpy(&value, &bits, sizeof value);
  return value;
}

template<class T>
__device__ Word bits(T value) {
  using Bits = std::conditional_t<sizeof(T) == 4, unsigned, Word>;
  return from_bits<Bits>(value);
}

template<class G, class T, class Op>
__device__ Word reduce_with(const G& group, T value, Op op) {
  const Op& lvalue = op;
  static_assert(std::is_same_v<decltype(cg::reduce(group, value, lvalue)), T>);
  static_assert(std::is_same_v<decltype(cg::reduce(group, T(value), Op{})), T>);
  return bits(cg::reduce(group, value, lvalue));
}

template<class G, class T>
__device__ void record(const G& group, T value, Word* out) {
  out[0] = reduce_with(group, value, cg::plus<T>{});
  out[1] = reduce_with(group, value, cg::less<T>{});
  out[2] = reduce_with(group, value, cg::greater<T>{});
  if constexpr (std::is_integral_v<T>) {
    out[3] = reduce_with(group, value, cg::bit_and<T>{});
    out[4] = reduce_with(group, value, cg::bit_or<T>{});
    out[5] = reduce_with(group, value, cg::bit_xor<T>{});
  }
}

template<class G>
__device__ void measure(const G& g, Word* out, unsigned variant) {
  const unsigned t = threadIdx.x;
  unsigned x = 0x9e3779b9u * (t + 1) ^ (variant * 0x85ebca6bu);
  if (!variant) x = 0x7fffffffu;
  else if (variant == 1) x = 0x80000000u | t;
  const Word y = (Word(x) << 32) | (x ^ 0xeb12ca51u);
  const unsigned rank = g.thread_rank();
  float f = float(int(t) - 16);
  double d = double(f);
  if (variant < 2) {
    const bool neg = variant == 0 || (t & 1);
    f = from_bits<float>(neg ? 0x80000000u : 0u);
    d = from_bits<double>(neg ? 0x8000000000000000ull : 0ull);
  } else if (variant == 2 && rank == g.size() / 2) {
    f = from_bits<float>(0xffc12345u);
    d = from_bits<double>(0xfff8000000004321ull);
  }
  record(g, x, out);
  record(g, from_bits<int>(x), out + 6);
  record(g, y, out + 12);
  record(g, from_bits<long long>(y), out + 18);
  record(g, f, out + 24);
  record(g, d, out + 27);
}

__global__ void sweep(Word* out) {
  const unsigned kind = blockIdx.x / cases, variant = blockIdx.x % cases;
  Word* row = out + (blockIdx.x * rows + threadIdx.x) * columns;
  const auto group = cg::this_thread_block();
  switch (kind) {
    case 0: measure(cg::tiled_partition<1>(group), row, variant); return;
    case 1: measure(cg::tiled_partition<2>(group), row, variant); return;
    case 2: measure(cg::tiled_partition<4>(group), row, variant); return;
    case 3: measure(cg::tiled_partition<8>(group), row, variant); return;
    case 4: measure(cg::tiled_partition<16>(group), row, variant); return;
    case 5: measure(cg::tiled_partition<32>(group), row, variant); return;
  }
  // Multiplication by 13 permutes physical lanes. Compact ranks still
  // follow physical lane order, even when rank zero is not lane zero.
  if ((threadIdx.x * 13 + 7) % 32 < kind - 5)
    measure(cg::coalesced_threads(), row, variant);
}
} // namespace reduce_probe

#ifdef __CUDACC__
static void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    exit(1);
  }
}
#define CHECK(call) check_cuda((call), #call)
#endif

int main() {
  using namespace reduce_probe;
  static Word out[blocks * rows * columns]{};
#ifdef __CUDACC__
  cudaDeviceProp prop{};
  CHECK(cudaGetDeviceProperties(&prop, 0));
  fprintf(stderr, "%s sm_%d%d\n", prop.name, prop.major, prop.minor);
  if (prop.major != 12 || prop.minor != 1) return 2;
  Word* device;
  CHECK(cudaMalloc(&device, sizeof out));
  CHECK(cudaMemset(device, 0, sizeof out));
  sweep<<<blocks, rows>>>(device);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(out, device, sizeof out, cudaMemcpyDeviceToHost));
  CHECK(cudaFree(device));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, rows, 0, [&] { sweep(out); });
#endif
  return fwrite(out, sizeof out, 1, stdout) == 1 && !fflush(stdout) ? 0 : 1;
}
