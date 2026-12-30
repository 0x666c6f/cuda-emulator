// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups/reduce.h>
#include <cooperative_groups/scan.h>
#include <stdio.h>
#include <string.h>

namespace cg = cooperative_groups;
namespace {
constexpr unsigned words = 48, cases = 8, masks = 64;
constexpr unsigned dense_words = 6 * cases * 32 * words;
constexpr unsigned total = dense_words + masks * 32 * words;

template <class T>
__device__ unsigned bits(T v) {
  static_assert(sizeof(T) == 4);
  unsigned b;
  memcpy(&b, &v, 4);
  return b;
}

template <class G, class T, class Op>
__device__ void record(unsigned* p, G g, T x, Op op) {
  p[0] = bits(cg::reduce(g, x, op));
  p[1] = bits(cg::inclusive_scan(g, x, op));
  p[2] = bits(cg::exclusive_scan(g, x, op));
}

template <class G>
__device__ void measure(unsigned* p, G g, unsigned test) {
  const unsigned t = threadIdx.x;
  unsigned x = ((test + 1) * 0x9e3779b9u) ^ (t * 0x85ebca6bu);
  const unsigned specials[] = {
    0, 0x80000000u, 1, 0x80000001u, 0x007fffffu, 0x00800000u, 0x7f7fffffu, 0xff7fffffu,
    0x7f800000u, 0xff800000u, 0x7fc01234u, 0xffc05678u, 0x7f800001u, 0xff800002u, 0x3f800000, 0xbf800000};
  const unsigned input[] = {specials[t % 16], 0x80000000u, (t & 1) << 31, 1u << (t % 23),
                            0x7f7fffffu, 0x3f800000u + t, x, x & 0x807fffffu};
  float f = __uint_as_float(input[test % cases]);
  p[0] = x;
  p[1] = bits(f);
  p[2] = g.thread_rank();
  p[3] = g.size();
  record(p + 4, g, x, cg::plus<unsigned>());
  record(p + 7, g, x, cg::greater<unsigned>());
  record(p + 10, g, x, cg::less<unsigned>());
  record(p + 13, g, x, cg::bit_and<unsigned>());
  record(p + 16, g, x, cg::bit_or<unsigned>());
  record(p + 19, g, x, cg::bit_xor<unsigned>());
  record(p + 22, g, int(x), cg::greater<int>());
  record(p + 25, g, int(x), cg::less<int>());
  record(p + 28, g, f, cg::plus<float>());
  record(p + 31, g, f, cg::less<float>());
  record(p + 34, g, f, cg::greater<float>());
  p[37] = cg::inclusive_scan(g, x);
  p[38] = cg::exclusive_scan(g, x);
  p[39] = bits(cg::inclusive_scan(g, f));
  p[40] = bits(cg::exclusive_scan(g, f));
  unsigned long long wide = (static_cast<unsigned long long>(x) << 32) | bits(f);
  auto sum = cg::reduce(g, wide, cg::plus<unsigned long long>());
  auto inc = cg::inclusive_scan(g, wide);
  auto exc = cg::exclusive_scan(g, wide);
  p[41] = unsigned(sum);
  p[42] = unsigned(sum >> 32);
  p[43] = unsigned(inc);
  p[44] = unsigned(inc >> 32);
  p[45] = unsigned(exc);
  p[46] = unsigned(exc >> 32);
  p[47] = t;
}

template <unsigned N>
__device__ void dense_case(unsigned* p, unsigned test) {
  measure(p, cg::tiled_partition<N>(cg::this_thread_block()), test);
}

__global__ void sweep(unsigned* out) {
  const unsigned i = blockIdx.x;
  const unsigned t = threadIdx.x;
  unsigned* p = out + (32 * i + t) * words;
  if (i < cases * 6) {
    switch (i / cases) {
      case 0: dense_case<1>(p, i % cases); break;
      case 1: dense_case<2>(p, i % cases); break;
      case 2: dense_case<4>(p, i % cases); break;
      case 3: dense_case<8>(p, i % cases); break;
      case 4: dense_case<16>(p, i % cases); break;
      case 5: dense_case<32>(p, i % cases); break;
    }
  } else {
    unsigned j = i - cases * 6;
    unsigned mask = j < 32 ? ~0u >> j : 0x9e3779b9u * (j + 1);
    if (mask & (1u << t)) measure(p, cg::coalesced_threads(), j);
  }
}
}  // namespace

int main() {
  static unsigned out[total];
#ifdef __CUDACC__
  unsigned* device;
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 1;
  fprintf(stderr, "%s sm_%d%d\n", prop.name, prop.major, prop.minor);
  if (cudaMalloc(&device, sizeof out) != cudaSuccess || cudaMemset(device, 0, sizeof out) != cudaSuccess) return 1;
  sweep<<<cases * 6 + masks, 32>>>(device);
  if (cudaGetLastError() != cudaSuccess || cudaMemcpy(out, device, sizeof out, cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaFree(device) != cudaSuccess) return 1;
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(cases * 6 + masks, 32, 0, []{ sweep(out); });
#endif
  return fwrite(out, sizeof(unsigned), total, stdout) == total ? 0 : 1;
}
