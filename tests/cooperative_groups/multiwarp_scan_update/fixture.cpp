// SPDX-License-Identifier: Apache-2.0
#ifdef __CUDACC__
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
#include <cuda/atomic>
#include <cuda_runtime.h>
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif
#include <cstddef>
#include <cstdio>
#include <cstdlib>

constexpr unsigned warp_size = 32;
constexpr unsigned width = 64;
constexpr unsigned seed = 7;

struct Destinations {
  unsigned before, inclusive, exclusive, after;
};
struct Record {
  unsigned inclusive[width], exclusive[width];
  Destinations final;
};
static_assert(sizeof(unsigned) == 4 && sizeof(Record) == 528);

HOST_DEVICE constexpr unsigned input(unsigned lane) {
  return lane < warp_size ? 1 + (3 * lane) % 11 : 2 + (5 * (lane - warp_size) + 3) % 13;
}
#undef HOST_DEVICE

#ifdef __CUDACC__
namespace cg = cooperative_groups;
using Ref = cuda::atomic_ref<unsigned, cuda::thread_scope_device>;
static_assert(alignof(Destinations) % Ref::required_alignment == 0);
static_assert(offsetof(Destinations, inclusive) % Ref::required_alignment == 0);
static_assert(offsetof(Destinations, exclusive) % Ref::required_alignment == 0);

__global__ void sweep(Destinations* words, Record* out) {
  const auto block = cg::this_thread_block();
  const auto tile = cg::tiled_partition<width>(block);
  const unsigned lane = tile.thread_rank();
  const Ref inclusive(words->inclusive), exclusive(words->exclusive);
  out->inclusive[lane] = cg::inclusive_scan_update(tile, inclusive, input(lane), cg::plus<unsigned>{});
  block.sync();
  out->exclusive[lane] = cg::exclusive_scan_update(tile, exclusive, input(lane), cg::plus<unsigned>{});
  block.sync();
  if (lane == 0)
    out->final = {words->before, inclusive.load(cuda::memory_order_relaxed),
                  exclusive.load(cuda::memory_order_relaxed), words->after};
}

static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}
#else
// Contract model: scan each warp locally, then add the preceding warp's
// contribution to each second-warp result. The atomic still receives the
// total for both warps when the fault drops only that carry.
void sweep(const Destinations& words, Record& out, bool restart) {
  unsigned totals[2]{};
  for (unsigned warp = 0; warp < 2; ++warp) {
    for (unsigned lane = warp * warp_size; lane < (warp + 1) * warp_size; ++lane) {
      out.exclusive[lane] = totals[warp];
      totals[warp] += input(lane);
      out.inclusive[lane] = totals[warp];
    }
  }
  for (unsigned lane = 0; lane < width; ++lane) {
    const unsigned carry = lane >= warp_size && !restart ? totals[0] : 0;
    out.inclusive[lane] += words.inclusive + carry;
    out.exclusive[lane] += words.exclusive + carry;
  }
  const unsigned total = totals[0] + totals[1];
  out.final = {words.before, words.inclusive + total, words.exclusive + total, words.after};
}
#endif

int main(int argc, char**) {
  Destinations words{0x1234b000u, seed, seed, 0xabcd0000u};
  Record out{};
#ifdef __CUDACC__
  if (argc != 1) return 2;
  Destinations* device_words;
  Record* device_out;
  check(cudaMalloc(&device_words, sizeof words));
  check(cudaMalloc(&device_out, sizeof out));
  check(cudaMemcpy(device_words, &words, sizeof words, cudaMemcpyHostToDevice));
  sweep<<<1, width>>>(device_words, device_out);
  check(cudaGetLastError());
  check(cudaMemcpy(&out, device_out, sizeof out, cudaMemcpyDeviceToHost));
  check(cudaFree(device_out));
  check(cudaFree(device_words));
#else
  sweep(words, out, argc > 1);
#endif
  return std::fwrite(&out, 1, sizeof out, stdout) == sizeof out && !std::fflush(stdout) ? 0 : 1;
}
