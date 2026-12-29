// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace cg = cooperative_groups;
namespace {
constexpr unsigned block_size = 64, blocks = 8, masks = 192;
constexpr unsigned block_words = 32, tile_words = 192, sparse_words = 44;
constexpr unsigned dense_count = block_size * blocks * (block_words + 6 * tile_words);
constexpr unsigned total = dense_count + masks * 32 * sparse_words;

__device__ unsigned sample(unsigned t) {
  const unsigned words[] = {0, 0x80000000, 1, 0x80000001, 0x7f800000, 0xff800000,
                            0x7fc12345, 0xffc12345, 0x7f801234, 0xff801234, 0x007fffff, 0xff7fffff};
  return words[t % 12];
}

template <class Group>
__device__ void metadata(Group g, unsigned* p) {
  p[0] = g.size();
  p[1] = g.thread_rank();
  p[2] = g.meta_group_rank();
  p[3] = g.meta_group_size();
}

template <class Group>
__device__ void collect(Group g, unsigned* p, unsigned t) {
  metadata(g, p);
  p[4] = cg::thread_rank(g);
  p[5] = cg::group_size(g);
  const unsigned r = g.thread_rank(), n = g.num_threads();
  const unsigned src = (5 * r + 3) % n;
  const int pred = t % 3 ? -7 : 0;
  p[6] = g.ballot(pred);
  p[7] = g.all(pred);
  p[8] = g.any(pred);
  p[9] = g.shfl(t, src);
  p[10] = g.shfl_up(t, int(r % 4 + 1));
  p[11] = g.shfl_down(t, (t % 4) + 1);
  p[12] = __float_as_uint(g.shfl(__uint_as_float(sample(t)), n - 1 - r));
  unsigned long long x = (static_cast<unsigned long long>(sample(t)) << 32) | t;
  auto y = g.shfl(x, src);
  p[13] = unsigned(y);
  p[14] = unsigned(y >> 32);
  int same = -1;
  p[15] = g.match_any(__uint_as_float(sample(t)));
  p[16] = g.match_all(t % 3, same);
  p[17] = same;
  p[18] = g.match_all(0x8000000000000001ull, same);
  p[19] = same;
  p[20] = g.match_any((x >> 32) << 32);
  p[21] = g.ballot(1);
  p[22] = g.any(0);
  p[23] = g.all(1);
  metadata(cg::binary_partition(g, t % 3 == 0), p + 24);
  metadata(cg::labeled_partition(g, (t * 7 + 4) % 5), p + 28);
}

struct Packet { unsigned words[8]; };

template <unsigned N>
__device__ void tile_case(cg::thread_block block, unsigned* p, volatile unsigned* shared) {
  unsigned t = block.thread_rank();
  auto g = cg::tiled_partition<N>(block);
  cg::thread_block_tile<N> erased = g;
  collect(g, p, t);
  metadata(erased, p + 32);
  p[36] = erased.shfl_xor(t, N - 1);
  cg::thread_group dyn = cg::tiled_partition(block, N);
  p[37] = dyn.size();
  p[38] = dyn.thread_rank();
  p[39] = dyn.get_type();
  shared[t] = t + N * 71;
  g.sync();
  p[40] = shared[t ^ (N - 1)];
  dyn.sync();
  if constexpr (N > 1) {
    auto child = cg::tiled_partition<N / 2>(erased);
    metadata(child, p + 41);
    auto nested = cg::tiled_partition(dyn, N / 2);
    p[45] = nested.thread_rank();
    p[46] = nested.size();
  }
  for (unsigned i = 0; i < N; ++i) {
    p[48 + 4*i] = g.shfl(t, i);
    p[49 + 4*i] = g.shfl_up(t, i);
    p[50 + 4*i] = g.shfl_down(t, i);
    p[51 + 4*i] = g.shfl_xor(t, i);
  }
  Packet packet;
  for (unsigned i = 0; i < 8; ++i) packet.words[i] = sample(t + i);
  auto received = erased.shfl(packet, N - 1 - g.thread_rank());
  for (unsigned i = 0; i < 8; ++i) p[176 + i] = received.words[i];
  unsigned long long bits = (static_cast<unsigned long long>(sample(t)) << 32) | sample(t + 1);
  double d;
  memcpy(&d, &bits, sizeof d);
  d = g.shfl_down(d, 1);
  memcpy(&bits, &d, sizeof d);
  p[184] = unsigned(bits);
  p[185] = unsigned(bits >> 32);
  p[186] = g.shfl(t, N + 1);
  p[187] = g.shfl_up(t, 32);
  p[188] = g.shfl_down(t, 33);
  p[189] = g.shfl_xor(t, 32);
  p[190] = g.shfl(t, -1);
  p[191] = erased.ballot(t & 1);
  // Other tiles skip the collective entirely.
  if (!(g.meta_group_rank() & 1)) p[47] = g.shfl(t, 0);
}

__global__ void dense(unsigned* out) {
  __shared__ volatile unsigned shared[block_size];
  auto block = cg::this_thread_block();
  const unsigned t = threadIdx.x, b = blockIdx.x + 2 * blockIdx.y + 4 * blockIdx.z;
  unsigned* p = out + (block_size * b + t) * (block_words + 6 * tile_words);
  p[0] = cg::group_size(block);
  p[1] = cg::thread_rank(block);
  p[2] = block.size();
  cg::thread_group base = block;
  p[3] = base.size();
  p[4] = base.thread_rank();
  p[5] = base.get_type();
  const dim3 dimensions[] = {block.group_index(), block.thread_index(), block.group_dim(), block.dim_threads()};
  for (int i = 0; i < 4; ++i) {
    p[6 + 3*i] = dimensions[i].x;
    p[7 + 3*i] = dimensions[i].y;
    p[8 + 3*i] = dimensions[i].z;
  }
  auto one = cg::this_thread();
  metadata(one, p + 18);
  one.sync();
  shared[t] = 100 * b + t;
  cg::sync(block);
  p[22] = shared[t ^ 32];
  base.sync();
  shared[t] = 5000 + t;
  block.barrier_wait(block.barrier_arrive());
  p[23] = shared[t ^ 63];
  block.sync();
  cg::thread_group singleton = one;
  p[24] = singleton.thread_rank();
  p[25] = singleton.size();
  p[26] = cg::tiled_partition(base, 8).thread_rank();
  p[27] = cg::tiled_partition(base, 8).size();
  p += block_words;
  tile_case<1>(block, p, shared);
  tile_case<2>(block, p + tile_words, shared);
  tile_case<4>(block, p + 2 * tile_words, shared);
  tile_case<8>(block, p + 3 * tile_words, shared);
  tile_case<16>(block, p + 4 * tile_words, shared);
  tile_case<32>(block, p + 5 * tile_words, shared);
}

__global__ void sparse(unsigned* out) {
  const unsigned i = blockIdx.x, t = threadIdx.x;
  unsigned mask = (i + 1) * 0x9e3779b9u;
  if (i < 32) mask = 1u << i;
  else if (i < 64) mask = ~(1u << (i - 32));
  else if (i < 96) mask = ~0u >> (i - 64);
  else if (i == 96) mask = 0xaaaaaaaa;
  else if (i == 97) mask = 0x55555555;
  unsigned* p = out + (32 * i + t) * sparse_words;
  p[0] = mask;
  if (!(mask & (1u << t))) return;
  auto g = cg::coalesced_threads();
  g.sync();
  collect(g, p + 1, t);
  auto sub = cg::tiled_partition(g, 4);
  metadata(sub, p + 33);
  p[37] = sub.shfl(t, 0);
  p[38] = sub.ballot(t & 1);
  auto yes = cg::binary_partition(g, t & 1);
  p[39] = yes.shfl(t, 0);
  auto label = cg::labeled_partition(g, (t * 7 + 4) % 5);
  p[40] = label.shfl(t, label.size() - 1);
  p[41] = label.ballot(t & 1);
  p[42] = cg::labeled_partition(g, bool(t & 1)).meta_group_rank();
  p[43] = cg::labeled_partition(g, static_cast<unsigned long long>(t % 3) << 32).meta_group_size();
}
}  // namespace

#ifdef __CUDACC__
#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); return 1; } } while (0)
#endif

int main(int argc, char** argv) {
  static unsigned result[total];
#ifdef __CUDACC__
  unsigned* device;
  cudaDeviceProp prop{};
  CHECK(cudaGetDeviceProperties(&prop, 0));
  fprintf(stderr, "%s sm_%d%d\n", prop.name, prop.major, prop.minor);
  CHECK(cudaMalloc(&device, sizeof result));
  CHECK(cudaMemset(device, 0, sizeof result));
  dense<<<dim3(2, 2, 2), block_size>>>(device);
  CHECK(cudaGetLastError());
  sparse<<<masks, 32>>>(device + dense_count);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(result, device, sizeof result, cudaMemcpyDeviceToHost));
  CHECK(cudaFree(device));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  if (argc == 2) {
    unsigned width = unsigned(atoi(argv[1]));
    emu::run_grid(1, 32, 0, [=]{ cg::tiled_partition(cg::this_thread_block(), width).sync(); });
    return 0;
  }
  emu::run_grid(dim3(2, 2, 2), block_size, 0, []{ dense(result); });
  emu::run_grid(masks, 32, 0, []{ sparse(result + dense_count); });
#endif
  return fwrite(result, sizeof(unsigned), total, stdout) == total ? 0 : 1;
}
