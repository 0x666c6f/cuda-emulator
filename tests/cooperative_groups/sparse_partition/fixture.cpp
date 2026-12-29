// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <string_view>
#include <vector>

namespace cg = cooperative_groups;
constexpr unsigned mask_count = 38;
constexpr unsigned lanes_per_block = 64;
constexpr unsigned fields = 7;
constexpr unsigned operations = 5;
constexpr unsigned row_words = 2 * fields * operations;

__device__ unsigned mask_for(unsigned case_id, unsigned warp) {
  switch (case_id) {
    case 0: return warp ? 0x4a92a549u : 0x80000037u;
    case 1: return warp ? 0x55555555u : 0xaaaaaaaau;
    case 2: return warp ? 0xc30000c3u : 0x0f0f0f0fu;
    case 3: return warp ? 0x80200001u : 0x40000005u;
    case 4: return 0x84214219u;
    case 5: return 0x42428424u;
    default: return 1u << ((case_id - 6 + warp * 13) % 32);
  }
}

__device__ void record(const cg::coalesced_group& g, unsigned lane, unsigned label, unsigned* out) {
  out[0] = g.size();
  out[1] = g.thread_rank();
  out[2] = g.meta_group_rank();
  out[3] = g.meta_group_size();
  out[4] = g.shfl(lane, 0);
  out[5] = g.shfl(lane, g.size() - 1);
  out[6] = g.shfl(label, 0);
}

__device__ void sample(const cg::coalesced_group& parent, unsigned lane, unsigned case_id,
                       bool wrong_predicate, unsigned* pool, unsigned* out) {
  const bool pred = case_id == 4 || (case_id != 5 && lane % 4 < 2);
  const unsigned pattern = (lane * 7 + 4) % 5;
  const int signed_label = static_cast<int>(pattern) * 11 - 23;
  const unsigned long long wide_label = 0x21u | (static_cast<unsigned long long>(pattern) << 32);
  const unsigned pointer_id = (lane ^ (lane >> 2)) % 3;

  record(cg::binary_partition(parent, pred ^ wrong_predicate), lane, pred, out);
  record(cg::labeled_partition(parent, pred), lane, pred, out + fields);
  record(cg::labeled_partition(parent, signed_label), lane, static_cast<unsigned>(signed_label), out + 2 * fields);
  record(cg::labeled_partition(parent, wide_label), lane, pattern, out + 3 * fields);
  record(cg::labeled_partition(parent, pool + pointer_id), lane, pointer_id, out + 4 * fields);
}

__global__ void sweep(unsigned* out, bool wrong) {
  __shared__ unsigned pool[3];
  const unsigned t = threadIdx.x, lane = t % 32, warp = t / 32, case_id = blockIdx.x;
  if (!(mask_for(case_id, warp) & (1u << lane))) return;
  auto parent = cg::coalesced_threads();
  auto chunk = cg::tiled_partition(parent, 4);
  unsigned* row = out + (case_id * lanes_per_block + t) * row_words;
  sample(parent, lane, case_id, wrong && case_id == 0 && t == 0, pool, row);
  sample(chunk, lane, case_id, false, pool, row + fields * operations);
}

int main(int argc, char** argv) {
  const bool wrong = argc == 2 && std::string_view(argv[1]) == "wrong";
  if (argc != 1 && !wrong) return 2;
  std::vector<unsigned> rows(mask_count * lanes_per_block * row_words);
#ifdef __CUDACC__
  if (wrong) return 2;
  unsigned* output;
  const auto bytes = rows.size() * sizeof(unsigned);
  if (cudaMalloc(&output, bytes) != cudaSuccess) return 1;
  if (cudaMemset(output, 0, bytes) != cudaSuccess) return 1;
  sweep<<<mask_count, lanes_per_block>>>(output, false);
  if (cudaGetLastError() != cudaSuccess) return 1;
  if (cudaMemcpy(rows.data(), output, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
  if (cudaFree(output) != cudaSuccess) return 1;
#else
  alignas(128) static unsigned char shared[8192];
  emu::shared_region(shared, sizeof shared);
  emu::run_grid(dim3(mask_count), dim3(lanes_per_block), 0, [&] { sweep(rows.data(), wrong); });
#endif
  return std::fwrite(rows.data(), sizeof(unsigned), rows.size(), stdout) == rows.size() && std::fflush(stdout) == 0 ? 0 : 1;
}
