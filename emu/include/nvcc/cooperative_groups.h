// SPDX-License-Identifier: Apache-2.0
// cooperative_groups.h as tools/emu_nvcc.py gives it to a program: with the group of all threads of a cooperative launch
#ifndef CUDA_EMU_NVCC_COOPERATIVE_GROUPS_H
#define CUDA_EMU_NVCC_COOPERATIVE_GROUPS_H
#include_next <cooperative_groups.h>

namespace cooperative_groups {
class grid_group {
  friend grid_group this_grid();
  bool valid_ = emu::cooperative();
  grid_group() = default;
  void check() const {
    if (!valid_) emu::stop("a barrier of this_grid() in a launch that is not cooperative: a GB10 stops the kernel there");
  }

 public:
  bool is_valid() const { return valid_; }
  using arrival_token = unsigned int;
  arrival_token barrier_arrive() const { return check(), arrival_token(emu::grid_arrive()); }
  void barrier_wait(arrival_token&& token) const { emu::grid_wait(token); }
  void sync() const { check(), emu::grid_sync(); }

  static dim3 dim_blocks() { return emu::B.grid; }
  static dim3 group_dim() { return dim_blocks(); }
  static dim3 block_index() { return dim3(emu::B.idx.x, emu::B.idx.y, emu::B.idx.z); }
  static unsigned long long num_blocks() { return count(dim_blocks()); }
  static unsigned long long block_rank() { return rank(block_index(), dim_blocks()); }
  static dim3 dim_threads() {
    const dim3 g = dim_blocks(), b = emu::B.dims;
    return dim3(g.x * b.x, g.y * b.y, g.z * b.z);
  }
  static dim3 thread_index() {
    const dim3 at = block_index(), b = emu::B.dims;
    emu::running_lane();
    const auto& t = emu::B.cur->tid;
    return dim3(at.x * b.x + t.x, at.y * b.y + t.y, at.z * b.z + t.z);
  }
  static unsigned long long size() { return num_blocks() * emu::block_threads(); }
  static unsigned long long num_threads() { return size(); }
  static unsigned long long thread_rank() { return block_rank() * emu::block_threads() + details::thread(); }  // block after block
  static dim3 dim_clusters() { return __clusterGridDimInClusters(); }
  static dim3 cluster_index() { return __clusterIdx(); }
  static unsigned long long num_clusters() { return count(dim_clusters()); }
  static unsigned long long cluster_rank() { return rank(cluster_index(), dim_clusters()); }

 private:
  static unsigned long long count(dim3 d) { return 1ull * d.x * d.y * d.z; }
  static unsigned long long rank(dim3 at, dim3 d) { return (1ull * at.z * d.y + at.y) * d.x + at.x; }
};
inline grid_group this_grid() { return grid_group(); }
}  // namespace cooperative_groups
#endif
