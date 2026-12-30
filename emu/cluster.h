/* cluster.h — thread block clusters and distributed shared memory: the cluster names of CUDA's sm_90_rt.h.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Define CUDA_EMU_ENABLE_CLUSTER before cuda_builtins.h, or include this file. Outside API 1. docs/CUDA_SCOPE.md has the
 * rules. Launch with the cluster dimension of cudaLaunchKernelEx (launch_ex.h) or with the run_grid below. A cluster of
 * more than one block needs emu::blocks_together with at least that many blocks, as its blocks must be there at once. */
#ifndef CUDA_EMU_CLUSTER_H
#define CUDA_EMU_CLUSTER_H

#include "cuda_emu.h"

namespace emu {

/* What a device takes: 8 blocks in a portable cluster. A GB10 runs up to 12 when the launch allows a size that is not portable. */
constexpr uint32_t kPortableCluster = 8, kLargestCluster = 12;
/* Up to this size a GB10 takes a preferred cluster dimension, and has regular clusters if it is more than kLargestCluster. */
constexpr uint32_t kPreferredCluster = 32;

/* A grid of clusters. {0, 0, 0} is a launch without a cluster dimension, as for a device, or without a preferred one. */
void run_grid(dim3 grid, dim3 dims, dim3 cluster, size_t smem, std::function<void()> body, bool non_portable = false, dim3 preferred = dim3(0, 0, 0));
/* For the later launches of this host thread with a preferred cluster dimension: a device may give each part of the grid that a preferred cluster covers to regular clusters
 * in its place. `preferred` says which, by the index of the preferred cluster. Without a function every part has the preferred one. */
void choose_clusters(std::function<bool(uint3)> preferred);

/* Whether later launches of this kernel by cudaLaunchKernelEx may have more than kPortableCluster blocks in a cluster: what cudaFuncSetAttribute sets with
 * cudaFuncAttributeNonPortableClusterSizeAllowed. For all host threads, as a kernel has one such attribute. */
void non_portable_clusters(const void* kernel, bool allowed);
bool non_portable_clusters(const void* kernel);
template <class... P>
void non_portable_clusters(void (*kernel)(P...), bool allowed) { non_portable_clusters(reinterpret_cast<const void*>(kernel), allowed); }

/* True if `kernel` was declared with `__cluster_dims__(x[, y[, z]])`, writing its dimensions to `dims`. */
bool declared_cluster_dims(const void* kernel, dim3& dims);

/* Where the running block is. Without a cluster dimension each block is a cluster of its own. */
struct ClusterPlace {
  bool given;
  dim3 dims, grid;    // blocks in a cluster, clusters in the grid
  uint3 index, block; // the cluster in the grid, the block in the cluster
  uint32_t rank, size;
};
const ClusterPlace& cluster_place();

/* Shared memory of any block of the cluster: the region of emu::shared_region and the `__shared__` variables of its host thread. */
bool cluster_shared(const void* p, bool own_block_only);
uint32_t cluster_rank_of(const void* p);
void* cluster_map(const void* p, uint32_t rank);
uint2 cluster_multicast(const void* p, uint32_t mask);
/* For the wrapper of an instruction that takes a multicast address, such as st.async: where it writes in the block of this rank. Null if the mask leaves it out. */
void* cluster_multicast_target(uint2 address, uint32_t rank);

void cluster_arrive(bool relaxed);
void cluster_wait();
void fence_cluster();

/* For the later launches of this host thread with blocks side by side: `choose` picks the block that goes on, by a number below the number of blocks that can.
 * It is asked at every place where another block can go on, so that a test can go through all orders. Empty: random numbers again. */
void choose_turns(std::function<uint32_t(uint32_t)> choose);

}  // namespace emu

static inline unsigned __isCtaShared(const void* ptr) { return emu::cluster_shared(ptr, true); }
static inline unsigned __isClusterShared(const void* ptr) { return emu::cluster_shared(ptr, false); }
static inline void* __cluster_map_shared_rank(const void* ptr, unsigned target_block_rank) { return emu::cluster_map(ptr, target_block_rank); }
static inline unsigned __cluster_query_shared_rank(const void* ptr) { return emu::cluster_rank_of(ptr); }
static inline uint2 __cluster_map_shared_multicast(const void* ptr, unsigned cluster_cta_mask) { return emu::cluster_multicast(ptr, cluster_cta_mask); }
static inline unsigned __clusterDimIsSpecified() { return emu::cluster_place().given; }
static inline dim3 __clusterDim() { return emu::cluster_place().dims; }
static inline dim3 __clusterRelativeBlockIdx() {
  const uint3 b = emu::cluster_place().block;
  return dim3(b.x, b.y, b.z);
}
static inline dim3 __clusterGridDimInClusters() { return emu::cluster_place().grid; }
static inline dim3 __clusterIdx() {
  const uint3 c = emu::cluster_place().index;
  return dim3(c.x, c.y, c.z);
}
static inline unsigned __clusterRelativeBlockRank() { return emu::cluster_place().rank; }
static inline unsigned __clusterSizeInBlocks() { return emu::cluster_place().size; }
static inline void __cluster_barrier_arrive() { emu::cluster_arrive(false); }
static inline void __cluster_barrier_arrive_relaxed() { emu::cluster_arrive(true); }
static inline void __cluster_barrier_wait() { emu::cluster_wait(); }
static inline void __threadfence_cluster() { emu::fence_cluster(); }

#endif /* CUDA_EMU_CLUSTER_H */
