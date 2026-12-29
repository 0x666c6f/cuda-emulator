// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups/scan.h>

void scan_kernel(double* inclusive, double* exclusive) {
  namespace cg = cooperative_groups;
  auto group = cg::tiled_partition<4>(cg::this_thread_block());
  const double value = group.thread_rank() + 1;
  inclusive[threadIdx.x] = cg::inclusive_scan(group, value);
  exclusive[threadIdx.x] = cg::exclusive_scan(group, value);
}
