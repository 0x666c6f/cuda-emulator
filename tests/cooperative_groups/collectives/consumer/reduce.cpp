// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups/reduce.h>

void reduce_kernel(double* output) {
  namespace cg = cooperative_groups;
  auto group = cg::tiled_partition<4>(cg::this_thread_block());
  output[threadIdx.x] = cg::reduce(group, double(group.thread_rank() + 1), cg::plus<double>{});
}
