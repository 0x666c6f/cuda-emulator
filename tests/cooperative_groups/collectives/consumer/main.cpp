// SPDX-License-Identifier: Apache-2.0
#include <cuda_builtins.h>

void reduce_kernel(double*);
void scan_kernel(double*, double*);

int main() {
  alignas(128) static unsigned char region[8192];
  double reduced[32]{}, inclusive[32]{}, exclusive[32]{};
  const double inc[] = {1, 3, 6, 10}, exc[] = {0, 1, 3, 6};
  emu::shared_region(region, sizeof region);
  emu::run_grid(1, 32, 0, [&] {
    reduce_kernel(reduced);
    scan_kernel(inclusive, exclusive);
  });
  for (unsigned i = 0; i < 32; ++i)
    if (reduced[i] != 10 || inclusive[i] != inc[i % 4] || exclusive[i] != exc[i % 4]) return 1;
}
