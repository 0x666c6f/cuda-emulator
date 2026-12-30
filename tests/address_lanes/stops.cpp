// SPDX-License-Identifier: Apache-2.0
// The address of another lane's variable, used as if it were in global memory or the lane's own. Each case is a process: the first word it gives is the end.
#include <stdio.h>
#include <string.h>
alignas(128) static thread_local unsigned char room[4096];
static volatile size_t sink;
int main(int, char** a) {
  const char* const which = a[1];
  emu::shared_region(room, sizeof room);
  emu::run_grid(1, 64, 0, [&] {
    __shared__ int* table[64];
    alignas(16) int own = threadIdx.x;
    table[threadIdx.x] = &own;
    __syncthreads();
    int* const p = table[strcmp(which, "control") ? (threadIdx.x + 33) % 64 : threadIdx.x];
    if (!strcmp(which, "global")) sink = (size_t)__cvta_global_to_generic(__cvta_generic_to_global(p));
    else if (!strcmp(which, "hint")) sink = __ldcg(p);
    else sink = (size_t)__cvta_local_to_generic(__cvta_generic_to_local(p));
    __syncthreads();
  });
  puts("ends");
}
