// SPDX-License-Identifier: Apache-2.0
// One mistake for each number, and none for 0. The emulator alone
#include <cstdlib>
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "ptx_traps.h"
typedef uint32_t U;
alignas(128) static unsigned char global_[1024];
__device__ static U at(const void* p) { return (U)__cvta_generic_to_shared(p); }

static void kernel(int number) {
  __shared__ __align__(16) unsigned char box[1024];
  __shared__ uint64_t word;
  if (threadIdx.x) return;
  const U away = at(box) + (1u << 28);
  if (number == 1) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(away), "l"(global_) : "memory");
  if (number == 3) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" : : "r"(away) : "memory");
  if (number == 4) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(at(box + 8)), "l"(global_) : "memory");
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" : : "r"(at(&word)) : "memory");
  if (number == 5) word = 0;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 512;" : : "r"(at(&word)) : "memory");
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 512, [%2];" : : "r"(number == 2 ? away : at(box)), "l"(global_), "r"(at(&word)) : "memory");
  for (U yes = 0; !yes;) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }" : "=r"(yes) : "r"(at(&word)) : "memory");
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];" : : "r"(at(&word)) : "memory");
}
int main(int, char** argv) {
  alignas(128) static thread_local unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(dim3(2), dim3(32), 256, [&] { kernel(atoi(argv[1])); });
}
