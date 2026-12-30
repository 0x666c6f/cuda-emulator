// SPDX-License-Identifier: Apache-2.0
// GB10 vs CPU emulator replay for all 59 newly added sm_121a PTX ISA 9.5 special registers:
//   - Deterministic exact binary output (det.bin): %tid.w, %ntid.w, %ctaid.w, %nctaid.w,
//     %current_graph_exec, %envreg0..31, %pm0..7, %pm0_64..7_64
//   - Semantic invariant checks (inv.txt): %warpid, %smid, %gridid, %globaltimer, %globaltimer_lo, %globaltimer_hi
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define EMU_DEV __device__
#else
#include "cuda_emu.h"
#include "cuda_builtins.h"
#include "ptx_traps.h"
#define EMU_DEV
#endif

namespace {

constexpr int BLOCKS = 4;
constexpr int THREADS = 64;
constexpr int N = BLOCKS * THREADS;

struct DetOut {
  uint32_t topo_w[4];     // tid.w, ntid.w, ctaid.w, nctaid.w (all 0 on GB10 sm_121a)
  uint32_t pm32[8];       // pm0..7 (all 0 when no profiler event configured)
  uint64_t graph_exec;    // current_graph_exec (0 outside device-side graph launch)
  uint64_t pm64[8];       // pm0_64..7_64 (all 0 when no profiler event configured)
};

struct InvOut {
  uint32_t warpid;
  uint32_t nwarpid;
  uint32_t smid;
  uint32_t gt_lo;
  uint32_t gt_hi;
  uint32_t pad;
  uint32_t envreg[32];    // driver-initialized, must be uniform across all threads of one launch
  uint64_t gridid;
  uint64_t gt1;
  uint64_t gt2;
};

EMU_DEV void eval_sregs(DetOut& d, InvOut& v) {
  asm volatile("mov.u32 %0, %%tid.w;" : "=r"(d.topo_w[0]));
  asm volatile("mov.u32 %0, %%ntid.w;" : "=r"(d.topo_w[1]));
  asm volatile("mov.u32 %0, %%ctaid.w;" : "=r"(d.topo_w[2]));
  asm volatile("mov.u32 %0, %%nctaid.w;" : "=r"(d.topo_w[3]));
  asm volatile("mov.u64 %0, %%current_graph_exec;" : "=l"(d.graph_exec));

  asm volatile("mov.u32 %0, %%envreg0;" : "=r"(v.envreg[0]));
  asm volatile("mov.u32 %0, %%envreg1;" : "=r"(v.envreg[1]));
  asm volatile("mov.u32 %0, %%envreg2;" : "=r"(v.envreg[2]));
  asm volatile("mov.u32 %0, %%envreg3;" : "=r"(v.envreg[3]));
  asm volatile("mov.u32 %0, %%envreg4;" : "=r"(v.envreg[4]));
  asm volatile("mov.u32 %0, %%envreg5;" : "=r"(v.envreg[5]));
  asm volatile("mov.u32 %0, %%envreg6;" : "=r"(v.envreg[6]));
  asm volatile("mov.u32 %0, %%envreg7;" : "=r"(v.envreg[7]));
  asm volatile("mov.u32 %0, %%envreg8;" : "=r"(v.envreg[8]));
  asm volatile("mov.u32 %0, %%envreg9;" : "=r"(v.envreg[9]));
  asm volatile("mov.u32 %0, %%envreg10;" : "=r"(v.envreg[10]));
  asm volatile("mov.u32 %0, %%envreg11;" : "=r"(v.envreg[11]));
  asm volatile("mov.u32 %0, %%envreg12;" : "=r"(v.envreg[12]));
  asm volatile("mov.u32 %0, %%envreg13;" : "=r"(v.envreg[13]));
  asm volatile("mov.u32 %0, %%envreg14;" : "=r"(v.envreg[14]));
  asm volatile("mov.u32 %0, %%envreg15;" : "=r"(v.envreg[15]));
  asm volatile("mov.u32 %0, %%envreg16;" : "=r"(v.envreg[16]));
  asm volatile("mov.u32 %0, %%envreg17;" : "=r"(v.envreg[17]));
  asm volatile("mov.u32 %0, %%envreg18;" : "=r"(v.envreg[18]));
  asm volatile("mov.u32 %0, %%envreg19;" : "=r"(v.envreg[19]));
  asm volatile("mov.u32 %0, %%envreg20;" : "=r"(v.envreg[20]));
  asm volatile("mov.u32 %0, %%envreg21;" : "=r"(v.envreg[21]));
  asm volatile("mov.u32 %0, %%envreg22;" : "=r"(v.envreg[22]));
  asm volatile("mov.u32 %0, %%envreg23;" : "=r"(v.envreg[23]));
  asm volatile("mov.u32 %0, %%envreg24;" : "=r"(v.envreg[24]));
  asm volatile("mov.u32 %0, %%envreg25;" : "=r"(v.envreg[25]));
  asm volatile("mov.u32 %0, %%envreg26;" : "=r"(v.envreg[26]));
  asm volatile("mov.u32 %0, %%envreg27;" : "=r"(v.envreg[27]));
  asm volatile("mov.u32 %0, %%envreg28;" : "=r"(v.envreg[28]));
  asm volatile("mov.u32 %0, %%envreg29;" : "=r"(v.envreg[29]));
  asm volatile("mov.u32 %0, %%envreg30;" : "=r"(v.envreg[30]));
  asm volatile("mov.u32 %0, %%envreg31;" : "=r"(v.envreg[31]));

  asm volatile("mov.u32 %0, %%pm0;" : "=r"(d.pm32[0]));
  asm volatile("mov.u32 %0, %%pm1;" : "=r"(d.pm32[1]));
  asm volatile("mov.u32 %0, %%pm2;" : "=r"(d.pm32[2]));
  asm volatile("mov.u32 %0, %%pm3;" : "=r"(d.pm32[3]));
  asm volatile("mov.u32 %0, %%pm4;" : "=r"(d.pm32[4]));
  asm volatile("mov.u32 %0, %%pm5;" : "=r"(d.pm32[5]));
  asm volatile("mov.u32 %0, %%pm6;" : "=r"(d.pm32[6]));
  asm volatile("mov.u32 %0, %%pm7;" : "=r"(d.pm32[7]));

  asm volatile("mov.u64 %0, %%pm0_64;" : "=l"(d.pm64[0]));
  asm volatile("mov.u64 %0, %%pm1_64;" : "=l"(d.pm64[1]));
  asm volatile("mov.u64 %0, %%pm2_64;" : "=l"(d.pm64[2]));
  asm volatile("mov.u64 %0, %%pm3_64;" : "=l"(d.pm64[3]));
  asm volatile("mov.u64 %0, %%pm4_64;" : "=l"(d.pm64[4]));
  asm volatile("mov.u64 %0, %%pm5_64;" : "=l"(d.pm64[5]));
  asm volatile("mov.u64 %0, %%pm6_64;" : "=l"(d.pm64[6]));
  asm volatile("mov.u64 %0, %%pm7_64;" : "=l"(d.pm64[7]));

  // Nondeterministic / hardware-ID / timer registers (checked via semantic invariants, not bit-equality)
  asm volatile("mov.u32 %0, %%warpid;" : "=r"(v.warpid));
  asm volatile("mov.u32 %0, %%nwarpid;" : "=r"(v.nwarpid));
  asm volatile("mov.u32 %0, %%smid;" : "=r"(v.smid));
  asm volatile("mov.u64 %0, %%gridid;" : "=l"(v.gridid));
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v.gt1));
  asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(v.gt_lo));
  asm volatile("mov.u32 %0, %%globaltimer_hi;" : "=r"(v.gt_hi));
  __syncthreads();
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v.gt2));
  v.pad = 0;
}

#ifdef __CUDACC__
__global__ void eval_kernel(DetOut* det, InvOut* inv) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < N) eval_sregs(det[idx], inv[idx]);
}
#endif

int verify_invariants(const std::vector<InvOut>& v1, const std::vector<InvOut>& v2, const char* path) {
  int warpid_ok = 1, smid_ok = 1, gridid_uniform = 1, gridid_inc = 1, timer_mono = 1, timer_parts = 1, envreg_uniform = 1;
  const uint64_t g1 = v1[0].gridid;
  const uint64_t g2 = v2[0].gridid;
  if (g1 == 0 || g2 <= g1) gridid_inc = 0;

  for (int b = 0; b < BLOCKS; ++b) {
    const uint32_t cta_smid = v1[b * THREADS].smid;
    if (cta_smid >= 48u) smid_ok = 0;
    for (int t = 0; t < THREADS; ++t) {
      const InvOut& o = v1[b * THREADS + t];
      if (o.warpid >= o.nwarpid || o.warpid != v1[b * THREADS + (t & ~31)].warpid) warpid_ok = 0;
      if (o.smid != cta_smid) smid_ok = 0;
      if (o.gridid != g1 || v2[b * THREADS + t].gridid != g2) gridid_uniform = 0;
      for (int e = 0; e < 32; ++e) {
        if (o.envreg[e] != v1[0].envreg[e]) envreg_uniform = 0;
      }
      if (o.gt1 == 0 || o.gt2 < o.gt1) timer_mono = 0;
      const uint32_t h1 = uint32_t(o.gt1 >> 32), h2 = uint32_t(o.gt2 >> 32);
      if (o.gt_hi != h1 && o.gt_hi != h2) timer_parts = 0;
      if (h1 == h2) {
        const uint64_t combined = (uint64_t(o.gt_hi) << 32) | uint64_t(o.gt_lo);
        if (combined < o.gt1 || combined > o.gt2) timer_parts = 0;
      }
    }
  }
  std::FILE* f = std::fopen(path, "w");
  if (!f) return 9;
  std::fprintf(f, "warpid=%d smid=%d gridid_uniform=%d gridid_inc=%d timer_mono=%d timer_parts=%d envreg_uniform=%d\n",
               warpid_ok, smid_ok, gridid_uniform, gridid_inc, timer_mono, timer_parts, envreg_uniform);
  std::fclose(f);
  return (warpid_ok && smid_ok && gridid_uniform && gridid_inc && timer_mono && timer_parts && envreg_uniform) ? 0 : 10;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) return 2;

#ifndef __CUDACC__
  alignas(128) static thread_local uint32_t shared_storage[4096];
  emu::shared_region(shared_storage, sizeof(shared_storage));
#endif

  std::vector<DetOut> h_det1(N), h_det2(N);
  std::vector<InvOut> h_inv1(N), h_inv2(N);
  std::memset(h_det1.data(), 0, h_det1.size() * sizeof(DetOut));
  std::memset(h_det2.data(), 0, h_det2.size() * sizeof(DetOut));

#ifdef __CUDACC__
  DetOut* d_det = nullptr;
  InvOut* d_inv = nullptr;
  if (cudaMalloc(&d_det, N * sizeof(DetOut)) != cudaSuccess ||
      cudaMalloc(&d_inv, N * sizeof(InvOut)) != cudaSuccess) return 3;
  eval_kernel<<<BLOCKS, THREADS>>>(d_det, d_inv);
  if (cudaDeviceSynchronize() != cudaSuccess) return 4;
  cudaMemcpy(h_det1.data(), d_det, N * sizeof(DetOut), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_inv1.data(), d_inv, N * sizeof(InvOut), cudaMemcpyDeviceToHost);
  eval_kernel<<<BLOCKS, THREADS>>>(d_det, d_inv);
  if (cudaDeviceSynchronize() != cudaSuccess) return 5;
  cudaMemcpy(h_det2.data(), d_det, N * sizeof(DetOut), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_inv2.data(), d_inv, N * sizeof(InvOut), cudaMemcpyDeviceToHost);
  cudaFree(d_det);
  cudaFree(d_inv);
#else
  emu::run_grid(dim3(BLOCKS), dim3(THREADS), 0, [&]() {
    const int k = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (k < N) eval_sregs(h_det1[k], h_inv1[k]);
  });
  emu::run_grid(dim3(BLOCKS), dim3(THREADS), 0, [&]() {
    const int k = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (k < N) eval_sregs(h_det2[k], h_inv2[k]);
  });
#endif

  std::FILE* f = std::fopen(argv[1], "wb");
  if (!f) return 7;
  const size_t nbytes = h_det1.size() * sizeof(DetOut);
  if (std::fwrite(h_det1.data(), 1, nbytes, f) != nbytes) return 8;
  std::fclose(f);
  return verify_invariants(h_inv1, h_inv2, argv[2]);
}
