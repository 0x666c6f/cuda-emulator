#include <cuda.h>
#include <cstdio>

int main() {
  CUdevice dev = 0;
  CUcontext c1 = nullptr, c2 = nullptr, c3 = nullptr, cur = nullptr, popped = nullptr;
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&dev, 0) != CUDA_SUCCESS) return 1;

  // 1. Destroy current context and verify double-destroy returns CUDA_ERROR_CONTEXT_IS_DESTROYED (709)
  if (cuCtxCreate(&c1, nullptr, CU_CTX_SCHED_YIELD, dev) != CUDA_SUCCESS) return 2;
  const int a_dest = int(cuCtxDestroy(c1));
  (void)cuCtxGetCurrent(&cur);
  const int a_dest2 = int(cuCtxDestroy(c1));
  std::printf("destroy_current dest=%d cur_null=%d dest2=%d\n", a_dest, int(cur == nullptr), a_dest2);

  // 2. Pop context off stack, destroy unstacked context, and verify double-destroy returns 709
  if (cuCtxCreate(&c1, nullptr, CU_CTX_SCHED_AUTO, dev) != CUDA_SUCCESS) return 3;
  const int b_pop = int(cuCtxPopCurrent(&popped));
  const int b_dest = int(cuCtxDestroy(c1));
  const int b_dest2 = int(cuCtxDestroy(c1));
  std::printf("destroy_unstacked pop=%d pop_is_c1=%d dest=%d dest2=%d\n",
              b_pop, int(popped == c1), b_dest, b_dest2);

  // 3. Per-context flags, cache config, shared-memory bank width (GB10 fixed 4-byte), limits, priority range
  if (cuCtxCreate(&c2, nullptr, CU_CTX_SCHED_BLOCKING_SYNC, dev) != CUDA_SUCCESS ||
      cuCtxCreate(&c3, nullptr, CU_CTX_SCHED_AUTO, dev) != CUDA_SUCCESS) return 4;

  unsigned int f2 = 999, f3 = 999, f3_after = 999;
  (void)cuCtxSetCurrent(c2);
  CUdevice cur_dev = -1;
  const int r_dev = int(cuCtxGetDevice(&cur_dev));
  const int r_f2 = int(cuCtxGetFlags(&f2));
  (void)cuCtxSetCurrent(c3);
  const int r_f3 = int(cuCtxGetFlags(&f3));
  const int r_setf3 = int(cuCtxSetFlags(CU_CTX_SCHED_SPIN));
  (void)cuCtxGetFlags(&f3_after);
  const int r_setf_bad = int(cuCtxSetFlags(0x80000000u));
  std::printf("ctx_flags r_dev=%d dev=%d r2=%d f2=%u r3=%d f3=%u r_set=%d f3_after=%u r_bad=%d\n",
              r_dev, int(cur_dev), r_f2, f2, r_f3, f3, r_setf3, f3_after, r_setf_bad);

  (void)cuCtxSetCurrent(c2);
  const int r_sc2 = int(cuCtxSetCacheConfig(CU_FUNC_CACHE_PREFER_SHARED));
  const int r_sm2 = int(cuCtxSetSharedMemConfig(CU_SHARED_MEM_CONFIG_EIGHT_BYTE_BANK_SIZE));
  (void)cuCtxSetCurrent(c3);
  CUfunc_cache cc3 = CU_FUNC_CACHE_PREFER_NONE;
  CUsharedconfig sm3 = CU_SHARED_MEM_CONFIG_DEFAULT_BANK_SIZE;
  (void)cuCtxGetCacheConfig(&cc3);
  (void)cuCtxGetSharedMemConfig(&sm3);
  (void)cuCtxSetCurrent(c2);
  CUfunc_cache cc2 = CU_FUNC_CACHE_PREFER_NONE;
  CUsharedconfig sm2 = CU_SHARED_MEM_CONFIG_DEFAULT_BANK_SIZE;
  (void)cuCtxGetCacheConfig(&cc2);
  (void)cuCtxGetSharedMemConfig(&sm2);
  int lp = 99, gp = 99;
  const int r_prio = int(cuCtxGetStreamPriorityRange(&lp, &gp));
  std::printf("ctx_cfg r_sc2=%d r_sm2=%d cc2=%d cc3=%d sm2=%d sm3=%d prio=%d,%d,%d\n",
              r_sc2, r_sm2, int(cc2), int(cc3), int(sm2), int(sm3), r_prio, lp, gp);

  size_t lim2_before = 0, lim2_after = 0, lim3 = 0;
  (void)cuCtxSetCurrent(c2);
  (void)cuCtxGetLimit(&lim2_before, CU_LIMIT_STACK_SIZE);
  const int r_lim2 = int(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 4096));
  (void)cuCtxGetLimit(&lim2_after, CU_LIMIT_STACK_SIZE);
  (void)cuCtxSetCurrent(c3);
  (void)cuCtxGetLimit(&lim3, CU_LIMIT_STACK_SIZE);
  std::printf("ctx_limits before=%zu r_set=%d c2_after=%zu c3=%zu\n",
              lim2_before, r_lim2, lim2_after, lim3);

  // 4. Context-level event record/wait & Driver event query/elapsed-time edge cases
  (void)cuCtxSetCurrent(c2);
  CUevent ev_unrec = nullptr, ev_notime = nullptr, ev_rec = nullptr;
  (void)cuEventCreate(&ev_unrec, CU_EVENT_DEFAULT);
  (void)cuEventCreate(&ev_notime, CU_EVENT_DISABLE_TIMING);
  (void)cuEventCreate(&ev_rec, CU_EVENT_DEFAULT);
  const int r_q_unrec = int(cuEventQuery(ev_unrec));
  float ms = -1.0f;
  const int r_el_unrec = int(cuEventElapsedTime(&ms, ev_unrec, ev_rec));
  const int r_ctx_rec = int(cuCtxRecordEvent(c2, ev_rec));
  const int r_ctx_wait = int(cuCtxWaitEvent(c2, ev_rec));
  const int r_sync = int(cuCtxSynchronize());
  const int r_q_rec = int(cuEventQuery(ev_rec));
  (void)cuEventRecord(ev_notime, nullptr);
  (void)cuEventSynchronize(ev_notime);
  const int r_el_notime = int(cuEventElapsedTime(&ms, ev_rec, ev_notime));
  const int r_el_ok = int(cuEventElapsedTime(&ms, ev_rec, ev_rec));
  std::printf("ctx_events q_unrec=%d el_unrec=%d ctx_rec=%d ctx_wait=%d sync=%d q_rec=%d el_notime=%d el_ok=%d ms_zero=%d\n",
              r_q_unrec, r_el_unrec, r_ctx_rec, r_ctx_wait, r_sync, r_q_rec, r_el_notime, r_el_ok, int(ms == 0.0f));

  (void)cuEventDestroy(ev_unrec);
  (void)cuEventDestroy(ev_notime);
  (void)cuEventDestroy(ev_rec);
  (void)cuCtxDestroy(c3);
  (void)cuCtxDestroy(c2);
  return 0;
}
