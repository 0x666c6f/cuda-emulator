#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {
struct CbState {
  int calls;
  int last_status;
};

void CUDA_CB stream_cb(CUstream, CUresult status, void* userData) {
  auto* st = static_cast<CbState*>(userData);
  st->calls += 1;
  st->last_status = int(status);
}

void CUDA_CB log_cb(void*, cudaLogLevel, char*, size_t) {}
}  // namespace

int main() {
  CUdevice dev = 0;
  CUcontext ctx = nullptr;
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&dev, 0) != CUDA_SUCCESS ||
      cuCtxCreate(&ctx, nullptr, 0, dev) != CUDA_SUCCESS) {
    return 1;
  }

  // 1. Driver Streams: CreateWithPriority, GetFlags, GetPriority, GetId, Query, Attributes, Callback, AttachMem
  int least_p = 0, greatest_p = 0;
  (void)cuCtxGetStreamPriorityRange(&least_p, &greatest_p);
  CUstream s1 = nullptr, s2 = nullptr;
  const int r_s1 = int(cuStreamCreateWithPriority(&s1, CU_STREAM_NON_BLOCKING, greatest_p));
  const int r_s2 = int(cuStreamCreateWithPriority(&s2, CU_STREAM_DEFAULT, least_p));
  unsigned int f1 = 99, f2 = 99;
  int p1 = 99, p2 = 99;
  unsigned long long id1 = 0, id2 = 0;
  const int r_gf1 = int(cuStreamGetFlags(s1, &f1));
  const int r_gf2 = int(cuStreamGetFlags(s2, &f2));
  const int r_gp1 = int(cuStreamGetPriority(s1, &p1));
  const int r_gp2 = int(cuStreamGetPriority(s2, &p2));
  const int r_gid1 = int(cuStreamGetId(s1, &id1));
  const int r_gid2 = int(cuStreamGetId(s2, &id2));
  const int ids_distinct = (id1 != 0 && id2 != 0 && id1 != id2) ? 1 : 0;

  CUstreamAttrValue attr_set{};
  attr_set.syncPolicy = CU_SYNC_POLICY_YIELD;
  const int r_sa = int(cuStreamSetAttribute(s1, CU_STREAM_ATTRIBUTE_SYNCHRONIZATION_POLICY, &attr_set));
  CUstreamAttrValue attr_get{};
  const int r_ga = int(cuStreamGetAttribute(s1, CU_STREAM_ATTRIBUTE_SYNCHRONIZATION_POLICY, &attr_get));
  const int r_ca = int(cuStreamCopyAttributes(s2, s1));
  CUstreamAttrValue attr_get2{};
  (void)cuStreamGetAttribute(s2, CU_STREAM_ATTRIBUTE_SYNCHRONIZATION_POLICY, &attr_get2);

  CbState cbs{0, -1};
  const int r_cb = int(cuStreamAddCallback(s1, stream_cb, &cbs, 0));
  const int r_cb_badflag = int(cuStreamAddCallback(s1, stream_cb, &cbs, 1));
  CUdeviceptr d_man = 0;
  (void)cuMemAllocManaged(&d_man, 4096, CU_MEM_ATTACH_GLOBAL);
  const int r_att = int(cuStreamAttachMemAsync(s1, d_man, 0, CU_MEM_ATTACH_SINGLE));
  const int r_att_badflag = int(cuStreamAttachMemAsync(s1, d_man, 0, 999));
  (void)cuStreamSynchronize(s1);
  const int r_sq = int(cuStreamQuery(s1));
  const int r_rt_sq = int(cudaStreamQuery(reinterpret_cast<cudaStream_t>(s1)));
  std::printf("stream cr=%d,%d fl=%d,%u,%d,%u pr=%d,%d,%d,%d id=%d,%d,%d attr=%d,%d,%d,%d,%d cb=%d,%d,%d,%d att=%d,%d q=%d,%d\n",
              r_s1, r_s2, r_gf1, f1, r_gf2, f2, r_gp1, (p1 == greatest_p ? 1 : 0), r_gp2, (p2 == least_p ? 1 : 0),
              r_gid1, r_gid2, ids_distinct, r_sa, r_ga, int(attr_get.syncPolicy), r_ca, int(attr_get2.syncPolicy),
              r_cb, r_cb_badflag, cbs.calls, cbs.last_status, r_att, r_att_badflag, r_sq, r_rt_sq);

  // 2. Driver & Runtime Events: Record, RecordWithFlags, Query, Synchronize, WaitEvent, ElapsedTime, IPC Event
  CUevent e1 = nullptr, e2 = nullptr, e_notime = nullptr, e_ipc = nullptr;
  (void)cuEventCreate(&e1, CU_EVENT_DEFAULT);
  (void)cuEventCreate(&e2, CU_EVENT_DEFAULT);
  (void)cuEventCreate(&e_notime, CU_EVENT_DISABLE_TIMING);
  (void)cuEventCreate(&e_ipc, CU_EVENT_DISABLE_TIMING | CU_EVENT_INTERPROCESS);

  const int r_er1 = int(cuEventRecord(e1, s1));
  const int r_er2 = int(cuEventRecordWithFlags(e2, s1, CU_EVENT_RECORD_DEFAULT));
  const int r_er_ext_bad = int(cuEventRecordWithFlags(e2, s1, CU_EVENT_RECORD_EXTERNAL));
  const int r_rt_er_ext_bad = int(cudaEventRecordWithFlags(reinterpret_cast<cudaEvent_t>(e2),
                                                           reinterpret_cast<cudaStream_t>(s1),
                                                           cudaEventRecordExternal));
  const int r_we = int(cuStreamWaitEvent(s2, e1, 0));
  const int r_esync = int(cuEventSynchronize(e2));
  const int r_eq = int(cuEventQuery(e2));
  float ms = -1.0f;
  const int r_et = int(cuEventElapsedTime(&ms, e1, e2));
  const int et_nonneg = (ms >= 0.0f) ? 1 : 0;
  float ms_bad = -1.0f;
  (void)cuEventRecord(e_notime, s1);
  (void)cuEventSynchronize(e_notime);
  const int r_et_notime = int(cuEventElapsedTime(&ms_bad, e_notime, e2));

  CUipcEventHandle ipc_eh{};
  const int r_ipc_bad = int(cuIpcGetEventHandle(&ipc_eh, e1));
  const int r_ipc_ok = int(cuIpcGetEventHandle(&ipc_eh, e_ipc));
  CUevent e_opened = nullptr;
  const int r_ipc_open = (r_ipc_ok == 0) ? int(cuIpcOpenEventHandle(&e_opened, ipc_eh)) : -1;
  if (e_opened) (void)cuEventDestroy(e_opened);
  std::printf("event rec=%d,%d,%d,%d wait=%d sync=%d q=%d et=%d,%d,%d ipc=%d,%d,%d\n",
              r_er1, r_er2, r_er_ext_bad, r_rt_er_ext_bad, r_we, r_esync, r_eq,
              r_et, et_nonneg, r_et_notime, r_ipc_bad, r_ipc_ok, r_ipc_open);

  // 3. Stream Capture, CaptureToGraph, CaptureInfo, UpdateCaptureDependencies, ThreadExchangeStreamCaptureMode
  CUstreamCaptureMode mode = CU_STREAM_CAPTURE_MODE_RELAXED;
  const int r_exch1 = int(cuThreadExchangeStreamCaptureMode(&mode));
  const int mode_prev = int(mode);
  const int r_exch2 = int(cuThreadExchangeStreamCaptureMode(&mode));

  CUstreamCaptureStatus cap_st0 = CU_STREAM_CAPTURE_STATUS_ACTIVE;
  const int r_iscap0 = int(cuStreamIsCapturing(s1, &cap_st0));
  const int r_bcap = int(cuStreamBeginCapture(s1, CU_STREAM_CAPTURE_MODE_GLOBAL));
  CUstreamCaptureStatus cap_st1 = CU_STREAM_CAPTURE_STATUS_NONE;
  const int r_iscap1 = int(cuStreamIsCapturing(s1, &cap_st1));
  CUstreamCaptureStatus cap_info_st = CU_STREAM_CAPTURE_STATUS_NONE;
  cuuint64_t cap_id = 0;
  CUgraph cap_g_info = nullptr;
  const CUgraphNode* cap_deps = nullptr;
  size_t num_cap_deps = 99;
  const int r_cinfo = int(cuStreamGetCaptureInfo(s1, &cap_info_st, &cap_id, &cap_g_info, &cap_deps, nullptr, &num_cap_deps));
  const int r_ucd = int(cuStreamUpdateCaptureDependencies(s1, nullptr, nullptr, 0, CU_STREAM_ADD_CAPTURE_DEPENDENCIES));
  const int r_er_ext_cap = int(cuEventRecordWithFlags(e2, s1, CU_EVENT_RECORD_EXTERNAL));
  CUgraph g_cap = nullptr;
  const int r_ecap = int(cuStreamEndCapture(s1, &g_cap));

  // CaptureToGraph (Driver + Runtime)
  CUgraph g_target = nullptr;
  (void)cuGraphCreate(&g_target, 0);
  CUgraphNode n_root = nullptr;
  (void)cuGraphAddEmptyNode(&n_root, g_target, nullptr, 0);
  const int r_bcap2g = int(cuStreamBeginCaptureToGraph(s1, g_target, &n_root, nullptr, 1, CU_STREAM_CAPTURE_MODE_GLOBAL));
  CUgraph g_cap2 = nullptr;
  const int r_ecap2g = int(cuStreamEndCapture(s1, &g_cap2));
  const int cap2_same = (g_cap2 == g_target) ? 1 : 0;

  cudaGraph_t rg_target = nullptr;
  (void)cudaGraphCreate(&rg_target, 0);
  const int r_rt_bcap2g = int(cudaStreamBeginCaptureToGraph(reinterpret_cast<cudaStream_t>(s1), rg_target,
                                                            nullptr, nullptr, 0, cudaStreamCaptureModeGlobal));
  const int r_rt_ucd = int(cudaStreamUpdateCaptureDependencies(reinterpret_cast<cudaStream_t>(s1),
                                                               nullptr, 0, cudaStreamAddCaptureDependencies));
  cudaGraph_t rg_out = nullptr;
  (void)cudaStreamEndCapture(reinterpret_cast<cudaStream_t>(s1), &rg_out);
  std::printf("cap exch=%d,%d,%d is=%d,%d,%d,%d beg=%d info=%d,%d,%d,%zu ucd=%d extcap=%d end=%d c2g=%d,%d,%d rt=%d,%d\n",
              r_exch1, mode_prev, r_exch2, r_iscap0, int(cap_st0), r_iscap1, int(cap_st1),
              r_bcap, r_cinfo, int(cap_info_st), (cap_g_info != nullptr ? 1 : 0), num_cap_deps,
              r_ucd, r_er_ext_cap, r_ecap, r_bcap2g, r_ecap2g, cap2_same, r_rt_bcap2g, r_rt_ucd);

  // 4. Driver & Runtime Graph Event Record / Wait Nodes + Get/Set/ExecSet
  CUgraph ge = nullptr;
  (void)cuGraphCreate(&ge, 0);
  CUgraphNode n_erec = nullptr, n_ewait = nullptr;
  const int r_add_er = int(cuGraphAddEventRecordNode(&n_erec, ge, nullptr, 0, e1));
  const int r_add_ew = int(cuGraphAddEventWaitNode(&n_ewait, ge, &n_erec, 1, e1));
  CUevent ev_got1 = nullptr, ev_got2 = nullptr;
  const int r_ger = int(cuGraphEventRecordNodeGetEvent(n_erec, &ev_got1));
  const int r_gew = int(cuGraphEventWaitNodeGetEvent(n_ewait, &ev_got2));
  const int r_ser = int(cuGraphEventRecordNodeSetEvent(n_erec, e2));
  const int r_sew = int(cuGraphEventWaitNodeSetEvent(n_ewait, e2));
  CUgraphExec ge_exec = nullptr;
  (void)cuGraphInstantiate(&ge_exec, ge, 0);
  const int r_ex_ser = int(cuGraphExecEventRecordNodeSetEvent(ge_exec, n_erec, e1));
  const int r_ex_sew = int(cuGraphExecEventWaitNodeSetEvent(ge_exec, n_ewait, e1));

  cudaEvent_t rt_ev1 = nullptr, rt_ev2 = nullptr;
  const int r_rt_ger = int(cudaGraphEventRecordNodeGetEvent(n_erec, &rt_ev1));
  const int r_rt_gew = int(cudaGraphEventWaitNodeGetEvent(n_ewait, &rt_ev2));
  const int r_rt_ser = int(cudaGraphEventRecordNodeSetEvent(n_erec, reinterpret_cast<cudaEvent_t>(e1)));
  const int r_rt_sew = int(cudaGraphEventWaitNodeSetEvent(n_ewait, reinterpret_cast<cudaEvent_t>(e1)));
  const int r_rt_ex_ser = int(cudaGraphExecEventRecordNodeSetEvent(ge_exec, n_erec, reinterpret_cast<cudaEvent_t>(e2)));
  const int r_rt_ex_sew = int(cudaGraphExecEventWaitNodeSetEvent(ge_exec, n_ewait, reinterpret_cast<cudaEvent_t>(e2)));

  // Runtime Logs Register/Unregister Callback + StreamGetDevResource
  cudaLogsCallbackHandle lcb_h = nullptr;
  const int r_lcb_reg = int(cudaLogsRegisterCallback(log_cb, nullptr, &lcb_h));
  const int r_lcb_unreg = (r_lcb_reg == 0) ? int(cudaLogsUnregisterCallback(lcb_h)) : -1;
  cudaDevResource sres{};
  const int r_sres = int(cudaStreamGetDevResource(reinterpret_cast<cudaStream_t>(s1), &sres, cudaDevResourceTypeSm));
  std::printf("gev cu=%d,%d,%d,%d,%d,%d,%d,%d,%d,%d rt=%d,%d,%d,%d,%d,%d lcb=%d,%d sres=%d\n",
              r_add_er, r_add_ew, r_ger, (ev_got1 == e1 ? 1 : 0), r_gew, (ev_got2 == e1 ? 1 : 0),
              r_ser, r_sew, r_ex_ser, r_ex_sew,
              r_rt_ger, r_rt_gew, r_rt_ser, r_rt_sew, r_rt_ex_ser, r_rt_ex_sew,
              r_lcb_reg, r_lcb_unreg, r_sres);

  (void)cuGraphExecDestroy(ge_exec);
  (void)cuGraphDestroy(ge);
  (void)cudaGraphDestroy(rg_target);
  (void)cuGraphDestroy(g_target);
  if (g_cap) (void)cuGraphDestroy(g_cap);
  (void)cuEventDestroy(e1);
  (void)cuEventDestroy(e2);
  (void)cuEventDestroy(e_notime);
  (void)cuEventDestroy(e_ipc);
  (void)cuMemFree(d_man);
  (void)cuStreamDestroy(s1);
  (void)cuStreamDestroy(s2);
  (void)cuCtxDestroy(ctx);
  return 0;
}
