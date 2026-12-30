/* Unit tests for PR 3 Runtime API: CUDA Graphs, Stream Capture, Batch Memcpy,
 * Atomic Capabilities, RDMA Flush, GraphMem Attributes, User Objects, and C++ symbol templates. */
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                                           \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                         \
      return 1;                                                                               \
    }                                                                                         \
  } while (0)

__device__ uint32_t g_rt_graph_sym[16];

struct CbState {
  int count;
  int sum;
};

static void CUDART_CB cb_inc(void* p) {
  CbState* s = static_cast<CbState*>(p);
  s->count += 1;
  s->sum += 13;
}

static int g_uo_hits = 0;
static void CUDART_CB uo_free_cb(void* p) {
  g_uo_hits += *static_cast<int*>(p);
}

int main() {
  CHECK(cudaSetDevice(0) == cudaSuccess);

  // 1. Device valid devices, RDMA flush, atomic capabilities
  int devs[1] = {0};
  CHECK(cudaSetValidDevices(devs, 1) == cudaSuccess);
  CHECK(cudaSetValidDevices(nullptr, 1) == cudaErrorInvalidValue);
  int bad_dev[1] = {3};
  CHECK(cudaSetValidDevices(bad_dev, 1) == cudaErrorInvalidDevice);

  CHECK(cudaDeviceFlushGPUDirectRDMAWrites(
            cudaFlushGPUDirectRDMAWritesTargetCurrentDevice, cudaFlushGPUDirectRDMAWritesToOwner) == cudaSuccess);
  CHECK(cudaDeviceFlushGPUDirectRDMAWrites(
            cudaFlushGPUDirectRDMAWritesTargetCurrentDevice, cudaFlushGPUDirectRDMAWritesToAllDevices) == cudaSuccess);
  CHECK(cudaDeviceFlushGPUDirectRDMAWrites(
            cudaFlushGPUDirectRDMAWritesTargetCurrentDevice, static_cast<enum cudaFlushGPUDirectRDMAWritesScope>(99)) == cudaErrorInvalidValue);

  enum cudaAtomicOperation ops[3] = {
      cudaAtomicOperationIntegerAdd, cudaAtomicOperationCAS, cudaAtomicOperationFloatAdd};
  unsigned int caps[3] = {7, 7, 7};
  CHECK(cudaDeviceGetHostAtomicCapabilities(caps, ops, 3, 0) == cudaSuccess);
  CHECK(caps[0] == 0u && caps[1] == 0u && caps[2] == 0u);
  CHECK(cudaDeviceGetHostAtomicCapabilities(caps, ops, 3, 1) == cudaErrorInvalidDevice);
  CHECK(cudaDeviceGetP2PAtomicCapabilities(caps, ops, 3, 0, 0) == cudaErrorInvalidDevice);
  CHECK(cudaDeviceGetP2PAtomicCapabilities(caps, ops, 3, 0, 1) == cudaErrorInvalidDevice);

  // 2. Batch memcpy, 3D batch memcpy (incl. fail-closed array), MemcpyWithAttributes, Prefetch/Discard/Location, LaunchHostFunc_v2
  cudaStream_t s1 = nullptr, s2 = nullptr;
  CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking) == cudaSuccess);
  CHECK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking) == cudaSuccess);

  void *d1 = nullptr, *d2 = nullptr, *m1 = nullptr, *hp = nullptr;
  CHECK(cudaMalloc(&d1, 256) == cudaSuccess);
  CHECK(cudaMalloc(&d2, 256) == cudaSuccess);
  CHECK(cudaMallocManaged(&m1, 4096) == cudaSuccess);
  CHECK(cudaMallocHost(&hp, 256) == cudaSuccess);

  uint8_t src_b[64], dst_b[64];
  for (int i = 0; i < 64; ++i) { src_b[i] = static_cast<uint8_t>(i ^ 0x5A); dst_b[i] = 0; }
  void* dsts[2] = {d1, dst_b};
  const void* srcs[2] = {src_b, d1};
  size_t szs[2] = {64, 64};
  struct cudaMemcpyAttributes ma;
  memset(&ma, 0, sizeof(ma));
  ma.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  size_t idx0 = 0;
  CHECK(cudaMemcpyBatchAsync(dsts, srcs, szs, 2, &ma, &idx0, 1, s1) == cudaSuccess);
  CHECK(memcmp(src_b, dst_b, 64) == 0);

  memset(dst_b, 0, 64);
  CHECK(cudaMemcpyWithAttributesAsync(d2, src_b, 64, &ma, s1) == cudaSuccess);
  CHECK(cudaMemcpyWithAttributesAsync(dst_b, d2, 64, &ma, s1) == cudaSuccess);
  CHECK(memcmp(src_b, dst_b, 64) == 0);

  // 3D batch memcpy (linear pointer succeeds; array fails closed with NotSupported)
  uint8_t s3d[32], d3d[32];
  for (int i = 0; i < 32; ++i) { s3d[i] = static_cast<uint8_t>(i + 1); d3d[i] = 0; }
  struct cudaMemcpy3DBatchOp op3d;
  memset(&op3d, 0, sizeof(op3d));
  op3d.src.type = cudaMemcpyOperandTypePointer; op3d.src.op.ptr.ptr = s3d; op3d.src.op.ptr.rowLength = 8; op3d.src.op.ptr.layerHeight = 2;
  op3d.dst.type = cudaMemcpyOperandTypePointer; op3d.dst.op.ptr.ptr = d3d; op3d.dst.op.ptr.rowLength = 8; op3d.dst.op.ptr.layerHeight = 2;
  op3d.extent = make_cudaExtent(8, 2, 2);
  op3d.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  CHECK(cudaMemcpy3DBatchAsync(1, &op3d, 0, s1) == cudaSuccess);
  CHECK(memcmp(s3d, d3d, 32) == 0);
  memset(d3d, 0, 32);
  CHECK(cudaMemcpy3DWithAttributesAsync(&op3d, 0, s1) == cudaSuccess);
  CHECK(memcmp(s3d, d3d, 32) == 0);

  struct cudaMemcpy3DBatchOp op3d_arr = op3d;
  op3d_arr.src.type = cudaMemcpyOperandTypeArray;
  CHECK(cudaMemcpy3DBatchAsync(1, &op3d_arr, 0, s1) == cudaErrorNotSupported);

  // Managed prefetch/discard/location info
  void* mptrs[1] = {m1};
  size_t mszs[1] = {4096};
  struct cudaMemLocation loc_dev = {cudaMemLocationTypeDevice, 0};
  struct cudaMemLocation loc_host = {cudaMemLocationTypeHost, 0};
  struct cudaMemLocation loc_out = {cudaMemLocationTypeInvalid, -1};
  CHECK(cudaMemPrefetchBatchAsync(mptrs, mszs, 1, &loc_host, &idx0, 1, 0, s1) == cudaSuccess);
  CHECK(cudaMemGetLocationInfo(m1, 4096, 4096, 4096, &loc_out) == cudaSuccess);
  CHECK(loc_out.type == cudaMemLocationTypeHost);
  CHECK(cudaMemDiscardBatchAsync(mptrs, mszs, 1, 0, s1) == cudaSuccess);
  CHECK(cudaMemDiscardAndPrefetchBatchAsync(mptrs, mszs, 1, &loc_dev, &idx0, 1, 0, s1) == cudaSuccess);
  CHECK(cudaMemGetLocationInfo(m1, 4096, 4096, 4096, &loc_out) == cudaSuccess);
  CHECK(loc_out.type == cudaMemLocationTypeDevice && loc_out.id == 0);
  CHECK(cudaMemGetLocationInfo(hp, 256, 256, 256, &loc_out) == cudaSuccess);
  CHECK(loc_out.type == cudaMemLocationTypeHost);

  CbState cbs{0, 0};
  CHECK(cudaLaunchHostFunc_v2(s1, cb_inc, &cbs, cudaHostTaskBlocking) == cudaSuccess);
  CHECK(cbs.count == 1 && cbs.sum == 13);
  CHECK(cudaLaunchHostFunc_v2(s1, cb_inc, &cbs, 99u) == cudaErrorInvalidValue);

  // 3. Explicit Graphs: every node type, getters/setters, C++ symbol templates, AddNode/GetParams/SetParams/ExecNodeSetParams, UserObjects
  cudaGraph_t g = nullptr;
  CHECK(cudaGraphCreate(&g, 0) == cudaSuccess);
  unsigned int gid = 0;
  CHECK(cudaGraphGetId(g, &gid) == cudaSuccess && gid > 0);

  cudaGraphNode_t n_empty = nullptr, n_ms = nullptr, n_mc3d = nullptr, n_tosym = nullptr, n_fromsym = nullptr;
  cudaGraphNode_t n_host = nullptr, n_evr = nullptr, n_evw = nullptr, n_alloc = nullptr, n_free = nullptr, n_gen = nullptr;

  CHECK(cudaGraphAddEmptyNode(&n_empty, g, nullptr, 0) == cudaSuccess);
  cudaGraph_t cont = nullptr;
  unsigned int lid = 0;
  unsigned long long tid = 0;
  CHECK(cudaGraphNodeGetContainingGraph(n_empty, &cont) == cudaSuccess && cont == g);
  CHECK(cudaGraphNodeGetLocalId(n_empty, &lid) == cudaSuccess && lid > 0);
  CHECK(cudaGraphNodeGetToolsId(n_empty, &tid) == cudaSuccess && tid > 0);

  struct cudaMemsetParams msp;
  memset(&msp, 0, sizeof(msp));
  msp.dst = d1; msp.pitch = 64; msp.value = 0x11223344u; msp.elementSize = 4; msp.width = 16; msp.height = 1;
  CHECK(cudaGraphAddMemsetNode(&n_ms, g, &n_empty, 1, &msp) == cudaSuccess);
  struct cudaMemsetParams msp_out;
  memset(&msp_out, 0, sizeof(msp_out));
  CHECK(cudaGraphMemsetNodeGetParams(n_ms, &msp_out) == cudaSuccess && msp_out.value == 0x11223344u);

  uint32_t h3d[16] = {0};
  struct cudaMemcpy3DParms cp3d;
  memset(&cp3d, 0, sizeof(cp3d));
  cp3d.srcPtr = make_cudaPitchedPtr(d1, 64, 64, 1);
  cp3d.dstPtr = make_cudaPitchedPtr(h3d, 64, 64, 1);
  cp3d.extent = make_cudaExtent(64, 1, 1);
  cp3d.kind = cudaMemcpyDeviceToHost;
  CHECK(cudaGraphAddMemcpyNode(&n_mc3d, g, &n_ms, 1, &cp3d) == cudaSuccess);
  struct cudaMemcpy3DParms cp3d_out;
  memset(&cp3d_out, 0, sizeof(cp3d_out));
  CHECK(cudaGraphMemcpyNodeGetParams(n_mc3d, &cp3d_out) == cudaSuccess && cp3d_out.extent.width == 64);
  CHECK(cudaGraphMemcpyNodeSetParams(n_mc3d, &cp3d) == cudaSuccess);

  // C++ typed symbol graph templates + out-of-bounds guard
  uint32_t sym_in[16], sym_out[16];
  for (int i = 0; i < 16; ++i) { sym_in[i] = 0x9000u + static_cast<uint32_t>(i); sym_out[i] = 0; }
  CHECK(cudaGraphAddMemcpyNodeToSymbol(&n_tosym, g, &n_mc3d, 1, g_rt_graph_sym, sym_in, sizeof(sym_in), 0, cudaMemcpyHostToDevice) == cudaSuccess);
  CHECK(cudaGraphAddMemcpyNodeFromSymbol(&n_fromsym, g, &n_tosym, 1, sym_out, g_rt_graph_sym, sizeof(sym_out), 0, cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(cudaGraphMemcpyNodeSetParamsToSymbol(n_tosym, g_rt_graph_sym, sym_in, sizeof(sym_in), 0, cudaMemcpyHostToDevice) == cudaSuccess);
  CHECK(cudaGraphMemcpyNodeSetParamsFromSymbol(n_fromsym, sym_out, g_rt_graph_sym, sizeof(sym_out), 0, cudaMemcpyDeviceToHost) == cudaSuccess);
  // Out-of-bounds offset rejected via static_cast<const void*>(nullptr) without recursion!
  CHECK(cudaGraphMemcpyNodeSetParamsToSymbol(n_tosym, g_rt_graph_sym, sym_in, 4, sizeof(g_rt_graph_sym), cudaMemcpyHostToDevice) == cudaErrorInvalidSymbol);

  struct cudaHostNodeParams hnp = {cb_inc, &cbs};
  CHECK(cudaGraphAddHostNode(&n_host, g, &n_fromsym, 1, &hnp) == cudaSuccess);
  struct cudaHostNodeParams hnp_out = {nullptr, nullptr};
  CHECK(cudaGraphHostNodeGetParams(n_host, &hnp_out) == cudaSuccess && hnp_out.fn == cb_inc);
  CHECK(cudaGraphHostNodeSetParams(n_host, &hnp) == cudaSuccess);

  cudaEvent_t ev = nullptr;
  CHECK(cudaEventCreate(&ev) == cudaSuccess);
  CHECK(cudaGraphAddEventRecordNode(&n_evr, g, &n_host, 1, ev) == cudaSuccess);
  cudaEvent_t ev_out = nullptr;
  CHECK(cudaGraphEventRecordNodeGetEvent(n_evr, &ev_out) == cudaSuccess && ev_out == ev);
  CHECK(cudaGraphEventRecordNodeSetEvent(n_evr, ev) == cudaSuccess);
  CHECK(cudaGraphAddEventWaitNode(&n_evw, g, &n_evr, 1, ev) == cudaSuccess);
  ev_out = nullptr;
  CHECK(cudaGraphEventWaitNodeGetEvent(n_evw, &ev_out) == cudaSuccess && ev_out == ev);
  CHECK(cudaGraphEventWaitNodeSetEvent(n_evw, ev) == cudaSuccess);

  // Unified cudaGraphAddNode / GetParams / SetParams
  struct cudaGraphNodeParams np{};
  memset(&np, 0, sizeof(np));
  np.type = cudaGraphNodeTypeEmpty;
  CHECK(cudaGraphAddNode(&n_gen, g, &n_evw, nullptr, 1, &np) == cudaSuccess);
  struct cudaGraphNodeParams np_out{};
  memset(&np_out, 0, sizeof(np_out));
  CHECK(cudaGraphNodeGetParams(n_gen, &np_out) == cudaSuccess && np_out.type == cudaGraphNodeTypeEmpty);
  // Unsupported node type fails closed
  np.type = cudaGraphNodeTypeConditional;
  cudaGraphNode_t n_unsup = nullptr;
  CHECK(cudaGraphAddNode(&n_unsup, g, nullptr, nullptr, 0, &np) == cudaErrorInvalidValue);  // no handle

  // Dependencies / DependentNodes introspection
  size_t dep_n = 0, depn_n = 0;
  CHECK(cudaGraphNodeGetDependencies(n_ms, nullptr, nullptr, &dep_n) == cudaSuccess && dep_n == 1);
  CHECK(cudaGraphNodeGetDependentNodes(n_empty, nullptr, nullptr, &depn_n) == cudaSuccess && depn_n == 1);
  cudaGraphNode_t dep_buf[2];
  CHECK(cudaGraphNodeGetDependencies(n_ms, dep_buf, nullptr, &dep_n) == cudaSuccess && dep_buf[0] == n_empty);
  CHECK(cudaGraphNodeGetDependentNodes(n_empty, dep_buf, nullptr, &depn_n) == cudaSuccess && dep_buf[0] == n_ms);

  // MemAlloc + MemFree + GetParams
  struct cudaMemAllocNodeParams ap;
  memset(&ap, 0, sizeof(ap));
  ap.poolProps.allocType = cudaMemAllocationTypePinned;
  ap.poolProps.location = loc_dev;
  ap.bytesize = 2048;
  CHECK(cudaGraphAddMemAllocNode(&n_alloc, g, &n_gen, 1, &ap) == cudaSuccess && ap.dptr != nullptr);
  struct cudaMemAllocNodeParams ap_out;
  memset(&ap_out, 0, sizeof(ap_out));
  CHECK(cudaGraphMemAllocNodeGetParams(n_alloc, &ap_out) == cudaSuccess && ap_out.dptr == ap.dptr && ap_out.bytesize == 2048);
  CHECK(cudaGraphAddMemFreeNode(&n_free, g, &n_alloc, 1, ap.dptr) == cudaSuccess);
  void* free_out = nullptr;
  CHECK(cudaGraphMemFreeNodeGetParams(n_free, &free_out) == cudaSuccess && free_out == ap.dptr);

  // InstantiateWithFlags, launch, Exec*SetParams, ExecGetId
  cudaGraphExec_t ge = nullptr;
  CHECK(cudaGraphInstantiateWithFlags(&ge, g, cudaGraphInstantiateFlagAutoFreeOnLaunch) == cudaSuccess);
  unsigned int egid = 0;
  CHECK(cudaGraphExecGetId(ge, &egid) == cudaSuccess && egid > 0);
  CHECK(cudaGraphLaunch(ge, s1) == cudaSuccess);
  CHECK(h3d[0] == 0x11223344u && sym_out[15] == 0x900Fu && cbs.count == 2);

  // Exec symbol & node setters
  uint32_t sym_in2[16];
  for (int i = 0; i < 16; ++i) sym_in2[i] = 0xA000u + static_cast<uint32_t>(i);
  CHECK(cudaGraphExecMemcpyNodeSetParamsToSymbol(ge, n_tosym, g_rt_graph_sym, sym_in2, sizeof(sym_in2), 0, cudaMemcpyHostToDevice) == cudaSuccess);
  CHECK(cudaGraphExecMemcpyNodeSetParamsFromSymbol(ge, n_fromsym, sym_out, g_rt_graph_sym, sizeof(sym_out), 0, cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(cudaGraphExecMemcpyNodeSetParams(ge, n_mc3d, &cp3d) == cudaSuccess);
  CHECK(cudaGraphExecHostNodeSetParams(ge, n_host, &hnp) == cudaSuccess);
  CHECK(cudaGraphExecEventRecordNodeSetEvent(ge, n_evr, ev) == cudaSuccess);
  CHECK(cudaGraphExecEventWaitNodeSetEvent(ge, n_evw, ev) == cudaSuccess);
  memset(&np, 0, sizeof(np));
  np.type = cudaGraphNodeTypeMemset;
  np.memset.dst = d1; np.memset.pitch = 64; np.memset.value = 0x55AA55AAu; np.memset.elementSize = 4; np.memset.width = 16; np.memset.height = 1;
  CHECK(cudaGraphExecNodeSetParams(ge, n_ms, &np) == cudaSuccess);
  CHECK(cudaGraphLaunch(ge, s1) == cudaSuccess);
  CHECK(h3d[0] == 0x55AA55AAu && sym_out[0] == 0xA000u && cbs.count == 3);

  // 4. StreamBeginCaptureToGraph + UpdateCaptureDependencies + UserObject retain/release
  cudaGraph_t ext_g = nullptr;
  CHECK(cudaGraphCreate(&ext_g, 0) == cudaSuccess);
  cudaGraphNode_t ext_root = nullptr;
  CHECK(cudaGraphAddEmptyNode(&ext_root, ext_g, nullptr, 0) == cudaSuccess);
  CHECK(cudaStreamBeginCaptureToGraph(s2, ext_g, &ext_root, nullptr, 1, cudaStreamCaptureModeRelaxed) == cudaSuccess);
  enum cudaStreamCaptureStatus st_cap = cudaStreamCaptureStatusNone;
  CHECK(cudaStreamIsCapturing(s2, &st_cap) == cudaSuccess && st_cap == cudaStreamCaptureStatusActive);
  CHECK(cudaStreamUpdateCaptureDependencies(s2, &ext_root, nullptr, 1, cudaStreamSetCaptureDependencies) == cudaSuccess);
  CHECK(cudaMemsetAsync(d2, 0x7E, 64, s2) == cudaSuccess);
  cudaGraph_t ext_out = nullptr;
  CHECK(cudaStreamEndCapture(s2, &ext_out) == cudaSuccess && ext_out == ext_g);
  CHECK(cudaStreamIsCapturing(s2, &st_cap) == cudaSuccess && st_cap == cudaStreamCaptureStatusNone);
  size_t ext_n = 0;
  CHECK(cudaGraphGetNodes(ext_g, nullptr, &ext_n) == cudaSuccess && ext_n == 2);

  int uo_v = 11;
  cudaUserObject_t uo = nullptr;
  CHECK(cudaUserObjectCreate(&uo, &uo_v, uo_free_cb, 1, cudaUserObjectNoDestructorSync) == cudaSuccess);
  CHECK(cudaUserObjectRetain(uo, 1) == cudaSuccess);
  CHECK(cudaGraphRetainUserObject(ext_g, uo, 1, 0) == cudaSuccess);
  CHECK(cudaGraphReleaseUserObject(ext_g, uo, 1) == cudaSuccess);
  CHECK(g_uo_hits == 0);
  CHECK(cudaUserObjectRelease(uo, 2) == cudaSuccess);
  CHECK(g_uo_hits == 11);

  CHECK(cudaGraphExecDestroy(ge) == cudaSuccess);
  CHECK(cudaGraphDestroy(g) == cudaSuccess);
  CHECK(cudaGraphDestroy(ext_g) == cudaSuccess);
  CHECK(cudaEventDestroy(ev) == cudaSuccess);
  CHECK(cudaStreamDestroy(s1) == cudaSuccess);
  CHECK(cudaStreamDestroy(s2) == cudaSuccess);
  CHECK(cudaFree(d1) == cudaSuccess);
  CHECK(cudaFree(d2) == cudaSuccess);
  CHECK(cudaFree(m1) == cudaSuccess);
  CHECK(cudaFreeHost(hp) == cudaSuccess);

  printf("runtime_api_graphs_check: PASS\n");
  return 0;
}
