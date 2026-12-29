/* Unit tests for PR 3 Driver API: Driver Graphs, Stream Capture, BatchMemOp Nodes,
 * Batch Memcpy, Atomic Capabilities, Context Attach/ExecAffinity, and cuGetProcAddress_v2. */
#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(cond)                                                                           \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                         \
      return 1;                                                                               \
    }                                                                                         \
  } while (0)

static int g_drv_host_hits = 0;
static void CUDA_CB drv_host_fn(void* p) { g_drv_host_hits += *static_cast<int*>(p); }

static int g_drv_uo_hits = 0;
static void CUDA_CB drv_uo_destroy(void* p) { g_drv_uo_hits += *static_cast<int*>(p); }

int main() {
  // Pre-cuInit gating
  CUgraph g0 = nullptr;
  CHECK(cuGraphCreate(&g0, 0) == CUDA_ERROR_NOT_INITIALIZED);

  CHECK(cuInit(0) == CUDA_SUCCESS);
  CUcontext pctx = nullptr;
  CHECK(cuDevicePrimaryCtxRetain(&pctx, 0) == CUDA_SUCCESS);
  CHECK(cuCtxSetCurrent(pctx) == CUDA_SUCCESS);

  // 1. Context attach/detach/execAffinity, Device caps/Luid/Tex1DMaxWidth/RDMA flush/GraphMem
  CUcontext att = nullptr;
  CHECK(cuCtxAttach(&att, 0) == CUDA_SUCCESS && att == pctx);
  CHECK(cuCtxAttach(&att, 1) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuCtxDetach(att) == CUDA_SUCCESS);

  CUexecAffinityParam aff;
  memset(&aff, 0, sizeof(aff));
  CHECK(cuCtxGetExecAffinity(&aff, CU_EXEC_AFFINITY_TYPE_SM_COUNT) == CUDA_SUCCESS);
  CHECK(aff.param.smCount.val == 48u);
  int aff_sup = -1;
  CHECK(cuDeviceGetExecAffinitySupport(&aff_sup, CU_EXEC_AFFINITY_TYPE_SM_COUNT, 0) == CUDA_SUCCESS && aff_sup == 0);

  char luid[8] = {0};
  unsigned int nm = 0;
  CHECK(cuDeviceGetLuid(luid, &nm, 0) == CUDA_ERROR_NOT_SUPPORTED);
  size_t maxw = 0;
  CHECK(cuDeviceGetTexture1DLinearMaxWidth(&maxw, CU_AD_FORMAT_FLOAT, 1, 0) == CUDA_SUCCESS && maxw == 1073741824u);
  CHECK(cuFlushGPUDirectRDMAWrites(CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
                                   CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER) == CUDA_SUCCESS);

  CUatomicOperation ops[2] = {CU_ATOMIC_OPERATION_INTEGER_ADD, CU_ATOMIC_OPERATION_CAS};
  unsigned int caps[2] = {9, 9};
  CHECK(cuDeviceGetHostAtomicCapabilities(caps, ops, 2, 0) == CUDA_SUCCESS && caps[0] == 0 && caps[1] == 0);
  CHECK(cuDeviceGetP2PAtomicCapabilities(caps, ops, 2, 0, 0) == CUDA_ERROR_INVALID_DEVICE);

  uint64_t gmv = 999, zero = 0, nz = 123;
  CHECK(cuDeviceGetGraphMemAttribute(0, CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT, &gmv) == CUDA_SUCCESS && gmv == 0);
  CHECK(cuDeviceSetGraphMemAttribute(0, CU_GRAPH_MEM_ATTR_USED_MEM_HIGH, &nz) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuDeviceSetGraphMemAttribute(0, CU_GRAPH_MEM_ATTR_USED_MEM_HIGH, &zero) == CUDA_SUCCESS);
  CHECK(cuDeviceGraphMemTrim(0) == CUDA_SUCCESS);

  // 2. Driver Batch Memcpy + 3D Batch Memcpy + Managed Batch Prefetch/Discard/Location
  CUstream s1 = nullptr;
  CHECK(cuStreamCreate(&s1, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS);
  CUdeviceptr d1 = 0, d2 = 0, m1 = 0;
  CHECK(cuMemAlloc(&d1, 256) == CUDA_SUCCESS);
  CHECK(cuMemAlloc(&d2, 256) == CUDA_SUCCESS);
  CHECK(cuMemAllocManaged(&m1, 4096, CU_MEM_ATTACH_GLOBAL) == CUDA_SUCCESS);

  uint8_t h_in[64], h_out[64];
  for (int i = 0; i < 64; ++i) { h_in[i] = static_cast<uint8_t>(i * 3 + 7); h_out[i] = 0; }
  CUdeviceptr bdst[2] = {d1, static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(h_out))};
  CUdeviceptr bsrc[2] = {static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(h_in)), d1};
  size_t bsz[2] = {64, 64};
  CUmemcpyAttributes attr;
  memset(&attr, 0, sizeof(attr));
  attr.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
  size_t idx0 = 0;
  CHECK(cuMemcpyBatchAsync(bdst, bsrc, bsz, 2, &attr, &idx0, 1, s1) == CUDA_SUCCESS);
  CHECK(memcmp(h_in, h_out, 64) == 0);

  memset(h_out, 0, 64);
  CHECK(cuMemcpyWithAttributesAsync(d2, static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(h_in)), 64, &attr, s1) == CUDA_SUCCESS);
  CHECK(cuMemcpyWithAttributesAsync(static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(h_out)), d2, 64, &attr, s1) == CUDA_SUCCESS);
  CHECK(memcmp(h_in, h_out, 64) == 0);

  uint8_t s3d[32], d3d[32];
  for (int i = 0; i < 32; ++i) { s3d[i] = static_cast<uint8_t>(255 - i); d3d[i] = 0; }
  CUDA_MEMCPY3D_BATCH_OP bop;
  memset(&bop, 0, sizeof(bop));
  bop.src.type = CU_MEMCPY_OPERAND_TYPE_POINTER; bop.src.op.ptr.ptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(s3d));
  bop.src.op.ptr.rowLength = 8; bop.src.op.ptr.layerHeight = 2;
  bop.dst.type = CU_MEMCPY_OPERAND_TYPE_POINTER; bop.dst.op.ptr.ptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(d3d));
  bop.dst.op.ptr.rowLength = 8; bop.dst.op.ptr.layerHeight = 2;
  bop.extent = {8, 2, 2};
  bop.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
  CHECK(cuMemcpy3DBatchAsync(1, &bop, 0, s1) == CUDA_SUCCESS);
  CHECK(memcmp(s3d, d3d, 32) == 0);
  memset(d3d, 0, 32);
  CHECK(cuMemcpy3DWithAttributesAsync(&bop, 0, s1) == CUDA_SUCCESS);
  CHECK(memcmp(s3d, d3d, 32) == 0);

  CUmemLocation loc_dev = {CU_MEM_LOCATION_TYPE_DEVICE, 0};
  CUmemLocation loc_out = {CU_MEM_LOCATION_TYPE_INVALID, -1};
  size_t msz = 4096;
  CHECK(cuMemPrefetchBatchAsync(&m1, &msz, 1, &loc_dev, &idx0, 1, 0, s1) == CUDA_SUCCESS);
  CHECK(cuMemDiscardBatchAsync(&m1, &msz, 1, 0, s1) == CUDA_SUCCESS);
  CHECK(cuMemDiscardAndPrefetchBatchAsync(&m1, &msz, 1, &loc_dev, &idx0, 1, 0, s1) == CUDA_SUCCESS);
  CHECK(cuMemGetLocationInfo(m1, 4096, 4096, 4096, &loc_out) == CUDA_SUCCESS);
  CHECK(loc_out.type == CU_MEM_LOCATION_TYPE_DEVICE && loc_out.id == 0);

  // 3. Driver Graph + BatchMemOp Node + Unified AddNode/GetParams/SetParams/ExecNodeSetParams + Clone + Update + DOT
  CUgraph g = nullptr, child = nullptr, gclone = nullptr;
  CHECK(cuGraphCreate(&g, 0) == CUDA_SUCCESS);
  CHECK(cuGraphCreate(&child, 0) == CUDA_SUCCESS);
  unsigned int gid = 0;
  CHECK(cuGraphGetId(g, &gid) == CUDA_SUCCESS && gid > 0);

  CUgraphNode n_empty = nullptr, n_ms = nullptr, n_mo = nullptr, n_mc = nullptr, n_host = nullptr;
  CUgraphNode n_child = nullptr, n_evr = nullptr, n_evw = nullptr, n_gen = nullptr;
  CHECK(cuGraphAddEmptyNode(&n_empty, g, nullptr, 0) == CUDA_SUCCESS);

  CUDA_MEMSET_NODE_PARAMS dmsp;
  memset(&dmsp, 0, sizeof(dmsp));
  dmsp.dst = d1; dmsp.pitch = 64; dmsp.value = 0x10203040u; dmsp.elementSize = 4; dmsp.width = 16; dmsp.height = 1;
  CHECK(cuGraphAddMemsetNode(&n_ms, g, &n_empty, 1, &dmsp, pctx) == CUDA_SUCCESS);
  CUDA_MEMSET_NODE_PARAMS dmsp_out;
  CHECK(cuGraphMemsetNodeGetParams(n_ms, &dmsp_out) == CUDA_SUCCESS && dmsp_out.value == 0x10203040u);
  CHECK(cuGraphMemsetNodeSetParams(n_ms, &dmsp) == CUDA_SUCCESS);

  CUstreamBatchMemOpParams bops[2];
  memset(bops, 0, sizeof(bops));
  bops[0].atomicReduction.operation = CU_STREAM_MEM_OP_ATOMIC_REDUCTION;
  bops[0].atomicReduction.address = d1;
  bops[0].atomicReduction.value = 5u;
  bops[0].atomicReduction.reductionOp = CU_STREAM_ATOMIC_REDUCTION_OP_ADD;
  bops[0].atomicReduction.dataType = CU_STREAM_ATOMIC_REDUCTION_UNSIGNED_32;
  bops[1].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
  bops[1].waitValue.address = d1;
  bops[1].waitValue.value = 0x10203045u;
  bops[1].waitValue.flags = CU_STREAM_WAIT_VALUE_EQ;
  CUDA_BATCH_MEM_OP_NODE_PARAMS bmnp = {pctx, 2, bops, 0};
  CHECK(cuGraphAddBatchMemOpNode(&n_mo, g, &n_ms, 1, &bmnp) == CUDA_SUCCESS);
  CUDA_BATCH_MEM_OP_NODE_PARAMS bmnp_out;
  CHECK(cuGraphBatchMemOpNodeGetParams(n_mo, &bmnp_out) == CUDA_SUCCESS && bmnp_out.count == 2);
  CHECK(cuGraphBatchMemOpNodeSetParams(n_mo, &bmnp) == CUDA_SUCCESS);

  uint32_t out_words[16] = {0};
  CUDA_MEMCPY3D c3;
  memset(&c3, 0, sizeof(c3));
  c3.srcMemoryType = CU_MEMORYTYPE_DEVICE; c3.srcDevice = d1; c3.srcPitch = 64; c3.srcHeight = 1;
  c3.dstMemoryType = CU_MEMORYTYPE_HOST; c3.dstHost = out_words; c3.dstPitch = 64; c3.dstHeight = 1;
  c3.WidthInBytes = 64; c3.Height = 1; c3.Depth = 1;
  CHECK(cuGraphAddMemcpyNode(&n_mc, g, &n_mo, 1, &c3, pctx) == CUDA_SUCCESS);
  CUDA_MEMCPY3D c3_out;
  CHECK(cuGraphMemcpyNodeGetParams(n_mc, &c3_out) == CUDA_SUCCESS && c3_out.WidthInBytes == 64);
  CHECK(cuGraphMemcpyNodeSetParams(n_mc, &c3) == CUDA_SUCCESS);

  int hval = 21;
  CUDA_HOST_NODE_PARAMS dhp = {drv_host_fn, &hval};
  CHECK(cuGraphAddHostNode(&n_host, g, &n_mc, 1, &dhp) == CUDA_SUCCESS);
  CUDA_HOST_NODE_PARAMS dhp_out;
  CHECK(cuGraphHostNodeGetParams(n_host, &dhp_out) == CUDA_SUCCESS && dhp_out.fn == drv_host_fn);
  CHECK(cuGraphHostNodeSetParams(n_host, &dhp) == CUDA_SUCCESS);

  CUgraphNode cn = nullptr;
  int cval = 100;
  CUDA_HOST_NODE_PARAMS chp = {drv_host_fn, &cval};
  CHECK(cuGraphAddHostNode(&cn, child, nullptr, 0, &chp) == CUDA_SUCCESS);
  CHECK(cuGraphAddChildGraphNode(&n_child, g, &n_host, 1, child) == CUDA_SUCCESS);
  CUgraph got_child = nullptr;
  CHECK(cuGraphChildGraphNodeGetGraph(n_child, &got_child) == CUDA_SUCCESS && got_child != child);

  CUevent ev = nullptr;
  CHECK(cuEventCreate(&ev, CU_EVENT_DEFAULT) == CUDA_SUCCESS);
  CHECK(cuGraphAddEventRecordNode(&n_evr, g, &n_child, 1, ev) == CUDA_SUCCESS);
  CUevent ev_out = nullptr;
  CHECK(cuGraphEventRecordNodeGetEvent(n_evr, &ev_out) == CUDA_SUCCESS && ev_out == ev);
  CHECK(cuGraphEventRecordNodeSetEvent(n_evr, ev) == CUDA_SUCCESS);
  CHECK(cuGraphAddEventWaitNode(&n_evw, g, &n_evr, 1, ev) == CUDA_SUCCESS);
  CHECK(cuGraphEventWaitNodeGetEvent(n_evw, &ev_out) == CUDA_SUCCESS && ev_out == ev);
  CHECK(cuGraphEventWaitNodeSetEvent(n_evw, ev) == CUDA_SUCCESS);

  // Unified cuGraphAddNode + GetParams + SetParams
  CUgraphNodeParams gnp;
  memset(&gnp, 0, sizeof(gnp));
  gnp.type = CU_GRAPH_NODE_TYPE_EMPTY;
  CHECK(cuGraphAddNode(&n_gen, g, &n_evw, nullptr, 1, &gnp) == CUDA_SUCCESS);
  CUgraphNodeParams gnp_out;
  CHECK(cuGraphNodeGetParams(n_gen, &gnp_out) == CUDA_SUCCESS && gnp_out.type == CU_GRAPH_NODE_TYPE_EMPTY);

  // Clone & FindInClone
  CHECK(cuGraphClone(&gclone, g) == CUDA_SUCCESS);
  CUgraphNode found = nullptr;
  CHECK(cuGraphNodeFindInClone(&found, n_mo, gclone) == CUDA_SUCCESS && found != n_mo);
  CUgraph cont = nullptr;
  CHECK(cuGraphNodeGetContainingGraph(found, &cont) == CUDA_SUCCESS && cont == gclone);

  // MemAlloc + MemFree
  CUgraphNode n_alloc = nullptr, n_free = nullptr;
  CUDA_MEM_ALLOC_NODE_PARAMS dap;
  memset(&dap, 0, sizeof(dap));
  dap.poolProps.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
  dap.poolProps.location = loc_dev;
  dap.bytesize = 1024;
  CHECK(cuGraphAddMemAllocNode(&n_alloc, g, &n_gen, 1, &dap) == CUDA_SUCCESS && dap.dptr != 0);
  CUDA_MEM_ALLOC_NODE_PARAMS dap_out;
  CHECK(cuGraphMemAllocNodeGetParams(n_alloc, &dap_out) == CUDA_SUCCESS && dap_out.dptr == dap.dptr);
  CHECK(cuGraphAddMemFreeNode(&n_free, g, &n_alloc, 1, dap.dptr) == CUDA_SUCCESS);
  CUdeviceptr fd_out = 0;
  CHECK(cuGraphMemFreeNodeGetParams(n_free, &fd_out) == CUDA_SUCCESS && fd_out == dap.dptr);

  // InstantiateWithParams, Upload, Launch, Exec*SetParams, Update
  CUDA_GRAPH_INSTANTIATE_PARAMS ip;
  memset(&ip, 0, sizeof(ip));
  ip.flags = CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH;
  CUgraphExec ge = nullptr;
  CHECK(cuGraphInstantiateWithParams(&ge, g, &ip) == CUDA_SUCCESS && ip.result_out == CUDA_GRAPH_INSTANTIATE_SUCCESS);
  cuuint64_t efl = 0;
  unsigned int egid = 0;
  CHECK(cuGraphExecGetFlags(ge, &efl) == CUDA_SUCCESS && efl == CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
  CHECK(cuGraphExecGetId(ge, &egid) == CUDA_SUCCESS && egid > 0);
  CHECK(cuGraphUpload(ge, s1) == CUDA_SUCCESS);
  CHECK(cuGraphLaunch(ge, s1) == CUDA_SUCCESS);
  CHECK(out_words[0] == 0x10203045u && out_words[1] == 0x10203040u && g_drv_host_hits == 121);

  // Exec setters
  CHECK(cuGraphExecMemcpyNodeSetParams(ge, n_mc, &c3, pctx) == CUDA_SUCCESS);
  CHECK(cuGraphExecMemsetNodeSetParams(ge, n_ms, &dmsp, pctx) == CUDA_SUCCESS);
  CHECK(cuGraphExecHostNodeSetParams(ge, n_host, &dhp) == CUDA_SUCCESS);
  CHECK(cuGraphExecChildGraphNodeSetParams(ge, n_child, child) == CUDA_SUCCESS);
  CHECK(cuGraphExecEventRecordNodeSetEvent(ge, n_evr, ev) == CUDA_SUCCESS);
  CHECK(cuGraphExecEventWaitNodeSetEvent(ge, n_evw, ev) == CUDA_SUCCESS);
  CHECK(cuGraphExecBatchMemOpNodeSetParams(ge, n_mo, &bmnp) == CUDA_SUCCESS);
  CUgraphExecUpdateResultInfo uri;
  CHECK(cuGraphExecUpdate(ge, g, &uri) == CUDA_SUCCESS && uri.result == CU_GRAPH_EXEC_UPDATE_SUCCESS);

  // Driver Stream Capture + UserObject + DOT
  CUstreamCaptureMode cm = CU_STREAM_CAPTURE_MODE_RELAXED;
  CHECK(cuThreadExchangeStreamCaptureMode(&cm) == CUDA_SUCCESS && cm == CU_STREAM_CAPTURE_MODE_GLOBAL);
  CHECK(cuThreadExchangeStreamCaptureMode(&cm) == CUDA_SUCCESS);
  CHECK(cuStreamBeginCapture(s1, CU_STREAM_CAPTURE_MODE_GLOBAL) == CUDA_SUCCESS);
  CUstreamCaptureStatus cs = CU_STREAM_CAPTURE_STATUS_NONE;
  cuuint64_t cid = 0;
  CUgraph cg_out = nullptr;
  CHECK(cuStreamGetCaptureInfo(s1, &cs, &cid, &cg_out, nullptr, nullptr, nullptr) == CUDA_SUCCESS);
  CHECK(cs == CU_STREAM_CAPTURE_STATUS_ACTIVE && cid > 0 && cg_out != nullptr);
  CHECK(cuMemsetD32Async(d2, 0xABCDEF01u, 16, s1) == CUDA_SUCCESS);
  CUgraph cap_g = nullptr;
  CHECK(cuStreamEndCapture(s1, &cap_g) == CUDA_SUCCESS && cap_g != nullptr);
  char dot_path[128];
  snprintf(dot_path, sizeof(dot_path), "/tmp/cuda_emu_drv_graph_%d.dot", static_cast<int>(getpid()));
  CHECK(cuGraphDebugDotPrint(cap_g, dot_path, 0) == CUDA_SUCCESS);
  remove(dot_path);

  int uov = 19;
  CUuserObject uo = nullptr;
  CHECK(cuUserObjectCreate(&uo, &uov, drv_uo_destroy, 1, CU_USER_OBJECT_NO_DESTRUCTOR_SYNC) == CUDA_SUCCESS);
  CHECK(cuUserObjectRetain(uo, 1) == CUDA_SUCCESS);
  CHECK(cuGraphRetainUserObject(cap_g, uo, 1, CU_GRAPH_USER_OBJECT_MOVE) == CUDA_SUCCESS);
  CHECK(cuUserObjectRelease(uo, 1) == CUDA_SUCCESS);
  CHECK(g_drv_uo_hits == 0);
  CHECK(cuGraphDestroy(cap_g) == CUDA_SUCCESS);
  CHECK(g_drv_uo_hits == 19);

  // Verify cuGetProcAddress resolves new PR 3 Driver APIs!
  const char* syms[] = {
      "cuGraphCreate", "cuGraphInstantiate", "cuGraphLaunch", "cuGraphExecUpdate",
      "cuGraphAddBatchMemOpNode", "cuStreamBeginCapture", "cuStreamEndCapture",
      "cuStreamGetCaptureInfo", "cuMemcpyBatchAsync", "cuCtxAttach",
      "cuCtxGetExecAffinity", "cuDeviceGetTexture1DLinearMaxWidth", "cuUserObjectCreate"
  };
  for (size_t i = 0; i < sizeof(syms) / sizeof(syms[0]); ++i) {
    void* fn = nullptr;
    CUdriverProcAddressQueryResult q = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    CHECK(cuGetProcAddress(syms[i], &fn, 13050, 0, &q) == CUDA_SUCCESS);
    CHECK(fn != nullptr && q == CU_GET_PROC_ADDRESS_SUCCESS);
  }

  CHECK(cuGraphExecDestroy(ge) == CUDA_SUCCESS);
  CHECK(cuGraphDestroy(gclone) == CUDA_SUCCESS);
  CHECK(cuGraphDestroy(g) == CUDA_SUCCESS);
  CHECK(cuGraphDestroy(child) == CUDA_SUCCESS);
  CHECK(cuEventDestroy(ev) == CUDA_SUCCESS);
  CHECK(cuStreamDestroy(s1) == CUDA_SUCCESS);
  CHECK(cuMemFree(d1) == CUDA_SUCCESS);
  CHECK(cuMemFree(d2) == CUDA_SUCCESS);
  CHECK(cuMemFree(m1) == CUDA_SUCCESS);
  CHECK(cuDevicePrimaryCtxRelease(0) == CUDA_SUCCESS);

  printf("driver_api_graphs_check: PASS\n");
  return 0;
}
