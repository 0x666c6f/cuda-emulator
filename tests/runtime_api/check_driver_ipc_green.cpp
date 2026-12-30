/* check_driver_ipc_green.cpp — unit tests for PR 4 Driver APIs (62 entry points + cuGetProcAddress).
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
      return 1;                                                                  \
    }                                                                            \
  } while (0)

static void drv_log_cb(void* ud, CUlogLevel level, char* msg, size_t len) {
  (void)level; (void)msg; (void)len;
  (*static_cast<int*>(ud))++;
}

static void drv_async_cb(CUasyncNotificationInfo* info, void* ud, CUasyncCallbackHandle h) {
  (void)info; (void)ud; (void)h;
}

static void drv_cd_cb(void* ud, int pid, CUdevice dev) {
  (void)ud; (void)pid; (void)dev;
}

int main() {
  CHECK(cuInit(0) == CUDA_SUCCESS);
  CUcontext pctx = nullptr;
  CHECK(cuDevicePrimaryCtxRetain(&pctx, 0) == CUDA_SUCCESS);
  CHECK(cuCtxSetCurrent(pctx) == CUDA_SUCCESS);

  /* 1. Driver MemPool & VMM Shareable POSIX-FD handles */
  {
    CUmemPoolProps mpp{};
    mpp.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
    mpp.handleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    mpp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    mpp.location.id = 0;
    CUmemoryPool pool = nullptr, imp = nullptr;
    CHECK(cuMemPoolCreate(&pool, &mpp) == CUDA_SUCCESS);
    int fd = -1;
    CHECK(cuMemPoolExportToShareableHandle(&fd, pool, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) == CUDA_SUCCESS);
    CHECK(cuMemPoolImportFromShareableHandle(&imp, reinterpret_cast<void*>(uintptr_t(fd)),
                                             CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) == CUDA_SUCCESS);
    CUdeviceptr d1 = 0, d2 = 0;
    CHECK(cuMemAllocFromPoolAsync(&d1, 256, pool, 0) == CUDA_SUCCESS);
    uint32_t v = 0xabcdef01u, out = 0;
    CHECK(cuMemcpyHtoD(d1, &v, 4) == CUDA_SUCCESS);
    CUmemPoolPtrExportData ed{};
    CHECK(cuMemPoolExportPointer(&ed, d1) == CUDA_SUCCESS);
    CHECK(cuMemPoolImportPointer(&d2, imp, &ed) == CUDA_SUCCESS);
    CHECK(cuMemcpyDtoH(&out, d2, 4) == CUDA_SUCCESS && out == v);
    CHECK(cuMemFree(d2) == CUDA_SUCCESS);
    CHECK(cuMemFree(d1) == CUDA_SUCCESS);
    CHECK(cuMemPoolDestroy(imp) == CUDA_SUCCESS);
    close(fd);
    CHECK(cuMemPoolDestroy(pool) == CUDA_SUCCESS);

    /* VMM shareable export/import + dual-VA aliasing */
    CUmemAllocationProp vp{};
    vp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    vp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    vp.location.id = 0;
    vp.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    size_t gran = 0;
    CHECK(cuMemGetAllocationGranularity(&gran, &vp, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS);
    CUmemGenericAllocationHandle h1 = 0, h2 = 0;
    CHECK(cuMemCreate(&h1, gran, &vp, 0) == CUDA_SUCCESS);
    int vfd = -1;
    CHECK(cuMemExportToShareableHandle(&vfd, h1, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) == CUDA_SUCCESS);
    CHECK(cuMemImportFromShareableHandle(&h2, reinterpret_cast<void*>(uintptr_t(vfd)),
                                         CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) == CUDA_SUCCESS);
    close(vfd);
    CUdeviceptr va1 = 0, va2 = 0;
    CHECK(cuMemAddressReserve(&va1, gran, 0, 0, 0) == CUDA_SUCCESS);
    CHECK(cuMemAddressReserve(&va2, gran, 0, 0, 0) == CUDA_SUCCESS);
    CHECK(cuMemMap(va1, gran, 0, h1, 0) == CUDA_SUCCESS);
    CHECK(cuMemMap(va2, gran, 0, h2, 0) == CUDA_SUCCESS);
    CUmemAccessDesc ad{};
    ad.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    ad.location.id = 0;
    ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CHECK(cuMemSetAccess(va1, gran, &ad, 1) == CUDA_SUCCESS);
    CHECK(cuMemSetAccess(va2, gran, &ad, 1) == CUDA_SUCCESS);
    uint64_t pat = 0x0123456789abcdefull, got = 0;
    CHECK(cuMemcpyHtoD(va1, &pat, 8) == CUDA_SUCCESS);
    CHECK(cuMemcpyDtoH(&got, va2, 8) == CUDA_SUCCESS && got == pat);
    int dmabuf = -1;
    CHECK(cuMemGetHandleForAddressRange(&dmabuf, va1, gran, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0) == CUDA_ERROR_INVALID_VALUE);
    CHECK(cuMemUnmap(va1, gran) == CUDA_SUCCESS);
    CHECK(cuMemUnmap(va2, gran) == CUDA_SUCCESS);
    CHECK(cuMemAddressFree(va1, gran) == CUDA_SUCCESS);
    CHECK(cuMemAddressFree(va2, gran) == CUDA_SUCCESS);
    CHECK(cuMemRelease(h2) == CUDA_SUCCESS);
    CHECK(cuMemRelease(h1) == CUDA_SUCCESS);
  }

  /* 2. Driver IPC */
  {
    CUdeviceptr d = 0, d2 = 0;
    CHECK(cuMemAlloc(&d, 512) == CUDA_SUCCESS);
    CUipcMemHandle mh{};
    CHECK(cuIpcGetMemHandle(&mh, d) == CUDA_SUCCESS);
    CHECK(cuIpcOpenMemHandle(&d2, mh, CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS) == CUDA_ERROR_INVALID_CONTEXT);
    CHECK(cuIpcCloseMemHandle(d) == CUDA_ERROR_INVALID_VALUE);
    CHECK(cuMemFree(d) == CUDA_SUCCESS);

    CUevent e = nullptr, e2 = nullptr;
    CHECK(cuEventCreate(&e, CU_EVENT_INTERPROCESS | CU_EVENT_DISABLE_TIMING) == CUDA_SUCCESS);
    CUipcEventHandle eh{};
    CHECK(cuIpcGetEventHandle(&eh, e) == CUDA_SUCCESS);
    CHECK(cuIpcOpenEventHandle(&e2, eh) == CUDA_ERROR_INVALID_CONTEXT);
    CHECK(cuEventDestroy(e) == CUDA_SUCCESS);
  }

  /* 3. Driver Green Contexts & DevResources */
  {
    CUdevResource sm{};
    CHECK(cuDeviceGetDevResource(0, &sm, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS && sm.sm.smCount == 48u);
    CU_DEV_SM_RESOURCE_GROUP_PARAMS gp[2]{};
    gp[0].smCount = 16;
    gp[1].smCount = 16;
    CUdevResource out[2]{}, rem{};
    CHECK(cuDevSmResourceSplit(out, 2, &sm, &rem, 0, gp) == CUDA_SUCCESS);
    CHECK(out[0].sm.smCount == 16u && out[1].sm.smCount == 16u && rem.sm.smCount == 16u);
    CUdevResourceDesc desc = nullptr;
    CHECK(cuDevResourceGenerateDesc(&desc, &out[0], 1) == CUDA_SUCCESS);
    CUgreenCtx gctx = nullptr;
    CHECK(cuGreenCtxCreate(&gctx, desc, 0, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS);
    unsigned long long gid = 0;
    CHECK(cuGreenCtxGetId(gctx, &gid) == CUDA_SUCCESS && gid >= 2ull);
    CUdevResource gres{};
    CHECK(cuGreenCtxGetDevResource(gctx, &gres, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS && gres.sm.smCount == 16u);
    CUcontext cfromg = nullptr;
    CHECK(cuCtxFromGreenCtx(&cfromg, gctx) == CUDA_SUCCESS);
    CUdevResource cres{};
    CHECK(cuCtxGetDevResource(cfromg, &cres, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS && cres.sm.smCount == 16u);
    CUstream gs = nullptr;
    CHECK(cuGreenCtxStreamCreate(&gs, gctx, CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS);
    CUgreenCtx qg = nullptr;
    CHECK(cuStreamGetGreenCtx(gs, &qg) == CUDA_SUCCESS && qg == gctx);
    CUdevResource sres{};
    CHECK(cuStreamGetDevResource(gs, &sres, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS && sres.sm.smCount == 16u);
    CUcontext sc1 = nullptr, sc2 = nullptr;
    CUgreenCtx sg2 = nullptr;
    CHECK(cuStreamGetCtx(gs, &sc1) == CUDA_SUCCESS && sc1 == cfromg);
    CHECK(cuStreamGetCtx_v2(gs, &sc2, &sg2) == CUDA_SUCCESS && sc2 == pctx && sg2 == gctx);
    CUevent gev = nullptr;
    CHECK(cuEventCreate(&gev, 0) == CUDA_SUCCESS);
    CHECK(cuGreenCtxRecordEvent(gctx, gev) == CUDA_SUCCESS);
    CHECK(cuGreenCtxWaitEvent(gctx, gev) == CUDA_SUCCESS);
    CHECK(cuEventDestroy(gev) == CUDA_SUCCESS);
    CHECK(cuStreamDestroy(gs) == CUDA_SUCCESS);
    CHECK(cuGreenCtxDestroy(gctx) == CUDA_SUCCESS);
  }

  /* 4. Driver External Memory/Semaphores, Graph ExtSem Nodes, Recapture & Conditional Handle */
  {
    int mfd = memfd_create("drv_ext_mem", MFD_CLOEXEC);
    CHECK(mfd >= 0 && ftruncate(mfd, 4096) == 0);
    CUDA_EXTERNAL_MEMORY_HANDLE_DESC emd{};
    emd.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
    emd.handle.fd = mfd;
    emd.size = 4096;
    CUexternalMemory em = nullptr;
    CHECK(cuImportExternalMemory(&em, &emd) == CUDA_SUCCESS);
    CUDA_EXTERNAL_MEMORY_BUFFER_DESC ebd{};
    ebd.offset = 0;
    ebd.size = 4096;
    CUdeviceptr dp = 0;
    CHECK(cuExternalMemoryGetMappedBuffer(&dp, em, &ebd) == CUDA_SUCCESS && dp != 0);
    CHECK(cuMemFree(dp) == CUDA_SUCCESS);
    CHECK(cuDestroyExternalMemory(em) == CUDA_SUCCESS);
    close(mfd);

    int sfd = memfd_create("drv_ext_sem", MFD_CLOEXEC);
    CHECK(sfd >= 0);
    CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC esd{};
    esd.type = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD;
    esd.handle.fd = sfd;
    CUexternalSemaphore sem = nullptr;
    CHECK(cuImportExternalSemaphore(&sem, &esd) == CUDA_SUCCESS);
    CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS sp{};
    CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS wp{};
    CHECK(cuWaitExternalSemaphoresAsync(&sem, &wp, 1, 0) == CUDA_ERROR_TIMEOUT);
    CHECK(cuSignalExternalSemaphoresAsync(&sem, &sp, 1, 0) == CUDA_SUCCESS);
    CHECK(cuWaitExternalSemaphoresAsync(&sem, &wp, 1, 0) == CUDA_SUCCESS);

    CUgraph g = nullptr;
    CHECK(cuGraphCreate(&g, 0) == CUDA_SUCCESS);
    CUDA_EXT_SEM_SIGNAL_NODE_PARAMS snp{&sem, &sp, 1};
    CUDA_EXT_SEM_WAIT_NODE_PARAMS wnp{&sem, &wp, 1};
    CUgraphNode ns = nullptr, nw = nullptr;
    CHECK(cuGraphAddExternalSemaphoresSignalNode(&ns, g, nullptr, 0, &snp) == CUDA_SUCCESS);
    CHECK(cuGraphAddExternalSemaphoresWaitNode(&nw, g, &ns, 1, &wnp) == CUDA_SUCCESS);
    CUDA_EXT_SEM_SIGNAL_NODE_PARAMS snpq{};
    CUDA_EXT_SEM_WAIT_NODE_PARAMS wnpq{};
    CHECK(cuGraphExternalSemaphoresSignalNodeGetParams(ns, &snpq) == CUDA_SUCCESS && snpq.numExtSems == 1u);
    CHECK(cuGraphExternalSemaphoresSignalNodeSetParams(ns, &snp) == CUDA_SUCCESS);
    CHECK(cuGraphExternalSemaphoresWaitNodeGetParams(nw, &wnpq) == CUDA_SUCCESS && wnpq.numExtSems == 1u);
    CHECK(cuGraphExternalSemaphoresWaitNodeSetParams(nw, &wnp) == CUDA_SUCCESS);
    CUgraphExec ge = nullptr;
    CHECK(cuGraphInstantiate(&ge, g, 0) == CUDA_SUCCESS);
    CHECK(cuGraphExecExternalSemaphoresSignalNodeSetParams(ge, ns, &snp) == CUDA_SUCCESS);
    CHECK(cuGraphExecExternalSemaphoresWaitNodeSetParams(ge, nw, &wnp) == CUDA_SUCCESS);
    CHECK(cuGraphLaunch(ge, 0) == CUDA_SUCCESS);

    CUgraphConditionalHandle ch = 0;
    CHECK(cuGraphConditionalHandleCreate(&ch, g, pctx, 4, CU_GRAPH_COND_ASSIGN_DEFAULT) == CUDA_SUCCESS && ch >= 1);

    CUstream rs = nullptr;
    CHECK(cuStreamCreate(&rs, 0) == CUDA_SUCCESS);
    CHECK(cuStreamBeginRecaptureToGraph(rs, CU_STREAM_CAPTURE_MODE_RELAXED, g, nullptr, nullptr) == CUDA_SUCCESS);
    CUgraph rg = nullptr;
    CHECK(cuStreamEndCapture(rs, &rg) == CUDA_SUCCESS && rg == g);
    CHECK(cuStreamDestroy(rs) == CUDA_SUCCESS);

    CHECK(cuGraphExecDestroy(ge) == CUDA_SUCCESS);
    CHECK(cuGraphDestroy(g) == CUDA_SUCCESS);
    CHECK(cuDestroyExternalSemaphore(sem) == CUDA_SUCCESS);
    close(sfd);
  }

  /* 5. Driver Logs, Async Notifications, Coredump & Fabric fail-closed */
  {
    int cb_cnt = 0;
    CUlogsCallbackHandle lcb = nullptr;
    CHECK(cuLogsRegisterCallback(drv_log_cb, &cb_cnt, &lcb) == CUDA_SUCCESS);
    CUlogIterator it = 0;
    CHECK(cuLogsCurrent(&it, 0) == CUDA_SUCCESS);
    char buf[128]{};
    size_t sz = sizeof(buf);
    CHECK(cuLogsDumpToMemory(&it, buf, &sz, 0) == CUDA_SUCCESS);
    CHECK(cuLogsDumpToFile(&it, "/nonexistent_dir_xyz/drv.log", 0) == CUDA_ERROR_INVALID_VALUE);
    CHECK(cuLogsUnregisterCallback(lcb) == CUDA_SUCCESS);

    CUasyncCallbackHandle ah = nullptr;
    CHECK(cuDeviceRegisterAsyncNotification(0, drv_async_cb, nullptr, &ah) == CUDA_SUCCESS);
    CHECK(cuDeviceUnregisterAsyncNotification(0, ah) == CUDA_SUCCESS);

    /* Per-context and global coredump attributes + callbacks */
    bool b = true;
    size_t s1 = 1;
    CHECK(cuCoredumpSetAttribute(CU_COREDUMP_LIGHTWEIGHT, &b, &s1) == CUDA_SUCCESS);
    bool b_out = false;
    CHECK(cuCoredumpGetAttribute(CU_COREDUMP_LIGHTWEIGHT, &b_out, &s1) == CUDA_SUCCESS && b_out);
    uint32_t gf = CU_COREDUMP_SKIP_GLOBAL_MEMORY | CU_COREDUMP_LOG_ONLY, gf_out = 0;
    size_t s4 = 4;
    CHECK(cuCoredumpSetAttributeGlobal(CU_COREDUMP_GENERATION_FLAGS, &gf, &s4) == CUDA_SUCCESS);
    CHECK(cuCoredumpGetAttributeGlobal(CU_COREDUMP_GENERATION_FLAGS, &gf_out, &s4) == CUDA_SUCCESS && gf_out == gf);
    const char* fstr = "/tmp/emu.core";
    size_t fs = strlen(fstr) + 1;
    CHECK(cuCoredumpSetAttributeGlobal(CU_COREDUMP_FILE, const_cast<char*>(fstr), &fs) == CUDA_SUCCESS);
    char fout[64]{};
    size_t fsz = sizeof(fout);
    CHECK(cuCoredumpGetAttributeGlobal(CU_COREDUMP_FILE, fout, &fsz) == CUDA_SUCCESS && strcmp(fout, fstr) == 0);
    CUcoredumpCallbackHandle scb = nullptr, ccb = nullptr;
    CHECK(cuCoredumpRegisterStartCallback(drv_cd_cb, nullptr, &scb) == CUDA_SUCCESS);
    CHECK(cuCoredumpRegisterCompleteCallback(drv_cd_cb, nullptr, &ccb) == CUDA_SUCCESS);
    CHECK(cuCoredumpDeregisterStartCallback(ccb) == CUDA_ERROR_INVALID_VALUE);
    CHECK(cuCoredumpDeregisterStartCallback(scb) == CUDA_SUCCESS);
    CHECK(cuCoredumpDeregisterCompleteCallback(ccb) == CUDA_SUCCESS);

    /* Fabric queries fail closed on single-GPU GB10 */
    size_t cnt = 0;
    CUcliqueInfo ci{};
    CUuuid fu{};
    CHECK(cuDeviceGetCliqueCount(&cnt, 0) == CUDA_ERROR_NOT_SUPPORTED);
    CHECK(cuDeviceGetCliqueInfo(&ci, &cnt, 0) == CUDA_ERROR_NOT_SUPPORTED);
    CHECK(cuDeviceGetFabricClusterUuid(&fu, 0) == CUDA_ERROR_NOT_SUPPORTED);
  }

  /* 6. Verify all 62 new Driver APIs resolve via cuGetProcAddress_v2 */
  {
    static const char* kSyms[] = {
      "cuMemPoolExportToShareableHandle", "cuMemPoolImportFromShareableHandle",
      "cuMemPoolExportPointer", "cuMemPoolImportPointer",
      "cuMemExportToShareableHandle", "cuMemImportFromShareableHandle", "cuMemGetHandleForAddressRange",
      "cuIpcGetEventHandle", "cuIpcOpenEventHandle", "cuIpcGetMemHandle", "cuIpcOpenMemHandle", "cuIpcCloseMemHandle",
      "cuDeviceGetDevResource", "cuDevSmResourceSplitByCount", "cuDevSmResourceSplit", "cuDevResourceGenerateDesc",
      "cuGreenCtxCreate", "cuGreenCtxDestroy", "cuCtxFromGreenCtx", "cuCtxGetDevResource",
      "cuGreenCtxGetDevResource", "cuGreenCtxGetId", "cuGreenCtxRecordEvent", "cuGreenCtxWaitEvent",
      "cuGreenCtxStreamCreate", "cuStreamGetGreenCtx", "cuStreamGetDevResource",
      "cuStreamBeginRecaptureToGraph", "cuGraphConditionalHandleCreate",
      "cuImportExternalMemory", "cuDestroyExternalMemory", "cuExternalMemoryGetMappedBuffer",
      "cuImportExternalSemaphore", "cuDestroyExternalSemaphore",
      "cuSignalExternalSemaphoresAsync", "cuWaitExternalSemaphoresAsync",
      "cuGraphAddExternalSemaphoresSignalNode", "cuGraphExternalSemaphoresSignalNodeGetParams",
      "cuGraphExternalSemaphoresSignalNodeSetParams", "cuGraphExecExternalSemaphoresSignalNodeSetParams",
      "cuGraphAddExternalSemaphoresWaitNode", "cuGraphExternalSemaphoresWaitNodeGetParams",
      "cuGraphExternalSemaphoresWaitNodeSetParams", "cuGraphExecExternalSemaphoresWaitNodeSetParams",
      "cuLogsCurrent", "cuLogsDumpToFile", "cuLogsDumpToMemory", "cuLogsRegisterCallback", "cuLogsUnregisterCallback",
      "cuDeviceRegisterAsyncNotification", "cuDeviceUnregisterAsyncNotification",
      "cuCoredumpGetAttribute", "cuCoredumpGetAttributeGlobal", "cuCoredumpSetAttribute", "cuCoredumpSetAttributeGlobal",
      "cuCoredumpRegisterStartCallback", "cuCoredumpDeregisterStartCallback",
      "cuCoredumpRegisterCompleteCallback", "cuCoredumpDeregisterCompleteCallback",
      "cuDeviceGetCliqueCount", "cuDeviceGetCliqueInfo", "cuDeviceGetFabricClusterUuid"
    };
    for (size_t i = 0; i < sizeof(kSyms) / sizeof(kSyms[0]); ++i) {
      void* fn = nullptr;
      CUdriverProcAddressQueryResult st = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
      CHECK(cuGetProcAddress_v2(kSyms[i], &fn, 13050, 0, &st) == CUDA_SUCCESS);
      CHECK(st == CU_GET_PROC_ADDRESS_SUCCESS && fn != nullptr);
    }
  }

  CHECK(cuDevicePrimaryCtxRelease(0) == CUDA_SUCCESS);
  printf("check_driver_ipc_green: all 62 PR 4 driver APIs and cuGetProcAddress_v2 passed\n");
  return 0;
}
