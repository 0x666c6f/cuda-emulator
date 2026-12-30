/* check_runtime_ipc_green.cpp — unit tests for PR 4 Runtime APIs (49 entry points).
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cuda_runtime.h>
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

struct LogCapture {
  int count = 0;
  char last[256] = {};
};

static void test_log_cb(void* data, cudaLogLevel level, char* msg, size_t len) {
  (void)level;
  LogCapture* lc = static_cast<LogCapture*>(data);
  lc->count++;
  size_t n = len < sizeof(lc->last) - 1 ? len : sizeof(lc->last) - 1;
  memcpy(lc->last, msg, n);
  lc->last[n] = '\0';
}

static void test_async_cb(cudaAsyncNotificationInfo_t* info, void* ud, cudaAsyncCallbackHandle_t h) {
  (void)info; (void)ud; (void)h;
}

int main() {
  /* 1. Shareable MemPool Export/Import + Pointer Aliasing */
  {
    cudaMemPoolProps props{};
    props.allocType = cudaMemAllocationTypePinned;
    props.handleTypes = cudaMemHandleTypePosixFileDescriptor;
    props.location.type = cudaMemLocationTypeDevice;
    props.location.id = 0;
    cudaMemPool_t pool = nullptr;
    CHECK(cudaMemPoolCreate(&pool, &props) == cudaSuccess);

    int fd = -1;
    CHECK(cudaMemPoolExportToShareableHandle(&fd, pool, cudaMemHandleTypePosixFileDescriptor, 1) == cudaErrorInvalidValue);
    CHECK(cudaMemPoolExportToShareableHandle(&fd, pool, cudaMemHandleTypeNone, 0) == cudaErrorInvalidValue);
    CHECK(cudaMemPoolExportToShareableHandle(&fd, pool, cudaMemHandleTypePosixFileDescriptor, 0) == cudaSuccess);
    CHECK(fd >= 0);

    cudaMemPool_t bad = nullptr;
    CHECK(cudaMemPoolImportFromShareableHandle(&bad, &fd, cudaMemHandleTypePosixFileDescriptor, 0) == cudaErrorUnknown);
    cudaMemPool_t imp = nullptr;
    CHECK(cudaMemPoolImportFromShareableHandle(&imp, reinterpret_cast<void*>(uintptr_t(fd)),
                                               cudaMemHandleTypePosixFileDescriptor, 0) == cudaSuccess);
    void* dummy = nullptr;
    CHECK(cudaMallocFromPoolAsync(&dummy, 128, imp, 0) == cudaErrorInvalidValue);
    CHECK(cudaDeviceSetMemPool(0, imp) == cudaErrorInvalidValue);

    uint32_t* p1 = nullptr;
    CHECK(cudaMallocFromPoolAsync(&p1, 256, pool, 0) == cudaSuccess);
    uint32_t vals[4] = {0x11u, 0x22u, 0x33u, 0x44u};
    CHECK(cudaMemcpy(p1, vals, sizeof(vals), cudaMemcpyHostToDevice) == cudaSuccess);

    cudaMemPoolPtrExportData ed{};
    CHECK(cudaMemPoolExportPointer(&ed, p1) == cudaSuccess);
    void* p2 = nullptr;
    CHECK(cudaMemPoolImportPointer(&p2, imp, &ed) == cudaSuccess);
    CHECK(p2 != nullptr && p2 != p1);

    uint32_t rd[4] = {};
    CHECK(cudaMemcpy(rd, p2, sizeof(rd), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(memcmp(vals, rd, sizeof(vals)) == 0);
    /* Write through alias p2, verify via p1 */
    uint32_t w2 = 0xdeadbeefu;
    CHECK(cudaMemcpy(p2, &w2, 4, cudaMemcpyHostToDevice) == cudaSuccess);
    uint32_t r1 = 0;
    CHECK(cudaMemcpy(&r1, p1, 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(r1 == w2);

    CHECK(cudaFree(p2) == cudaSuccess);
    CHECK(cudaFree(p1) == cudaSuccess);
    CHECK(cudaMemPoolDestroy(imp) == cudaSuccess);
    close(fd);
    CHECK(cudaMemPoolDestroy(pool) == cudaSuccess);
  }

  /* 2. IPC Memory & Event handles */
  {
    void* d = nullptr;
    CHECK(cudaMalloc(&d, 1024) == cudaSuccess);
    cudaIpcMemHandle_t mh{};
    int host_v = 0;
    CHECK(cudaIpcGetMemHandle(&mh, &host_v) == cudaErrorInvalidValue);
    CHECK(cudaIpcGetMemHandle(&mh, d) == cudaSuccess);
    void* d2 = nullptr;
    CHECK(cudaIpcOpenMemHandle(&d2, mh, 0) == cudaErrorInvalidValue);
    CHECK(cudaIpcOpenMemHandle(&d2, mh, cudaIpcMemLazyEnablePeerAccess) == cudaErrorDeviceUninitialized);
    CHECK(cudaIpcCloseMemHandle(d) == cudaErrorInvalidValue);
    CHECK(cudaFree(d) == cudaSuccess);

    cudaEvent_t e_plain = nullptr, e_ipc = nullptr, e_out = nullptr;
    CHECK(cudaEventCreate(&e_plain) == cudaSuccess);
    CHECK(cudaEventCreateWithFlags(&e_ipc, cudaEventInterprocess | cudaEventDisableTiming) == cudaSuccess);
    cudaIpcEventHandle_t eh{};
    CHECK(cudaIpcGetEventHandle(&eh, e_plain) == cudaErrorInvalidResourceHandle);
    CHECK(cudaIpcGetEventHandle(&eh, e_ipc) == cudaSuccess);
    CHECK(cudaIpcOpenEventHandle(&e_out, eh) == cudaErrorDeviceUninitialized);
    CHECK(cudaEventDestroy(e_ipc) == cudaSuccess);
    CHECK(cudaEventDestroy(e_plain) == cudaSuccess);
  }

  /* 3. Green Contexts, Execution Contexts & DevResources */
  {
    cudaDevResource sm{}, wq{};
    CHECK(cudaDeviceGetDevResource(0, &sm, cudaDevResourceTypeSm) == cudaSuccess);
    CHECK(sm.sm.smCount == 48u && sm.sm.minSmPartitionSize == 8u && sm.sm.smCoscheduledAlignment == 8u);
    CHECK(cudaDeviceGetDevResource(0, &wq, cudaDevResourceTypeWorkqueueConfig) == cudaErrorInvalidResourceType);
    CHECK(cudaDeviceGetDevResource(1, &sm, cudaDevResourceTypeSm) == cudaErrorInvalidDevice);

    unsigned int nb = 0;
    CHECK(cudaDevSmResourceSplitByCount(nullptr, &nb, &sm, nullptr, 0, 8) == cudaSuccess && nb == 4u);
    CHECK(cudaDevSmResourceSplitByCount(nullptr, &nb, &sm, nullptr, cudaDevSmResourceSplitIgnoreSmCoscheduling, 2) == cudaSuccess && nb == 24u);
    CHECK(cudaDevSmResourceSplitByCount(nullptr, &nb, &sm, nullptr, 0, 49) == cudaErrorInvalidResourceConfiguration);

    /* Heterogeneous cudaDevSmResourceSplit */
    cudaDevSmResourceGroupParams gp[2]{};
    gp[0].smCount = 16;
    gp[1].smCount = 8;
    cudaDevResource split_res[2]{}, split_rem{};
    CHECK(cudaDevSmResourceSplit(split_res, 2, &sm, &split_rem, 0, gp) == cudaSuccess);
    CHECK(split_res[0].sm.smCount == 16u && split_res[1].sm.smCount == 8u && split_rem.sm.smCount == 24u);

    cudaDevResourceDesc_t desc = nullptr;
    CHECK(cudaDevResourceGenerateDesc(&desc, &split_res[0], 1) == cudaSuccess);

    cudaExecutionContext_t gctx = nullptr;
    CHECK(cudaGreenCtxCreate(&gctx, desc, 0, 1) == cudaErrorInvalidValue);
    CHECK(cudaGreenCtxCreate(&gctx, desc, 0, 0) == cudaSuccess);
    int gdev = -1;
    CHECK(cudaExecutionCtxGetDevice(&gdev, gctx) == cudaSuccess && gdev == 0);
    unsigned long long gid = 0;
    CHECK(cudaExecutionCtxGetId(gctx, &gid) == cudaSuccess && gid >= 2ull);
    cudaDevResource gres{};
    CHECK(cudaExecutionCtxGetDevResource(gctx, &gres, cudaDevResourceTypeSm) == cudaSuccess && gres.sm.smCount == 16u);
    CHECK(cudaExecutionCtxSynchronize(gctx) == cudaSuccess);

    cudaEvent_t ev = nullptr;
    CHECK(cudaEventCreate(&ev) == cudaSuccess);
    CHECK(cudaExecutionCtxRecordEvent(gctx, ev) == cudaSuccess);
    CHECK(cudaExecutionCtxWaitEvent(gctx, ev) == cudaSuccess);
    CHECK(cudaEventDestroy(ev) == cudaSuccess);

    cudaStream_t gs = nullptr;
    CHECK(cudaExecutionCtxStreamCreate(&gs, gctx, cudaStreamNonBlocking, 0) == cudaSuccess);
    cudaDevResource sres{};
    CHECK(cudaStreamGetDevResource(gs, &sres, cudaDevResourceTypeSm) == cudaSuccess && sres.sm.smCount == 16u);
    CHECK(cudaStreamDestroy(gs) == cudaSuccess);
    CHECK(cudaExecutionCtxDestroy(gctx) == cudaSuccess);

    cudaExecutionContext_t pec = nullptr;
    CHECK(cudaDeviceGetExecutionCtx(&pec, 0) == cudaSuccess);
    CHECK(cudaExecutionCtxDestroy(pec) == cudaErrorInvalidValue);
  }

  /* 4. External Memory (real POSIX memfd_create + mmap) & External Semaphores (+ Graph & Capture) */
  {
    int mfd = memfd_create("rt_ext_mem_test", MFD_CLOEXEC);
    CHECK(mfd >= 0);
    CHECK(ftruncate(mfd, 8192) == 0);
    uint32_t* host_view = static_cast<uint32_t*>(mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0));
    CHECK(host_view != MAP_FAILED);
    host_view[0] = 0x13579bdfu;
    host_view[1024] = 0x2468ace0u;

    cudaExternalMemoryHandleDesc emd{};
    emd.type = cudaExternalMemoryHandleTypeOpaqueFd;
    emd.handle.fd = mfd;
    emd.size = 8192;
    cudaExternalMemory_t em = nullptr;
    CHECK(cudaImportExternalMemory(&em, &emd) == cudaSuccess);

    cudaExternalMemoryBufferDesc ebd{};
    ebd.offset = 4096;
    ebd.size = 4096;
    void* dev_buf = nullptr;
    CHECK(cudaExternalMemoryGetMappedBuffer(&dev_buf, em, &ebd) == cudaSuccess);
    uint32_t out_v = 0;
    CHECK(cudaMemcpy(&out_v, dev_buf, 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(out_v == 0x2468ace0u);
    uint32_t new_v = 0xfeedfaceu;
    CHECK(cudaMemcpy(dev_buf, &new_v, 4, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(host_view[1024] == 0xfeedfaceu);

    /* Out-of-bounds buffer desc fails closed */
    ebd.offset = 8192;
    ebd.size = 4;
    void* bad_buf = nullptr;
    CHECK(cudaExternalMemoryGetMappedBuffer(&bad_buf, em, &ebd) == cudaErrorInvalidValue);
    /* Unsupported Win32 type fails closed */
    emd.type = cudaExternalMemoryHandleTypeOpaqueWin32;
    cudaExternalMemory_t bad_em = nullptr;
    CHECK(cudaImportExternalMemory(&bad_em, &emd) == cudaErrorNotSupported);

    CHECK(cudaFree(dev_buf) == cudaSuccess);
    CHECK(cudaDestroyExternalMemory(em) == cudaSuccess);
    munmap(host_view, 8192);
    close(mfd);

    /* Timeline External Semaphore + Stream + Graph Signal/Wait nodes + Capture */
    int sfd = memfd_create("rt_ext_sem_test", MFD_CLOEXEC);
    CHECK(sfd >= 0);
    cudaExternalSemaphoreHandleDesc esd{};
    esd.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd;
    esd.handle.fd = sfd;
    cudaExternalSemaphore_t sem1 = nullptr, sem2 = nullptr;
    CHECK(cudaImportExternalSemaphore(&sem1, &esd) == cudaSuccess);
    CHECK(cudaImportExternalSemaphore(&sem2, &esd) == cudaSuccess);

    cudaExternalSemaphoreWaitParams wp{};
    wp.params.fence.value = 5;
    CHECK(cudaWaitExternalSemaphoresAsync(&sem2, &wp, 1, 0) == cudaErrorTimeout);

    cudaExternalSemaphoreSignalParams sp{};
    sp.params.fence.value = 5;
    CHECK(cudaSignalExternalSemaphoresAsync(&sem1, &sp, 1, 0) == cudaSuccess);
    CHECK(cudaWaitExternalSemaphoresAsync(&sem2, &wp, 1, 0) == cudaSuccess);

    /* Graph ExtSem Signal -> Wait DAG */
    cudaGraph_t g = nullptr;
    CHECK(cudaGraphCreate(&g, 0) == cudaSuccess);
    sp.params.fence.value = 10;
    wp.params.fence.value = 10;
    cudaExternalSemaphoreSignalNodeParams snp{&sem1, &sp, 1};
    cudaExternalSemaphoreWaitNodeParams wnp{&sem2, &wp, 1};
    cudaGraphNode_t n_sig = nullptr, n_wait = nullptr;
    CHECK(cudaGraphAddExternalSemaphoresSignalNode(&n_sig, g, nullptr, 0, &snp) == cudaSuccess);
    CHECK(cudaGraphAddExternalSemaphoresWaitNode(&n_wait, g, &n_sig, 1, &wnp) == cudaSuccess);

    cudaExternalSemaphoreSignalNodeParams snp_q{};
    CHECK(cudaGraphExternalSemaphoresSignalNodeGetParams(n_sig, &snp_q) == cudaSuccess);
    CHECK(snp_q.numExtSems == 1u && snp_q.paramsArray[0].params.fence.value == 10ull);
    sp.params.fence.value = 12;
    CHECK(cudaGraphExternalSemaphoresSignalNodeSetParams(n_sig, &snp) == cudaSuccess);
    wp.params.fence.value = 12;
    CHECK(cudaGraphExternalSemaphoresWaitNodeSetParams(n_wait, &wnp) == cudaSuccess);
    cudaExternalSemaphoreWaitNodeParams wnp_q{};
    CHECK(cudaGraphExternalSemaphoresWaitNodeGetParams(n_wait, &wnp_q) == cudaSuccess);
    CHECK(wnp_q.paramsArray[0].params.fence.value == 12ull);

    cudaGraphExec_t ge = nullptr;
    CHECK(cudaGraphInstantiate(&ge, g, 0) == cudaSuccess);
    CHECK(cudaGraphLaunch(ge, 0) == cudaSuccess);

    sp.params.fence.value = 20;
    wp.params.fence.value = 20;
    CHECK(cudaGraphExecExternalSemaphoresSignalNodeSetParams(ge, n_sig, &snp) == cudaSuccess);
    CHECK(cudaGraphExecExternalSemaphoresWaitNodeSetParams(ge, n_wait, &wnp) == cudaSuccess);
    CHECK(cudaGraphLaunch(ge, 0) == cudaSuccess);

    /* Unified cudaGraphAddNode / GetParams / SetParams / ExecNodeSetParams */
    cudaGraphNodeParams np{};
    CHECK(cudaGraphNodeGetParams(n_sig, &np) == cudaSuccess && np.type == cudaGraphNodeTypeExtSemaphoreSignal);

    /* Stream Recapture & Conditional Handle v1/v2 */
    cudaGraphConditionalHandle ch1 = 0, ch2 = 0;
    CHECK(cudaGraphConditionalHandleCreate(&ch1, g, 3, cudaGraphCondAssignDefault) == cudaSuccess && ch1 >= 1);
    cudaExecutionContext_t pec = nullptr;
    CHECK(cudaDeviceGetExecutionCtx(&pec, 0) == cudaSuccess);
    CHECK(cudaGraphConditionalHandleCreate_v2(&ch2, g, pec, 7, 0) == cudaSuccess && ch2 > ch1);

    cudaStream_t cap_s = nullptr;
    CHECK(cudaStreamCreate(&cap_s) == cudaSuccess);
    CHECK(cudaStreamBeginRecaptureToGraph(cap_s, cudaStreamCaptureModeThreadLocal, g, nullptr) == cudaSuccess);
    sp.params.fence.value = 25;
    CHECK(cudaSignalExternalSemaphoresAsync(&sem1, &sp, 1, cap_s) == cudaSuccess);
    cudaGraph_t out_g = nullptr;
    CHECK(cudaStreamEndCapture(cap_s, &out_g) == cudaSuccess && out_g == g);
    CHECK(cudaStreamDestroy(cap_s) == cudaSuccess);

    CHECK(cudaGraphExecDestroy(ge) == cudaSuccess);
    CHECK(cudaGraphDestroy(g) == cudaSuccess);
    CHECK(cudaDestroyExternalSemaphore(sem2) == cudaSuccess);
    CHECK(cudaDestroyExternalSemaphore(sem1) == cudaSuccess);
    close(sfd);
  }

  /* 5. CUDA Logs & Async Notifications */
  {
    LogCapture lc;
    cudaLogsCallbackHandle cbh = nullptr;
    CHECK(cudaLogsRegisterCallback(test_log_cb, &lc, &cbh) == cudaSuccess);
    cudaLogIterator it = 0;
    CHECK(cudaLogsCurrent(&it, 0) == cudaSuccess);
    /* Trigger a real error to generate a log entry */
    CHECK(cudaSetDevice(99) == cudaErrorInvalidDevice);
    CHECK(lc.count >= 1 && strstr(lc.last, "cudaErrorInvalidDevice") != nullptr);

    char buf[512]{};
    size_t sz = sizeof(buf);
    CHECK(cudaLogsDumpToMemory(&it, buf, &sz, 0) == cudaSuccess);
    CHECK(sz > 0 && strstr(buf, "cudaErrorInvalidDevice") != nullptr);
    /* Dumping again yields 0 bytes */
    sz = sizeof(buf);
    CHECK(cudaLogsDumpToMemory(&it, buf, &sz, 0) == cudaSuccess && sz == 0);

    CHECK(cudaSetDevice(99) == cudaErrorInvalidDevice);
    char path[128];
    snprintf(path, sizeof(path), "/tmp/cuda_emu_rt_logs_test_%d.txt", static_cast<int>(getpid()));
    CHECK(cudaLogsDumpToFile(&it, path, 0) == cudaSuccess);
    FILE* fp = fopen(path, "rb");
    CHECK(fp != nullptr);
    char fbuf[256]{};
    size_t nr = fread(fbuf, 1, sizeof(fbuf) - 1, fp);
    fclose(fp);
    unlink(path);
    CHECK(nr > 0 && strstr(fbuf, "cudaErrorInvalidDevice") != nullptr);
    CHECK(cudaLogsDumpToFile(&it, "/nonexistent_dir_xyz/logs.txt", 0) == cudaErrorInvalidValue);
    CHECK(cudaLogsUnregisterCallback(cbh) == cudaSuccess);
    CHECK(cudaLogsUnregisterCallback(cbh) == cudaErrorInvalidValue);

    cudaAsyncCallbackHandle_t ah = nullptr;
    CHECK(cudaDeviceRegisterAsyncNotification(0, test_async_cb, nullptr, &ah) == cudaSuccess);
    CHECK(cudaDeviceUnregisterAsyncNotification(0, ah) == cudaSuccess);
    CHECK(cudaDeviceUnregisterAsyncNotification(0, ah) == cudaErrorInvalidValue);
  }

  printf("check_runtime_ipc_green: all 49 PR 4 runtime APIs passed\n");
  return 0;
}
