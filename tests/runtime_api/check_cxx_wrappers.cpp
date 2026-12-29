#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                                           \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                         \
      exit(1);                                                                                \
    }                                                                                         \
  } while (0)

struct DtorProbe {
  int* counter;
  int delta;
  ~DtorProbe() { *counter += delta; }
};

struct CbProbe {
  int calls;
  CUresult drv_null;
  CUresult drv_valid;
  CUresult drv_v2;
  cudaError_t rt_v2;
};

static void CUDART_CB inc_cb(void* ud) {
  *static_cast<int*>(ud) += 1;
}

static void CUDART_CB nested_cb(void* ud) {
  CbProbe* p = static_cast<CbProbe*>(ud);
  p->calls += 1;
  p->drv_null = cuLaunchHostFunc(nullptr, nullptr, nullptr);
  p->drv_valid = cuLaunchHostFunc(nullptr, inc_cb, &p->calls);
  p->drv_v2 = cuLaunchHostFunc_v2(nullptr, inc_cb, &p->calls, CU_HOST_TASK_BLOCKING);
  p->rt_v2 = cudaLaunchHostFunc_v2(nullptr, inc_cb, &p->calls, cudaHostTaskBlocking);
}

int main() {
  /* 1. Pre-init cuLaunchHostFunc_v2 */
  int tmp = 0;
  CHECK(cuLaunchHostFunc_v2(nullptr, inc_cb, &tmp, CU_HOST_TASK_BLOCKING) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(tmp == 0);

  /* Initialize driver & runtime */
  CHECK(cuInit(0) == CUDA_SUCCESS);
  CHECK(cudaSetDevice(0) == cudaSuccess);
  CHECK(cudaFree(nullptr) == cudaSuccess);

  /* 2. cuGetProcAddress_v2 for cuLaunchHostFunc_v2: absent at 13000, present at 13050 */
  void* pfn = nullptr;
  CUdriverProcAddressQueryResult qst = CU_GET_PROC_ADDRESS_SUCCESS;
  CHECK(cuGetProcAddress_v2("cuLaunchHostFunc_v2", &pfn, 13000, 0, &qst) == CUDA_SUCCESS);
  CHECK(qst == CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT && pfn == nullptr);
  pfn = nullptr;
  qst = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
  CHECK(cuGetProcAddress_v2("cuLaunchHostFunc_v2", &pfn, 13050, 0, &qst) == CUDA_SUCCESS);
  CHECK(qst == CU_GET_PROC_ADDRESS_SUCCESS && pfn == reinterpret_cast<void*>(&cuLaunchHostFunc_v2));

  /* 3. Direct cuLaunchHostFunc_v2 validation, execution, callback guard, and stream capture */
  CUstream cs = nullptr;
  CHECK(cuStreamCreate(&cs, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS);
  int drv_cnt = 0;
  CHECK(cuLaunchHostFunc_v2(cs, nullptr, &drv_cnt, CU_HOST_TASK_BLOCKING) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuLaunchHostFunc_v2(cs, inc_cb, &drv_cnt, 99u) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuLaunchHostFunc_v2(cs, inc_cb, &drv_cnt, CU_HOST_TASK_BLOCKING) == CUDA_SUCCESS);
  CHECK(cuLaunchHostFunc_v2(cs, inc_cb, &drv_cnt, CU_HOST_TASK_SPINWAIT) == CUDA_SUCCESS);
  CHECK(cuStreamSynchronize(cs) == CUDA_SUCCESS);
  CHECK(drv_cnt == 2);

  CbProbe cbp{0, CUDA_SUCCESS, CUDA_SUCCESS, CUDA_SUCCESS, cudaSuccess};
  CHECK(cuLaunchHostFunc_v2(cs, nested_cb, &cbp, CU_HOST_TASK_BLOCKING) == CUDA_SUCCESS);
  CHECK(cuStreamSynchronize(cs) == CUDA_SUCCESS);
  CHECK(cbp.calls == 1);
  CHECK(cbp.drv_null == CUDA_ERROR_INVALID_VALUE);
  CHECK(cbp.drv_valid == CUDA_ERROR_NOT_PERMITTED);
  CHECK(cbp.drv_v2 == CUDA_ERROR_NOT_PERMITTED);
  CHECK(cbp.rt_v2 == cudaErrorNotPermitted);

  /* Stream capture of cuLaunchHostFunc_v2 -> graph exec replay */
  int cap_cnt = 0;
  CHECK(cuStreamBeginCapture(cs, CU_STREAM_CAPTURE_MODE_GLOBAL) == CUDA_SUCCESS);
  CHECK(cuLaunchHostFunc_v2(cs, inc_cb, &cap_cnt, CU_HOST_TASK_SPINWAIT) == CUDA_SUCCESS);
  CUgraph cg = nullptr;
  CHECK(cuStreamEndCapture(cs, &cg) == CUDA_SUCCESS && cg != nullptr);
  CHECK(cap_cnt == 0);
  CUgraphExec cexec = nullptr;
  CHECK(cuGraphInstantiate(&cexec, cg, 0) == CUDA_SUCCESS);
  CHECK(cuGraphLaunch(cexec, cs) == CUDA_SUCCESS);
  CHECK(cuGraphLaunch(cexec, cs) == CUDA_SUCCESS);
  CHECK(cuStreamSynchronize(cs) == CUDA_SUCCESS);
  CHECK(cap_cnt == 2);
  CHECK(cuGraphExecDestroy(cexec) == CUDA_SUCCESS);
  CHECK(cuGraphDestroy(cg) == CUDA_SUCCESS);
  CHECK(cuStreamDestroy(cs) == CUDA_SUCCESS);

  /* 4. All 16 Lane 6 cuda_runtime.h C++ typed/convenience overloads */
  cudaStream_t s = nullptr;
  CHECK(cudaStreamCreate(&s) == cudaSuccess);

  cudaEvent_t ev = nullptr;
  CHECK(cudaEventCreate(&ev, cudaEventDisableTiming) == cudaSuccess);
  CHECK(cudaEventDestroy(ev) == cudaSuccess);

  void* vp_host = nullptr;
  CHECK(cudaMallocHost(&vp_host, 128, cudaHostAllocMapped) == cudaSuccess && vp_host != nullptr);
  uint32_t* dev_mapped = nullptr;
  CHECK(cudaHostGetDevicePointer(&dev_mapped, vp_host, 0) == cudaSuccess && dev_mapped != nullptr);
  CHECK(cudaFreeHost(vp_host) == cudaSuccess);

  uint32_t* ip_host = nullptr;
  CHECK(cudaMallocHost(&ip_host, 128, cudaHostAllocDefault) == cudaSuccess && ip_host != nullptr);
  CHECK(cudaFreeHost(ip_host) == cudaSuccess);

  cudaMemPool_t pool = nullptr;
  CHECK(cudaDeviceGetDefaultMemPool(&pool, 0) == cudaSuccess);
  void* vp_pool = nullptr;
  CHECK(cudaMallocAsync(&vp_pool, 128, pool, s) == cudaSuccess && vp_pool != nullptr);
  CHECK(cudaFreeAsync(vp_pool, s) == cudaSuccess);

  uint32_t* d_man = nullptr;
  CHECK(cudaMallocManaged(&d_man, 128, cudaMemAttachGlobal) == cudaSuccess);
  CHECK(cudaStreamAttachMemAsync(s, d_man, 0, cudaMemAttachGlobal) == cudaSuccess);

  uint32_t h_src[32], h_dst[32];
  for (int i = 0; i < 32; ++i) {
    h_src[i] = 0xCAFE0000u + static_cast<uint32_t>(i);
    h_dst[i] = 0u;
  }
  uint32_t* d_a = nullptr;
  uint32_t* d_b = nullptr;
  CHECK(cudaMalloc(&d_a, sizeof(h_src)) == cudaSuccess);
  CHECK(cudaMalloc(&d_b, sizeof(h_src)) == cudaSuccess);

  /* Typed cudaMemcpyAsync(T, U, sz, &attr, stream) -> cudaMemcpyWithAttributesAsync */
  cudaMemcpyAttributes attr;
  memset(&attr, 0, sizeof(attr));
  attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  CHECK(cudaMemcpyAsync(d_a, h_src, sizeof(h_src), &attr, s) == cudaSuccess);

  uint32_t* dsts6[1] = {d_b};
  uint32_t* srcs6[1] = {d_a};
  size_t sizes1[1] = {sizeof(h_src)};
  size_t idx1[1] = {0};
  CHECK(cudaMemcpyBatchAsync(dsts6, srcs6, sizes1, 1, attr, s) == cudaSuccess);

  uint32_t* hdsts8[1] = {h_dst};
  uint32_t* dsrcs8[1] = {d_b};
  CHECK(cudaMemcpyBatchAsync(hdsts8, dsrcs8, sizes1, 1, &attr, idx1, 1, s) == cudaSuccess);
  CHECK(cudaStreamSynchronize(s) == cudaSuccess);
  CHECK(memcmp(h_src, h_dst, sizeof(h_src)) == 0);

  cudaMemLocation loc;
  memset(&loc, 0, sizeof(loc));
  loc.type = cudaMemLocationTypeDevice;
  loc.id = 0;
  uint32_t* man_arr[1] = {d_man};
  CHECK(cudaMemPrefetchBatchAsync(man_arr, sizes1, 1, loc, 0, s) == cudaSuccess);
  CHECK(cudaMemPrefetchBatchAsync(man_arr, sizes1, 1, &loc, idx1, 1, 0, s) == cudaSuccess);
  CHECK(cudaMemDiscardAndPrefetchBatchAsync(man_arr, sizes1, 1, loc, 0, s) == cudaSuccess);
  CHECK(cudaMemDiscardAndPrefetchBatchAsync(man_arr, sizes1, 1, &loc, idx1, 1, 0, s) == cudaSuccess);

  int dtor_sum = 0;
  cudaUserObject_t uo1 = nullptr, uo2 = nullptr;
  CHECK(cudaUserObjectCreate(&uo1, new DtorProbe{&dtor_sum, 7}, 1,
                             static_cast<unsigned int>(cudaUserObjectNoDestructorSync)) == cudaSuccess);
  CHECK(cudaUserObjectCreate(&uo2, new DtorProbe{&dtor_sum, 11}, 1, cudaUserObjectNoDestructorSync) == cudaSuccess);
  CHECK(dtor_sum == 0);
  CHECK(cudaUserObjectRelease(uo1, 1) == cudaSuccess);
  CHECK(cudaUserObjectRelease(uo2, 1) == cudaSuccess);
  CHECK(dtor_sum == 18);

  cudaGraph_t g1 = nullptr, g2 = nullptr;
  CHECK(cudaGraphCreate(&g1, 0) == cudaSuccess);
  cudaGraphNode_t n1 = nullptr;
  CHECK(cudaGraphAddEmptyNode(&n1, g1, nullptr, 0) == cudaSuccess);
  cudaGraphExec_t exec = nullptr;
  cudaGraphNode_t err_node = reinterpret_cast<cudaGraphNode_t>(0x42);
  char logbuf[16] = "OK";
  CHECK(cudaGraphInstantiate(&exec, g1, &err_node, logbuf, sizeof(logbuf)) == cudaSuccess);
  CHECK(err_node == reinterpret_cast<cudaGraphNode_t>(0x42) && strcmp(logbuf, "OK") == 0);

  cudaGraphExecUpdateResult res = cudaGraphExecUpdateError;
  cudaGraphNode_t upd_err = nullptr;
  CHECK(cudaGraphExecUpdate(exec, g1, &upd_err, &res) == cudaSuccess && res == cudaGraphExecUpdateSuccess);
  CHECK(cudaGraphCreate(&g2, 0) == cudaSuccess);
  cudaGraphNode_t n2a = nullptr, n2b = nullptr;
  CHECK(cudaGraphAddEmptyNode(&n2a, g2, nullptr, 0) == cudaSuccess);
  CHECK(cudaGraphAddEmptyNode(&n2b, g2, &n2a, 1) == cudaSuccess);
  CHECK(cudaGraphExecUpdate(exec, g2, &upd_err, &res) == cudaErrorGraphExecUpdateFailure &&
        res == cudaGraphExecUpdateErrorTopologyChanged);

  CHECK(cudaGraphExecDestroy(exec) == cudaSuccess);
  CHECK(cudaGraphDestroy(g1) == cudaSuccess);
  CHECK(cudaGraphDestroy(g2) == cudaSuccess);
  CHECK(cudaFree(d_a) == cudaSuccess);
  CHECK(cudaFree(d_b) == cudaSuccess);
  CHECK(cudaFree(d_man) == cudaSuccess);
  CHECK(cudaStreamDestroy(s) == cudaSuccess);

  printf("check_cxx_wrappers: PASS\n");
  return 0;
}
