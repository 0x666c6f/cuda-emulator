// SPDX-License-Identifier: Apache-2.0
// External semaphore calls and nodes without any semaphore, and what a call on
// the default stream does to streams that record. No semaphore is made: a GB10
// takes them from other devices only.
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#define OK(x) do { if (const int bad = static_cast<int>(x)) { printf("line %d: %d\n", __LINE__, bad); exit(2); } } while (0)

static CUexternalSemaphore none[1];
static CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS sp[1];
static CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS wp[1];

// which: Driver signal, Driver wait, Runtime signal, Runtime wait. array and params: null or not.
static int call(int which, bool array, bool params, unsigned int n, CUstream s) {
  const CUexternalSemaphore* a = array ? none : nullptr;
  const auto* ra = reinterpret_cast<const cudaExternalSemaphore_t*>(a);
  if (which == 0) return cuSignalExternalSemaphoresAsync(a, params ? sp : nullptr, n, s);
  if (which == 1) return cuWaitExternalSemaphoresAsync(a, params ? wp : nullptr, n, s);
  if (which == 2) return cudaSignalExternalSemaphoresAsync(ra, reinterpret_cast<cudaExternalSemaphoreSignalParams*>(params ? sp : nullptr), n, s);
  return cudaWaitExternalSemaphoresAsync(ra, reinterpret_cast<cudaExternalSemaphoreWaitParams*>(params ? wp : nullptr), n, s);
}
static void calls(CUstream s) {
  for (int k = 0; k < 4; ++k) {
    printf(" ");
    for (int p = 0; p < 2; ++p) printf("%s%d,%d,%d", p ? "," : "", call(k, false, p, 0, s), call(k, true, p, 0, s), call(k, false, p, 1, s));
  }
}
static int status(CUstream s) {
  CUstreamCaptureStatus st;
  OK(cuStreamIsCapturing(s, &st));
  return st;
}
static const char* where(const void* p, const void* was) { return !p ? "null" : p == was ? "kept" : "set"; }

template <class S, class W, class AddS, class AddW, class GetS, class GetW, class SetS, class SetW, class XS, class XW>
static void nodes(const char* name, const S* s, const W* w, const S* s1, AddS add_s, AddW add_w, GetS get_s, GetW get_w, SetS set_s, SetW set_w, XS x_s, XW x_w, CUstream stream) {
  CUgraph g, copy;
  CUgraphExec e;
  CUgraphNode a = nullptr, b = nullptr, c;
  size_t count = 99;
  OK(cuGraphCreate(&g, 0));
  printf("%s add %d", name, static_cast<int>(add_s(&a, g, nullptr, 0, s)));
  printf(" %d", static_cast<int>(add_w(&b, g, &a, 1, w)));
  printf(" null %d %d %d", static_cast<int>(add_s(&c, g, nullptr, 0, nullptr)), static_cast<int>(add_s(nullptr, g, nullptr, 0, s)), static_cast<int>(add_s(&c, nullptr, nullptr, 0, s)));
  OK(cuGraphGetNodes(g, nullptr, &count));
  printf(" nodes %zu", count);
  if (count != 2) exit((printf("\n"), 2));
  S gs{*s1};
  W gw;
  int r = get_s(a, &gs);
  printf(" get %d %s %s %u", r, where(gs.extSemArray, s1->extSemArray), where(gs.paramsArray, s1->paramsArray), gs.numExtSems);
  r = get_w(b, &gw);
  printf(" %d %u", r, gw.numExtSems);
  printf(" set %d %d", static_cast<int>(set_s(a, s)), static_cast<int>(set_w(b, w)));
  printf(" other %d %d", static_cast<int>(set_w(a, w)), static_cast<int>(set_s(b, s)));
  printf(" null %d", static_cast<int>(set_s(a, nullptr)));
  OK(cuGraphClone(&copy, g));
  OK(cuGraphInstantiate(&e, copy, 0));
  printf(" launch %d", cuGraphLaunch(e, stream));
  printf(" %d", cuStreamSynchronize(stream));
  OK(cuGraphExecDestroy(e));
  OK(cuGraphInstantiate(&e, g, 0));
  printf(" exec %d %d", static_cast<int>(x_s(e, a, s)), static_cast<int>(x_w(e, b, w)));
  printf(" other %d", static_cast<int>(x_w(e, a, w)));
  CUgraphExecUpdateResultInfo info;
  printf(" update %d", cuGraphExecUpdate(e, copy, &info));
  printf(" launch %d", cuGraphLaunch(e, stream));
  printf(" %d\n", cuStreamSynchronize(stream));
  OK(cuGraphExecDestroy(e));
  OK(cuGraphDestroy(copy));
  OK(cuGraphDestroy(g));
}

int main() {
  CUcontext ctx;
  CUstream idle;
  OK(cuInit(0));
  OK(cuDevicePrimaryCtxRetain(&ctx, 0));
  OK(cuCtxSetCurrent(ctx));
  OK(cuStreamCreate(&idle, 0));
  const CUstream defaults[] = {nullptr, CU_STREAM_LEGACY, CU_STREAM_PER_THREAD, idle};
  for (int i = 0; i < 4; ++i) {
    printf("idle %d", i);
    calls(defaults[i]);
    printf("\n");
  }
  for (int mode : {CU_STREAM_CAPTURE_MODE_GLOBAL, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CU_STREAM_CAPTURE_MODE_RELAXED}) {
    for (int i = 0; i < 4; ++i) {
      for (int k = 0; k < 4; ++k) {
        // two streams that the default stream waits for, and one that it does not
        CUstream s[3];
        printf("record %d %d %d", mode, i, k);
        for (int j = 0; j < 3; ++j) {
          OK(cuStreamCreate(&s[j], j == 2 ? CU_STREAM_NON_BLOCKING : 0));
          OK(cuStreamBeginCapture(s[j], static_cast<CUstreamCaptureMode>(mode)));
        }
        printf(" own %d", call(k, false, false, 0, s[0]));
        printf(" %d%d%d", status(s[0]), status(s[1]), status(s[2]));
        printf(" call %d", call(k, false, false, 0, defaults[i]));
        printf(" %d%d%d", status(s[0]), status(s[1]), status(s[2]));
        printf(" again %d own %d %d", call(k, true, true, 0, defaults[i]), call(k, false, false, 0, s[0]), call(k, false, false, 0, s[2]));
        printf(" end");
        for (CUstream x : s) {
          CUgraph g = nullptr;
          const int r = cuStreamEndCapture(x, &g);
          printf(" %d", r);
          if (!r) OK(cuGraphDestroy(g));
          OK(cuStreamDestroy(x));
        }
        printf("\n");
      }
    }
  }

  for (int array = 0; array < 2; ++array) {
    for (int params = 0; params < 2; ++params) {
      CUexternalSemaphore* const a = array ? none : nullptr;
      const CUDA_EXT_SEM_SIGNAL_NODE_PARAMS s{a, params ? sp : nullptr, 0}, s1{none, sp, 1};
      const CUDA_EXT_SEM_WAIT_NODE_PARAMS w{a, params ? wp : nullptr, 0};
      printf("%d %d ", array, params);
      nodes("driver", &s, &w, &s1, cuGraphAddExternalSemaphoresSignalNode, cuGraphAddExternalSemaphoresWaitNode, cuGraphExternalSemaphoresSignalNodeGetParams,
            cuGraphExternalSemaphoresWaitNodeGetParams, cuGraphExternalSemaphoresSignalNodeSetParams, cuGraphExternalSemaphoresWaitNodeSetParams,
            cuGraphExecExternalSemaphoresSignalNodeSetParams, cuGraphExecExternalSemaphoresWaitNodeSetParams, idle);
      auto* const ra = reinterpret_cast<cudaExternalSemaphore_t*>(a);
      const auto* rs = reinterpret_cast<const cudaExternalSemaphoreSignalParams*>(sp);
      const auto* rw = reinterpret_cast<const cudaExternalSemaphoreWaitParams*>(wp);
      const cudaExternalSemaphoreSignalNodeParams t{ra, params ? rs : nullptr, 0}, t1{reinterpret_cast<cudaExternalSemaphore_t*>(none), rs, 1};
      const cudaExternalSemaphoreWaitNodeParams u{ra, params ? rw : nullptr, 0};
      printf("%d %d ", array, params);
      nodes("runtime", &t, &u, &t1, cudaGraphAddExternalSemaphoresSignalNode, cudaGraphAddExternalSemaphoresWaitNode, cudaGraphExternalSemaphoresSignalNodeGetParams,
            cudaGraphExternalSemaphoresWaitNodeGetParams, cudaGraphExternalSemaphoresSignalNodeSetParams, cudaGraphExternalSemaphoresWaitNodeSetParams,
            cudaGraphExecExternalSemaphoresSignalNodeSetParams, cudaGraphExecExternalSemaphoresWaitNodeSetParams, idle);
    }
  }

  for (int type : {0, 1, 9, 10, 11, 99}) {
    printf("import %d", type);
    for (unsigned int flags : {0u, 1u}) {
      CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC d{};
      d.type = static_cast<CUexternalSemaphoreHandleType>(type);
      d.handle.fd = -1;
      d.flags = flags;
      cudaExternalSemaphoreHandleDesc q{};
      q.type = static_cast<cudaExternalSemaphoreHandleType>(type);
      q.handle.fd = -1;
      q.flags = flags;
      CUexternalSemaphore x = nullptr;
      cudaExternalSemaphore_t y = nullptr;
      printf(" %d %d", cuImportExternalSemaphore(&x, &d), cudaImportExternalSemaphore(&y, &q));
    }
    printf("\n");
  }
  return 0;
}
