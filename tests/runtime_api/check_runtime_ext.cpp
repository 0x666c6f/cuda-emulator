/* check_runtime_ext.cpp — exhaustive unit tests for PR 2 Runtime API extensions (+36 names -> 110/338):
 * MemPools, managed range queries, stream attach, persisting L2, stream attributes, device symbols
 * (+ C++ typed templates), driver entry-point lookup, and peer/P2P APIs.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cuda_runtime.h>
#include "runtime_state.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
  if (!cond) {
    fprintf(stderr, "FAIL check_runtime_ext.cpp:%d: %s\n", line, expr);
    g_failures++;
  }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

__device__ uint32_t g_test_sym[16];
__constant__ uint32_t g_const_sym[8];

void test_mempools() {
  emu::rt::reset_all_for_test();

  cudaMemPool_t dpool = nullptr, cpool = nullptr, lpool = nullptr;
  CHECK(cudaDeviceGetDefaultMemPool(nullptr, 0) == cudaErrorInvalidValue);
  CHECK(cudaDeviceGetDefaultMemPool(&dpool, 1) == cudaErrorInvalidDevice);
  CHECK(cudaDeviceGetDefaultMemPool(&dpool, 0) == cudaSuccess && dpool != nullptr);
  CHECK(cudaDeviceGetMemPool(&cpool, 0) == cudaSuccess && cpool == dpool);

  cudaMemLocation loc0 = {cudaMemLocationTypeDevice, {0}};
  cudaMemLocation loc_bad = {cudaMemLocationTypeDevice, {2}};
  CHECK(cudaMemGetDefaultMemPool(&lpool, &loc0, cudaMemAllocationTypePinned) == cudaSuccess && lpool == dpool);
  CHECK(cudaMemGetMemPool(&lpool, &loc0, cudaMemAllocationTypePinned) == cudaSuccess && lpool == dpool);
  CHECK(cudaMemGetDefaultMemPool(&lpool, &loc_bad, cudaMemAllocationTypePinned) == cudaErrorInvalidDevice);
  CHECK(cudaMemPoolDestroy(dpool) == cudaErrorInvalidValue); /* cannot destroy default pool */

  /* Default pool attributes */
  int r1 = -1, r2 = -1, r3 = -1;
  uint64_t thresh = 999u, res_cur = 999u, used_cur = 999u;
  CHECK(cudaMemPoolGetAttribute(dpool, cudaMemPoolReuseFollowEventDependencies, &r1) == cudaSuccess && r1 == 1);
  CHECK(cudaMemPoolGetAttribute(dpool, cudaMemPoolReuseAllowOpportunistic, &r2) == cudaSuccess && r2 == 1);
  CHECK(cudaMemPoolGetAttribute(dpool, cudaMemPoolReuseAllowInternalDependencies, &r3) == cudaSuccess && r3 == 1);
  CHECK(cudaMemPoolGetAttribute(dpool, cudaMemPoolAttrReleaseThreshold, &thresh) == cudaSuccess && thresh == 0u);
  CHECK(cudaMemPoolGetAttribute(dpool, cudaMemPoolAttrReservedMemCurrent, &res_cur) == cudaSuccess && res_cur == 0u);
  CHECK(cudaMemPoolGetAttribute(dpool, cudaMemPoolAttrUsedMemCurrent, &used_cur) == cudaSuccess && used_cur == 0u);

  /* Custom pool lifecycle, access, attributes, C++ typed allocation, trim */
  cudaMemPoolProps props = {};
  props.allocType = cudaMemAllocationTypePinned;
  props.handleTypes = cudaMemHandleTypeNone;
  props.location = loc0;
  cudaMemPool_t pool = nullptr;
  CHECK(cudaMemPoolCreate(&pool, &props) == cudaSuccess && pool != nullptr && pool != dpool);
  CHECK(cudaDeviceSetMemPool(0, pool) == cudaSuccess);
  CHECK(cudaMemSetMemPool(&loc0, cudaMemAllocationTypePinned, pool) == cudaSuccess);
  CHECK(cudaDeviceGetMemPool(&cpool, 0) == cudaSuccess && cpool == pool);

  cudaMemAccessFlags fl = cudaMemAccessFlagsProtNone;
  CHECK(cudaMemPoolGetAccess(&fl, pool, &loc0) == cudaSuccess && fl == cudaMemAccessFlagsProtReadWrite);
  cudaMemAccessDesc desc = {loc0, cudaMemAccessFlagsProtRead};
  CHECK(cudaMemPoolSetAccess(pool, &desc, 1) == cudaSuccess);
  CHECK(cudaMemPoolGetAccess(&fl, pool, &loc0) == cudaSuccess && fl == cudaMemAccessFlagsProtRead);
  desc.flags = cudaMemAccessFlagsProtReadWrite;
  CHECK(cudaMemPoolSetAccess(pool, &desc, 1) == cudaSuccess);

  float* p1 = nullptr;
  float* p2 = nullptr;
  CHECK(cudaMallocFromPoolAsync(&p1, 1024 * sizeof(float), pool, nullptr) == cudaSuccess && p1 != nullptr);
  CHECK(cudaMallocAsync(&p2, 512 * sizeof(float), pool, nullptr) == cudaSuccess && p2 != nullptr);

  uint64_t used_hi = 0, nonzero = 42u, zero = 0u;
  CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used_cur) == cudaSuccess &&
        used_cur == 1536u * sizeof(float));
  CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &used_hi) == cudaSuccess &&
        used_hi == 1536u * sizeof(float));
  CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &nonzero) == cudaErrorInvalidValue);

  CHECK(cudaFreeAsync(p1, nullptr) == cudaSuccess);
  CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used_cur) == cudaSuccess &&
        used_cur == 512u * sizeof(float));
  CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero) == cudaSuccess);
  CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &used_hi) == cudaSuccess &&
        used_hi == 512u * sizeof(float));
  CHECK(cudaFreeAsync(p2, nullptr) == cudaSuccess);
  CHECK(cudaMemPoolTrimTo(pool, 0) == cudaSuccess);
  CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &res_cur) == cudaSuccess && res_cur == 0u);

  uint64_t new_thresh = 65536u;
  CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &new_thresh) == cudaSuccess);
  CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thresh) == cudaSuccess && thresh == 65536u);

  CHECK(cudaMemPoolDestroy(pool) == cudaSuccess);
  CHECK(cudaDeviceGetMemPool(&cpool, 0) == cudaSuccess && cpool == dpool); /* restored to default */
}

void test_range_attrs_stream_attrs_and_l2() {
  emu::rt::reset_all_for_test();

  void* um = nullptr;
  CHECK(cudaMallocManaged(&um, 4096, cudaMemAttachGlobal) == cudaSuccess);
  int rm = -1, pref = -99, acc = -99, lpf = -99;
  CHECK(cudaMemRangeGetAttribute(&rm, sizeof(rm), cudaMemRangeAttributeReadMostly, um, 4096) == cudaSuccess && rm == 0);
  CHECK(cudaMemRangeGetAttribute(&pref, sizeof(pref), cudaMemRangeAttributePreferredLocation, um, 4096) == cudaSuccess &&
        pref == cudaInvalidDeviceId);
  CHECK(cudaMemRangeGetAttribute(&acc, sizeof(acc), cudaMemRangeAttributeAccessedBy, um, 4096) == cudaSuccess &&
        acc == cudaInvalidDeviceId);
  CHECK(cudaMemRangeGetAttribute(&lpf, sizeof(lpf), cudaMemRangeAttributeLastPrefetchLocation, um, 4096) == cudaSuccess &&
        lpf == cudaInvalidDeviceId);

  cudaMemLocation loc0 = {cudaMemLocationTypeDevice, {0}};
  CHECK(cudaMemAdvise(um, 4096, cudaMemAdviseSetReadMostly, loc0) == cudaSuccess);
  CHECK(cudaMemAdvise(um, 4096, cudaMemAdviseSetPreferredLocation, loc0) == cudaSuccess);
  CHECK(cudaMemAdvise(um, 4096, cudaMemAdviseSetAccessedBy, loc0) == cudaSuccess);
  CHECK(cudaMemPrefetchAsync(um, 4096, loc0, 0, nullptr) == cudaSuccess);

  cudaMemRangeAttribute attrs[4] = {
    cudaMemRangeAttributeReadMostly,
    cudaMemRangeAttributePreferredLocation,
    cudaMemRangeAttributeAccessedBy,
    cudaMemRangeAttributeLastPrefetchLocation
  };
  void* datas[4] = {&rm, &pref, &acc, &lpf};
  size_t sizes[4] = {sizeof(int), sizeof(int), sizeof(int), sizeof(int)};
  CHECK(cudaMemRangeGetAttributes(datas, sizes, attrs, 4, um, 4096) == cudaSuccess);
  CHECK(rm == 1 && pref == 0 && acc == 0 && lpf == 0);

  CHECK(cudaStreamAttachMemAsync(nullptr, um, 0, cudaMemAttachGlobal) == cudaSuccess);
  CHECK(cudaStreamAttachMemAsync(nullptr, um, 0, 99u) == cudaErrorInvalidValue);
  CHECK(cudaCtxResetPersistingL2Cache() == cudaSuccess);
  CHECK(cudaFree(um) == cudaSuccess);

  /* Stream attributes */
  cudaStream_t s1 = nullptr, s2 = nullptr;
  CHECK(cudaStreamCreate(&s1) == cudaSuccess);
  CHECK(cudaStreamCreate(&s2) == cudaSuccess);
  cudaStreamAttrValue v = {};
  CHECK(cudaStreamGetAttribute(s1, cudaStreamAttributeSynchronizationPolicy, &v) == cudaSuccess);
  CHECK(static_cast<int>(v.syncPolicy) == -1);
  v.syncPolicy = cudaSyncPolicyYield;
  CHECK(cudaStreamSetAttribute(s1, cudaStreamAttributeSynchronizationPolicy, &v) == cudaSuccess);
  CHECK(cudaStreamCopyAttributes(s2, s1) == cudaSuccess);
  cudaStreamAttrValue v2 = {};
  CHECK(cudaStreamGetAttribute(s2, cudaStreamAttributeSynchronizationPolicy, &v2) == cudaSuccess &&
        v2.syncPolicy == cudaSyncPolicyYield);

  v = {};
  v.memSyncDomain = cudaLaunchMemSyncDomainRemote;
  CHECK(cudaStreamSetAttribute(s1, cudaStreamAttributeMemSyncDomain, &v) == cudaSuccess);
  CHECK(cudaStreamGetAttribute(s1, cudaStreamAttributeMemSyncDomain, &v2) == cudaSuccess &&
        v2.memSyncDomain == cudaLaunchMemSyncDomainRemote);

  CHECK(cudaStreamDestroy(s1) == cudaSuccess);
  CHECK(cudaStreamDestroy(s2) == cudaSuccess);
}

void test_symbols_entry_points_and_peer() {
  emu::rt::reset_all_for_test();

  /* Device symbols (C++ templates + C API) */
  void* addr = nullptr;
  size_t sz = 0;
  CHECK(cudaGetSymbolAddress(&addr, g_test_sym) == cudaSuccess && addr == g_test_sym);
  CHECK(cudaGetSymbolSize(&sz, g_test_sym) == cudaSuccess && sz == sizeof(g_test_sym));
  CHECK(cudaGetSymbolSize(&sz, g_const_sym) == cudaSuccess && sz == sizeof(g_const_sym));

  uint32_t in[16], out[16] = {};
  for (uint32_t i = 0; i < 16; ++i) in[i] = 0x5000u + i * 3u;
  CHECK(cudaMemcpyToSymbol(g_test_sym, in, sizeof(in)) == cudaSuccess);
  CHECK(cudaMemcpyFromSymbol(out, g_test_sym, sizeof(out)) == cudaSuccess);
  CHECK(memcmp(in, out, sizeof(in)) == 0);

  uint32_t sub_in[4] = {11, 22, 33, 44};
  uint32_t sub_out[4] = {};
  CHECK(cudaMemcpyToSymbolAsync(g_const_sym, sub_in, sizeof(sub_in), 4 * sizeof(uint32_t), cudaMemcpyHostToDevice, nullptr) == cudaSuccess);
  CHECK(cudaMemcpyFromSymbolAsync(sub_out, g_const_sym, sizeof(sub_out), 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost, nullptr) == cudaSuccess);
  CHECK(memcmp(sub_in, sub_out, sizeof(sub_in)) == 0);
  /* Out-of-bounds offset fails closed */
  /* GB10 (sm_121a) returns cudaErrorInvalidValue (1) for out-of-bounds offset on a valid symbol. */
  CHECK(cudaMemcpyToSymbol(g_const_sym, sub_in, sizeof(sub_in), sizeof(g_const_sym)) == cudaErrorInvalidValue);

  /* Driver entry-point lookup */
  void* fn = nullptr;
  cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
  CHECK(cudaGetDriverEntryPoint("cuMemAlloc", &fn, cudaEnableDefault, &q) == cudaSuccess &&
        q == cudaDriverEntryPointSuccess && fn != nullptr);
  CHECK(cudaGetDriverEntryPointByVersion("cuMemAllocAsync", &fn, 12000, cudaEnableDefault, &q) == cudaSuccess &&
        q == cudaDriverEntryPointSuccess && fn != nullptr);
  CHECK(cudaGetDriverEntryPointByVersion("cuMemAllocAsync", &fn, 2000, cudaEnableDefault, &q) == cudaSuccess &&
        q == cudaDriverEntryPointVersionNotSufficent && fn == nullptr);
  CHECK(cudaGetDriverEntryPointByVersion("cuDoesNotExistXYZ", &fn, 12000, cudaEnableDefault, &q) == cudaSuccess &&
        q == cudaDriverEntryPointSymbolNotFound && fn == nullptr);

  /* Peer / P2P on single-GPU GB10 */
  int p2p = -1;
  CHECK(cudaDeviceGetP2PAttribute(&p2p, cudaDevP2PAttrAccessSupported, 0, 0) == cudaErrorInvalidDevice);
  CHECK(cudaDeviceGetP2PAttribute(&p2p, cudaDevP2PAttrAccessSupported, 0, 1) == cudaErrorInvalidDevice);
  CHECK(cudaDeviceEnablePeerAccess(0, 0) == cudaErrorPeerAccessUnsupported);
  CHECK(cudaDeviceEnablePeerAccess(1, 0) == cudaErrorInvalidDevice);
  CHECK(cudaDeviceDisablePeerAccess(0) == cudaErrorPeerAccessNotEnabled);

  uint8_t *d1 = nullptr, *d2 = nullptr;
  CHECK(cudaMalloc(&d1, 128) == cudaSuccess);
  CHECK(cudaMalloc(&d2, 128) == cudaSuccess);
  CHECK(cudaMemset(d1, 0x3Au, 128) == cudaSuccess);
  CHECK(cudaMemcpyPeer(d2, 0, d1, 0, 128) == cudaSuccess);
  CHECK(cudaMemcpyPeerAsync(d2, 0, d1, 0, 128, nullptr) == cudaSuccess);
  CHECK(cudaMemcpyPeer(d2, 1, d1, 0, 128) == cudaErrorInvalidDevice);

  cudaMemcpy3DPeerParms p3 = {};
  p3.srcPtr = make_cudaPitchedPtr(d1, 32, 32, 4);
  p3.srcDevice = 0;
  p3.dstPtr = make_cudaPitchedPtr(d2, 32, 32, 4);
  p3.dstDevice = 0;
  p3.extent = make_cudaExtent(32, 4, 1);
  CHECK(cudaMemcpy3DPeer(&p3) == cudaSuccess);
  CHECK(cudaMemcpy3DPeerAsync(&p3, nullptr) == cudaSuccess);
  /* A side that is both an array and memory is refused. tests/texture has the copies with arrays. */
  p3.srcArray = reinterpret_cast<cudaArray_t>(0x1234);
  CHECK(cudaMemcpy3DPeer(&p3) == cudaErrorInvalidValue);

  CHECK(cudaFree(d1) == cudaSuccess);
  CHECK(cudaFree(d2) == cudaSuccess);
}

}  // namespace

int main() {
  test_mempools();
  test_range_attrs_stream_attrs_and_l2();
  test_symbols_entry_points_and_peer();
  if (g_failures != 0) {
    fprintf(stderr, "check_runtime_ext: %d failure(s)\n", g_failures);
    return 1;
  }
  printf("check_runtime_ext: all 36 Runtime API extension checks passed\n");
  return 0;
}
