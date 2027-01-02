/* check_driver_ext.cpp — exhaustive unit tests for PR 2 Driver API extensions (+54 canonical -> 152/487):
 * Driver MemPools, real POSIX VMM (2 MiB granularity, VA aliasing, mprotect, retain/release),
 * managed advise/prefetch/range, context/device extensions, stream mem-ops (wait/write/batch/atomic),
 * stream attributes, cuGetProcAddress_v2, and Peer/P2P transfers.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cuda.h>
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
    fprintf(stderr, "FAIL check_driver_ext.cpp:%d: %s\n", line, expr);
    g_failures++;
  }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

void test_driver_mempools() {
  emu::rt::reset_all_for_test();
  CHECK(cuInit(0) == CUDA_SUCCESS);
  CUcontext pctx = nullptr;
  CHECK(cuDevicePrimaryCtxRetain(&pctx, 0) == CUDA_SUCCESS);
  CHECK(cuCtxSetCurrent(pctx) == CUDA_SUCCESS);

  CUmemoryPool dpool = nullptr, cpool = nullptr, lpool = nullptr, npool = nullptr;
  CHECK(cuDeviceGetDefaultMemPool(&dpool, 0) == CUDA_SUCCESS && dpool != nullptr);
  CHECK(cuDeviceGetMemPool(&cpool, 0) == CUDA_SUCCESS && cpool == dpool);
  CUmemLocation loc0 = {CU_MEM_LOCATION_TYPE_DEVICE, {0}};
  CHECK(cuMemGetDefaultMemPool(&lpool, &loc0, CU_MEM_ALLOCATION_TYPE_PINNED) == CUDA_SUCCESS && lpool == dpool);
  CHECK(cuMemGetMemPool(&lpool, &loc0, CU_MEM_ALLOCATION_TYPE_PINNED) == CUDA_SUCCESS && lpool == dpool);
  CHECK(cuMemPoolDestroy(dpool) == CUDA_ERROR_INVALID_VALUE);

  CUmemPoolProps props = {};
  props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
  props.handleTypes = CU_MEM_HANDLE_TYPE_NONE;
  props.location = loc0;
  CHECK(cuMemPoolCreate(&npool, &props) == CUDA_SUCCESS && npool != nullptr);
  CHECK(cuDeviceSetMemPool(0, npool) == CUDA_SUCCESS);
  CHECK(cuMemSetMemPool(&loc0, CU_MEM_ALLOCATION_TYPE_PINNED, npool) == CUDA_SUCCESS);

  CUmemAccess_flags af = CU_MEM_ACCESS_FLAGS_PROT_NONE;
  CHECK(cuMemPoolGetAccess(&af, npool, &loc0) == CUDA_SUCCESS && af == CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
  CUmemAccessDesc ad = {loc0, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
  CHECK(cuMemPoolSetAccess(npool, &ad, 1) == CUDA_SUCCESS);

  CUdeviceptr dptr = 0;
  CHECK(cuMemAllocFromPoolAsync(&dptr, 8192, npool, nullptr) == CUDA_SUCCESS && dptr != 0);
  uint64_t used = 0, zero = 0;
  CHECK(cuMemPoolGetAttribute(npool, CU_MEMPOOL_ATTR_USED_MEM_CURRENT, &used) == CUDA_SUCCESS && used == 8192u);
  CHECK(cuMemFreeAsync(dptr, nullptr) == CUDA_SUCCESS);
  CHECK(cuMemPoolSetAttribute(npool, CU_MEMPOOL_ATTR_USED_MEM_HIGH, &zero) == CUDA_SUCCESS);
  CHECK(cuMemPoolTrimTo(npool, 0) == CUDA_SUCCESS);
  CHECK(cuMemPoolDestroy(npool) == CUDA_SUCCESS);
}

void test_driver_vmm_real_aliasing() {
  emu::rt::reset_all_for_test();
  CHECK(cuInit(0) == CUDA_SUCCESS);
  CUcontext pctx = nullptr;
  CHECK(cuDevicePrimaryCtxRetain(&pctx, 0) == CUDA_SUCCESS);
  CHECK(cuCtxSetCurrent(pctx) == CUDA_SUCCESS);

  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = 0;
  size_t gmin = 0, grec = 0;
  CHECK(cuMemGetAllocationGranularity(&gmin, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS &&
        gmin == 2u * 1024u * 1024u);
  CHECK(cuMemGetAllocationGranularity(&grec, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) == CUDA_SUCCESS &&
        grec == 2u * 1024u * 1024u);

  CUmemGenericAllocationHandle h = 0, h_ret = 0;
  CHECK(cuMemCreate(&h, 123, &prop, 0) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuMemCreate(&h, gmin, &prop, 0) == CUDA_SUCCESS && h != 0);

  /* Reserve 2x granularity (4 MiB) and map the SAME physical handle twice -> true virtual ring-buffer aliasing! */
  CUdeviceptr va = 0;
  CHECK(cuMemAddressReserve(&va, 2 * gmin, 0, 0, 0) == CUDA_SUCCESS && (va % gmin) == 0);
  CHECK(cuMemMap(va, gmin, 0, h, 0) == CUDA_SUCCESS);
  CHECK(cuMemMap(va + gmin, gmin, 0, h, 0) == CUDA_SUCCESS);

  unsigned long long fl = 99;
  CHECK(cuMemGetAccess(&fl, &prop.location, va) == CUDA_SUCCESS && fl == CU_MEM_ACCESS_FLAGS_PROT_NONE);
  CUmemAccessDesc desc = {prop.location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
  CHECK(cuMemSetAccess(va, 2 * gmin, &desc, 1) == CUDA_SUCCESS);
  CHECK(cuMemGetAccess(&fl, &prop.location, va) == CUDA_SUCCESS && fl == CU_MEM_ACCESS_FLAGS_PROT_READWRITE);

  /* Write through first alias, read back through second alias! */
  const uint32_t magic = 0xDEADC0DEu;
  uint32_t seen = 0;
  CHECK(cuMemcpyHtoD(va + 128u, &magic, sizeof(magic)) == CUDA_SUCCESS);
  CHECK(cuMemcpyDtoH(&seen, va + gmin + 128u, sizeof(seen)) == CUDA_SUCCESS);
  CHECK(seen == magic);

  /* Address range & allocation property & retain handle */
  CUdeviceptr rbase = 0;
  size_t rsz = 0;
  CHECK(cuMemGetAddressRange(&rbase, &rsz, va + 256u) == CUDA_SUCCESS && rbase == va && rsz == gmin);
  CUmemAllocationProp pout = {};
  CHECK(cuMemGetAllocationPropertiesFromHandle(&pout, h) == CUDA_SUCCESS &&
        pout.type == CU_MEM_ALLOCATION_TYPE_PINNED && pout.location.id == 0);
  CHECK(cuMemRetainAllocationHandle(&h_ret, reinterpret_cast<void*>(static_cast<uintptr_t>(va + 64u))) == CUDA_SUCCESS &&
        h_ret == h);
  CHECK(cuMemRelease(h_ret) == CUDA_SUCCESS);

  CHECK(cuMemUnmap(va, gmin) == CUDA_SUCCESS);
  CHECK(cuMemUnmap(va + gmin, gmin) == CUDA_SUCCESS);
  CHECK(cuMemRelease(h) == CUDA_SUCCESS);
  CHECK(cuMemAddressFree(va, 2 * gmin) == CUDA_SUCCESS);
}

void test_driver_managed_ctx_dev_and_stream_ops() {
  emu::rt::reset_all_for_test();
  CHECK(cuInit(0) == CUDA_SUCCESS);
  CUcontext pctx = nullptr;
  CHECK(cuDevicePrimaryCtxRetain(&pctx, 0) == CUDA_SUCCESS);
  CHECK(cuCtxSetCurrent(pctx) == CUDA_SUCCESS);

  /* Device legacy props, compute cap, ctx ID, flags, events, L2 */
  int maj = 0, min = 0;
  CHECK(cuDeviceComputeCapability(&maj, &min, 0) == CUDA_SUCCESS && maj == 12 && min == 1);
  CUdevprop dprop = {};
  CHECK(cuDeviceGetProperties(&dprop, 0) == CUDA_SUCCESS &&
        dprop.maxThreadsPerBlock == 1024 && dprop.SIMDWidth == 32 && dprop.clockRate == 2418000);
  unsigned long long cid = 0, cid2 = 0;
  CHECK(cuCtxGetId(pctx, &cid) == CUDA_SUCCESS && cid != 0);
  CHECK(cuCtxGetId(nullptr, &cid2) == CUDA_SUCCESS && cid2 == cid);
  CHECK(cuCtxSetFlags(CU_CTX_SCHED_YIELD) == CUDA_SUCCESS);
  CHECK(cuCtxResetPersistingL2Cache() == CUDA_SUCCESS);

  CUevent ev = nullptr;
  CHECK(cuEventCreate(&ev, CU_EVENT_DEFAULT) == CUDA_SUCCESS);
  CHECK(cuCtxRecordEvent(pctx, ev) == CUDA_SUCCESS);
  CHECK(cuCtxWaitEvent(pctx, ev) == CUDA_SUCCESS);
  CHECK(cuEventDestroy(ev) == CUDA_SUCCESS);

  /* Managed advise / prefetch / range / attach */
  CUdeviceptr um = 0;
  CHECK(cuMemAllocManaged(&um, 4096, CU_MEM_ATTACH_GLOBAL) == CUDA_SUCCESS);
  CUmemLocation loc0 = {CU_MEM_LOCATION_TYPE_DEVICE, {0}};
  CHECK(cuMemAdvise(um, 4096, CU_MEM_ADVISE_SET_READ_MOSTLY, loc0) == CUDA_SUCCESS);
  CHECK(cuMemAdvise(um, 4096, CU_MEM_ADVISE_SET_PREFERRED_LOCATION, loc0) == CUDA_SUCCESS);
  CHECK(cuMemPrefetchAsync(um, 4096, loc0, 0, nullptr) == CUDA_SUCCESS);
  int rm = 0, pref = -99, lpf = -99;
  CHECK(cuMemRangeGetAttribute(&rm, sizeof(rm), CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY, um, 4096) == CUDA_SUCCESS && rm == 1);
  CUmem_range_attribute rattrs[2] = {CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION, CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION};
  void* rdata[2] = {&pref, &lpf};
  size_t rsz[2] = {sizeof(int), sizeof(int)};
  CHECK(cuMemRangeGetAttributes(rdata, rsz, rattrs, 2, um, 4096) == CUDA_SUCCESS && pref == 0 && lpf == 0);
  CHECK(cuStreamAttachMemAsync(nullptr, um, 0, CU_MEM_ATTACH_GLOBAL) == CUDA_SUCCESS);
  CHECK(cuMemFree(um) == CUDA_SUCCESS);

  /* Stream attributes, device, ctx_v2, and stream mem-ops */
  CUstream s1 = nullptr, s2 = nullptr;
  CHECK(cuStreamCreate(&s1, CU_STREAM_DEFAULT) == CUDA_SUCCESS);
  CHECK(cuStreamCreate(&s2, CU_STREAM_DEFAULT) == CUDA_SUCCESS);
  CUstreamAttrValue av = {}, av2 = {};
  av.syncPolicy = CU_SYNC_POLICY_SPIN;
  CHECK(cuStreamSetAttribute(s1, CU_STREAM_ATTRIBUTE_SYNCHRONIZATION_POLICY, &av) == CUDA_SUCCESS);
  CHECK(cuStreamCopyAttributes(s2, s1) == CUDA_SUCCESS);
  CHECK(cuStreamGetAttribute(s2, CU_STREAM_ATTRIBUTE_SYNCHRONIZATION_POLICY, &av2) == CUDA_SUCCESS &&
        av2.syncPolicy == CU_SYNC_POLICY_SPIN);

  CUdevice sdev = -1;
  CHECK(cuStreamGetDevice(s1, &sdev) == CUDA_SUCCESS && sdev == 0);
  CUcontext sc = nullptr;
  CUgreenCtx sgc = reinterpret_cast<CUgreenCtx>(0x1);
  CHECK(cuStreamGetCtx_v2(s1, &sc, &sgc) == CUDA_SUCCESS && sc == pctx && sgc == nullptr);

  CUdeviceptr buf = 0;
  CHECK(cuMemAlloc(&buf, 64) == CUDA_SUCCESS);
  CHECK(cuMemsetD32(buf, 0, 16) == CUDA_SUCCESS);
  CHECK(cuStreamWriteValue32(s1, buf, 0x11223344u, CU_STREAM_WRITE_VALUE_DEFAULT) == CUDA_SUCCESS);
  CHECK(cuStreamWaitValue32(s1, buf, 0x11223344u, CU_STREAM_WAIT_VALUE_EQ) == CUDA_SUCCESS);
  CHECK(cuStreamWaitValue32(s1, buf, 0x99999999u, CU_STREAM_WAIT_VALUE_EQ) == CUDA_ERROR_TIMEOUT); /* fail-closed! */
  CHECK(cuStreamWriteValue64(s1, buf + 8u, 0x0102030405060708ull, CU_STREAM_WRITE_VALUE_DEFAULT) == CUDA_SUCCESS);
  CHECK(cuStreamWaitValue64(s1, buf + 8u, 0x0102030405060700ull, CU_STREAM_WAIT_VALUE_GEQ) == CUDA_SUCCESS);

  CUstreamBatchMemOpParams bops[4] = {};
  bops[0].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
  bops[0].writeValue.address = buf + 16u;
  bops[0].writeValue.value = 10u;
  bops[1].atomicReduction.operation = CU_STREAM_MEM_OP_ATOMIC_REDUCTION;
  bops[1].atomicReduction.reductionOp = CU_STREAM_ATOMIC_REDUCTION_OP_ADD;
  bops[1].atomicReduction.dataType = CU_STREAM_ATOMIC_REDUCTION_UNSIGNED_32;
  bops[1].atomicReduction.address = buf + 16u;
  bops[1].atomicReduction.value = 32u;
  bops[2].memoryBarrier.operation = CU_STREAM_MEM_OP_BARRIER;
  bops[2].memoryBarrier.flags = CU_STREAM_MEMORY_BARRIER_TYPE_SYS;
  bops[3].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
  bops[3].waitValue.address = buf + 16u;
  bops[3].waitValue.value = 42u;
  bops[3].waitValue.flags = CU_STREAM_WAIT_VALUE_EQ;
  CHECK(cuStreamBatchMemOp(s1, 4, bops, 0) == CUDA_SUCCESS);

  uint32_t out_w = 0;
  CHECK(cuMemcpyDtoH(&out_w, buf + 16u, sizeof(out_w)) == CUDA_SUCCESS && out_w == 42u);
  CHECK(cuMemFree(buf) == CUDA_SUCCESS);
  CHECK(cuStreamDestroy(s1) == CUDA_SUCCESS);
  CHECK(cuStreamDestroy(s2) == CUDA_SUCCESS);
}

void test_proc_address_and_peer() {
  emu::rt::reset_all_for_test();
  CHECK(cuInit(0) == CUDA_SUCCESS);
  CUcontext pctx = nullptr;
  CHECK(cuDevicePrimaryCtxRetain(&pctx, 0) == CUDA_SUCCESS);
  CHECK(cuCtxSetCurrent(pctx) == CUDA_SUCCESS);

  /* cuGetProcAddress: look up and actually invoke cuDriverGetVersion through returned pointer! */
  void* pfn = nullptr;
  CUdriverProcAddressQueryResult qs = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
  CHECK(cuGetProcAddress("cuDriverGetVersion", &pfn, 12000, CU_GET_PROC_ADDRESS_DEFAULT, &qs) == CUDA_SUCCESS &&
        qs == CU_GET_PROC_ADDRESS_SUCCESS && pfn != nullptr);
  using FnVer = CUresult(CUDAAPI*)(int*);
  int ver = 0;
  CHECK(reinterpret_cast<FnVer>(pfn)(&ver) == CUDA_SUCCESS && ver == 13000);

  CHECK(cuGetProcAddress("cuMemAllocAsync", &pfn, 2000, CU_GET_PROC_ADDRESS_DEFAULT, &qs) == CUDA_SUCCESS &&
        qs == CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT && pfn == nullptr);
  CHECK(cuGetProcAddress("cuMissingSymbol", &pfn, 12000, CU_GET_PROC_ADDRESS_DEFAULT, &qs) == CUDA_SUCCESS &&
        qs == CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND && pfn == nullptr);

  /* Peer / P2P */
  int pv = 0;
  CHECK(cuDeviceGetP2PAttribute(&pv, CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED, 0, 0) == CUDA_ERROR_INVALID_DEVICE);
  CHECK(cuCtxEnablePeerAccess(pctx, 0) == CUDA_ERROR_PEER_ACCESS_UNSUPPORTED);
  CHECK(cuCtxDisablePeerAccess(pctx) == CUDA_ERROR_PEER_ACCESS_NOT_ENABLED);

  CUdeviceptr a = 0, b = 0;
  CHECK(cuMemAlloc(&a, 128) == CUDA_SUCCESS);
  CHECK(cuMemAlloc(&b, 128) == CUDA_SUCCESS);
  CHECK(cuMemsetD8(a, 0x5Cu, 128) == CUDA_SUCCESS);
  CHECK(cuMemcpyPeer(b, pctx, a, pctx, 128) == CUDA_SUCCESS);
  CHECK(cuMemcpyPeerAsync(b, pctx, a, pctx, 128, nullptr) == CUDA_SUCCESS);
  CUDA_MEMCPY3D_PEER p3 = {};
  p3.srcMemoryType = CU_MEMORYTYPE_DEVICE;
  p3.srcDevice = a;
  p3.srcContext = pctx;
  p3.srcPitch = 32;
  p3.srcHeight = 4;
  p3.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  p3.dstDevice = b;
  p3.dstContext = pctx;
  p3.dstPitch = 32;
  p3.dstHeight = 4;
  p3.WidthInBytes = 32;
  p3.Height = 4;
  p3.Depth = 1;
  CHECK(cuMemcpy3DPeer(&p3) == CUDA_SUCCESS);
  CHECK(cuMemcpy3DPeerAsync(&p3, nullptr) == CUDA_SUCCESS);
  p3.dstMemoryType = CU_MEMORYTYPE_ARRAY;
  p3.dstArray = reinterpret_cast<CUarray>(static_cast<uintptr_t>(0x40));
  CHECK(cuMemcpy3DPeer(&p3) == CUDA_ERROR_NOT_SUPPORTED);

  CHECK(cuMemFree(a) == CUDA_SUCCESS);
  CHECK(cuMemFree(b) == CUDA_SUCCESS);
}

}  // namespace

int main() {
  test_driver_mempools();
  test_driver_vmm_real_aliasing();
  test_driver_managed_ctx_dev_and_stream_ops();
  test_proc_address_and_peer();
  if (g_failures != 0) {
    fprintf(stderr, "check_driver_ext: %d failure(s)\n", g_failures);
    return 1;
  }
  printf("check_driver_ext: all 54 canonical Driver API extension checks passed\n");
  return 0;
}
