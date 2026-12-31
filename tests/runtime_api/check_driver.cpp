/* check_driver.cpp — exhaustive unit tests for all 98 canonical CUDA Driver API entry points
 * in emu/include/cuda.h, including pre-init gating, contexts, primary contexts, 1D/2D/3D memory
 * operations, alignment checks, pointer attributes, streams, events, callbacks, fail-closed
 * CUarray rejection, and Runtime <-> Driver interoperability.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cuda.h>
#include <cuda_runtime_api.h>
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
    fprintf(stderr, "FAIL check_driver.cpp:%d: %s\n", line, expr);
    g_failures++;
  }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

struct DrvCbRecord {
  int calls = 0;
  CUresult seen_status = CUDA_ERROR_UNKNOWN;
  CUresult reent_cu = CUDA_SUCCESS;
};

static void CUDA_CB drv_host_fn(void* ud) {
  DrvCbRecord* r = static_cast<DrvCbRecord*>(ud);
  r->calls++;
  int cnt = 0;
  r->reent_cu = cuDeviceGetCount(&cnt);
}

static void CUDA_CB drv_stream_cb(CUstream, CUresult status, void* ud) {
  DrvCbRecord* r = static_cast<DrvCbRecord*>(ud);
  r->calls++;
  r->seen_status = status;
  r->reent_cu = cuCtxSynchronize();
}

void test_init_errors_and_devices() {
  emu::rt::reset_all_for_test();

  /* Error string lookups work even before cuInit */
  const char* ename = nullptr;
  const char* estr = nullptr;
  CHECK(cuGetErrorName(CUDA_SUCCESS, &ename) == CUDA_SUCCESS && strcmp(ename, "CUDA_SUCCESS") == 0);
  CHECK(cuGetErrorString(CUDA_SUCCESS, &estr) == CUDA_SUCCESS && strcmp(estr, "no error") == 0);
  CHECK(cuGetErrorName(CUDA_ERROR_NOT_INITIALIZED, &ename) == CUDA_SUCCESS && strcmp(ename, "CUDA_ERROR_NOT_INITIALIZED") == 0);
  CHECK(cuGetErrorName(static_cast<CUresult>(77777), &ename) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuGetErrorString(static_cast<CUresult>(77777), &estr) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuGetErrorName(CUDA_SUCCESS, nullptr) == CUDA_ERROR_INVALID_VALUE);

  /* Driver API calls before cuInit fail with CUDA_ERROR_NOT_INITIALIZED */
  int cnt = -1;
  CUdevice dev = -1;
  CHECK(cuDeviceGetCount(&cnt) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuDeviceGet(&dev, 0) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuInit(1) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuInit(0) == CUDA_SUCCESS);

  int drv_v = 0;
  CHECK(cuDriverGetVersion(nullptr) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuDriverGetVersion(&drv_v) == CUDA_SUCCESS && drv_v == 13000);
  CHECK(cuDeviceGetCount(&cnt) == CUDA_SUCCESS && cnt == 1);
  CHECK(cuDeviceGet(&dev, -1) == CUDA_ERROR_INVALID_DEVICE);
  CHECK(cuDeviceGet(&dev, 1) == CUDA_ERROR_INVALID_DEVICE);
  CHECK(cuDeviceGet(&dev, 0) == CUDA_SUCCESS && dev == 0);

  char name[64] = {};
  CHECK(cuDeviceGetName(name, sizeof(name), dev) == CUDA_SUCCESS && strcmp(name, "NVIDIA GB10") == 0);
  CHECK(cuDeviceGetName(name, 0, dev) == CUDA_ERROR_INVALID_VALUE);

  CUuuid uuid = {};
  CHECK(cuDeviceGetUuid(nullptr, dev) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuDeviceGetUuid(&uuid, dev) == CUDA_SUCCESS);
  bool any_nz = false;
  for (int i = 0; i < 16; ++i) any_nz |= (uuid.bytes[i] != 0);
  CHECK(any_nz);

  size_t total = 0;
  CHECK(cuDeviceTotalMem(&total, dev) == CUDA_SUCCESS && total == 130594021376ull);

  int sm_count = 0, warp = 0, major = 0, minor = 0;
  CHECK(cuDeviceGetAttribute(&sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) == CUDA_SUCCESS && sm_count == 48);
  CHECK(cuDeviceGetAttribute(&warp, CU_DEVICE_ATTRIBUTE_WARP_SIZE, dev) == CUDA_SUCCESS && warp == 32);
  CHECK(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) == CUDA_SUCCESS && major == 12);
  CHECK(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) == CUDA_SUCCESS && minor == 1);
  CHECK(cuDeviceGetAttribute(&warp, static_cast<CUdevice_attribute>(0), dev) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuDeviceGetAttribute(&warp, static_cast<CUdevice_attribute>(148), dev) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuDeviceGetAttribute(&warp, CU_DEVICE_ATTRIBUTE_WARP_SIZE, 1) == CUDA_ERROR_INVALID_DEVICE);

  char pci[32] = {};
  CUdevice by_pci = -1;
  CHECK(cuDeviceGetPCIBusId(pci, sizeof(pci), dev) == CUDA_SUCCESS && strcmp(pci, "000F:01:00.0") == 0);
  CHECK(cuDeviceGetByPCIBusId(&by_pci, pci) == CUDA_SUCCESS && by_pci == 0);
  CHECK(cuDeviceGetByPCIBusId(&by_pci, "0000:FF:00.0") == CUDA_ERROR_INVALID_DEVICE);

  int can_peer = -1;
  CHECK(cuDeviceCanAccessPeer(&can_peer, dev, dev) == CUDA_SUCCESS && can_peer == 0);
  CHECK(cuDeviceCanAccessPeer(&can_peer, dev, 1) == CUDA_ERROR_INVALID_DEVICE);
}

void test_primary_and_explicit_contexts() {
  emu::rt::reset_all_for_test();
  CHECK(cuInit(0) == CUDA_SUCCESS);
  CUdevice dev = 0;

  /* Primary context lifecycle */
  unsigned int pflags = 999u;
  int active = -1;
  CHECK(cuDevicePrimaryCtxGetState(dev, &pflags, &active) == CUDA_SUCCESS && pflags == 0u && active == 0);
  CHECK(cuDevicePrimaryCtxSetFlags(dev, CU_CTX_SCHED_YIELD | CU_CTX_MAP_HOST) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuDevicePrimaryCtxSetFlags(dev, CU_CTX_SCHED_YIELD) == CUDA_SUCCESS);
  CHECK(cuDevicePrimaryCtxGetState(dev, &pflags, &active) == CUDA_SUCCESS &&
        pflags == CU_CTX_SCHED_YIELD && active == 0);

  CUcontext pctx = nullptr;
  CHECK(cuDevicePrimaryCtxRetain(&pctx, dev) == CUDA_SUCCESS && pctx != nullptr);
  CHECK(cuDevicePrimaryCtxGetState(dev, &pflags, &active) == CUDA_SUCCESS && active == 1);
  CHECK(cuDevicePrimaryCtxSetFlags(dev, CU_CTX_SCHED_YIELD) == CUDA_SUCCESS);
  CHECK(cuCtxPushCurrent(pctx) == CUDA_SUCCESS);

  CUcontext cur = nullptr;
  CHECK(cuCtxGetCurrent(&cur) == CUDA_SUCCESS && cur == pctx);
  CUdevice cdev = -1;
  CHECK(cuCtxGetDevice(&cdev) == CUDA_SUCCESS && cdev == 0);
  unsigned int cflags = 0;
  CHECK(cuCtxGetFlags(&cflags) == CUDA_SUCCESS && cflags == (CU_CTX_SCHED_YIELD | CU_CTX_MAP_HOST));

  unsigned int api_ver = 0;
  CHECK(cuCtxGetApiVersion(pctx, &api_ver) == CUDA_SUCCESS && api_ver == 3020u);
  int lo = 99, hi = 99;
  CHECK(cuCtxGetStreamPriorityRange(&lo, &hi) == CUDA_SUCCESS && lo == 0 && hi == -5);

  /* Context limits, cache config, shared mem config */
  size_t lim = 0;
  CHECK(cuCtxGetLimit(&lim, CU_LIMIT_STACK_SIZE) == CUDA_SUCCESS && lim == 1024u);
  CHECK(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 2048u) == CUDA_SUCCESS);
  CHECK(cuCtxGetLimit(&lim, CU_LIMIT_STACK_SIZE) == CUDA_SUCCESS && lim == 2048u);
  CHECK(cuCtxGetLimit(&lim, CU_LIMIT_DEV_RUNTIME_SYNC_DEPTH) == CUDA_ERROR_UNSUPPORTED_LIMIT);

  CUfunc_cache fc = CU_FUNC_CACHE_PREFER_EQUAL;
  CHECK(cuCtxGetCacheConfig(&fc) == CUDA_SUCCESS && fc == CU_FUNC_CACHE_PREFER_NONE);
  CHECK(cuCtxSetCacheConfig(CU_FUNC_CACHE_PREFER_L1) == CUDA_SUCCESS);
  CHECK(cuCtxGetCacheConfig(&fc) == CUDA_SUCCESS && fc == CU_FUNC_CACHE_PREFER_L1);

  CUsharedconfig sc = CU_SHARED_MEM_CONFIG_EIGHT_BYTE_BANK_SIZE;
  CHECK(cuCtxGetSharedMemConfig(&sc) == CUDA_SUCCESS && sc == CU_SHARED_MEM_CONFIG_FOUR_BYTE_BANK_SIZE);
  CHECK(cuCtxSetSharedMemConfig(CU_SHARED_MEM_CONFIG_EIGHT_BYTE_BANK_SIZE) == CUDA_SUCCESS);
  CHECK(cuCtxGetSharedMemConfig(&sc) == CUDA_SUCCESS && sc == CU_SHARED_MEM_CONFIG_FOUR_BYTE_BANK_SIZE);

  CHECK(cuCtxSynchronize() == CUDA_SUCCESS);
  CHECK(cuCtxDestroy(pctx) == CUDA_ERROR_INVALID_CONTEXT); /* cannot destroy primary ctx directly */

  /* Explicit context v2 / v3 / v4 + push/pop/setCurrent */
  CUcontext c2 = nullptr, c3 = nullptr, c4 = nullptr, popped = nullptr;
  CHECK(cuCtxCreate_v2(&c2, CU_CTX_SCHED_SPIN, dev) == CUDA_SUCCESS && c2 != nullptr);
  CHECK(cuCtxGetCurrent(&cur) == CUDA_SUCCESS && cur == c2);
  CHECK(cuCtxGetFlags(&cflags) == CUDA_SUCCESS && cflags == CU_CTX_SCHED_SPIN);
  CHECK(cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == c2);
  CHECK(cuCtxGetCurrent(&cur) == CUDA_SUCCESS && cur == pctx);

  CUexecAffinityParam aff = {};
  CHECK(cuCtxCreate_v3(&c3, &aff, 1, 0, dev) == CUDA_SUCCESS && c3 != nullptr);
  CHECK(cuCtxDestroy(c3) == CUDA_SUCCESS);

  CUctxCreateParams c4p = {};
  CHECK(cuCtxCreate_v4(&c4, &c4p, 0, dev) == CUDA_SUCCESS && c4 != nullptr);
  CHECK(cuCtxSetCurrent(c2) == CUDA_SUCCESS);
  CHECK(cuCtxGetCurrent(&cur) == CUDA_SUCCESS && cur == c2);
  CHECK(cuCtxDestroy(c4) == CUDA_SUCCESS);
  CHECK(cuCtxDestroy(c2) == CUDA_SUCCESS);

  CHECK(cuDevicePrimaryCtxRelease(dev) == CUDA_SUCCESS);
  CHECK(cuDevicePrimaryCtxGetState(dev, &pflags, &active) == CUDA_SUCCESS && active == 0);
  CHECK(cuDevicePrimaryCtxReset(dev) == CUDA_SUCCESS);
}

void test_driver_memory_and_pointers() {
  emu::rt::reset_all_for_test();
  CHECK(cuInit(0) == CUDA_SUCCESS);
  CUcontext pctx = nullptr;
  CHECK(cuDevicePrimaryCtxRetain(&pctx, 0) == CUDA_SUCCESS);
  CHECK(cuCtxSetCurrent(pctx) == CUDA_SUCCESS);

  /* cuMemGetInfo + cuMemAlloc + cuMemGetAddressRange + cuMemFree */
  size_t mf = 0, mt = 0;
  CHECK(cuMemGetInfo(&mf, &mt) == CUDA_SUCCESS && mt == 130594021376ull && mf == mt);

  CUdeviceptr d1 = 0, d2 = 0;
  CHECK(cuMemAlloc(&d1, 0) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuMemAlloc(nullptr, 64) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuMemAlloc(&d1, 512) == CUDA_SUCCESS && d1 != 0);
  CHECK(cuMemAlloc(&d2, 512) == CUDA_SUCCESS && d2 != 0);

  CUdeviceptr base = 0;
  size_t sz = 0;
  CHECK(cuMemGetAddressRange(&base, &sz, d1 + 100u) == CUDA_SUCCESS && base == d1 && sz == 512u);
  base = 99; sz = 99;
  CHECK(cuMemGetAddressRange(&base, &sz, static_cast<CUdeviceptr>(0x1000u)) == CUDA_ERROR_NOT_FOUND && base == 0 && sz == 0);

  /* cuMemcpyHtoD / DtoH / DtoD / cuMemcpy + Async */
  std::vector<uint8_t> h_in(512), h_out(512, 0);
  for (size_t i = 0; i < 512; ++i) h_in[i] = uint8_t((i * 11u + 3u) & 0xffu);
  CHECK(cuMemcpyHtoD(d1, h_in.data(), 512) == CUDA_SUCCESS);
  CHECK(cuMemcpyDtoD(d2, d1, 512) == CUDA_SUCCESS);
  CHECK(cuMemcpyDtoH(h_out.data(), d2, 512) == CUDA_SUCCESS);
  CHECK(memcmp(h_in.data(), h_out.data(), 512) == 0);

  std::fill(h_out.begin(), h_out.end(), 0);
  CHECK(cuMemcpyHtoDAsync(d1, h_in.data(), 512, nullptr) == CUDA_SUCCESS);
  CHECK(cuMemcpyDtoDAsync(d2, d1, 512, nullptr) == CUDA_SUCCESS);
  CHECK(cuMemcpyDtoHAsync(h_out.data(), d2, 512, nullptr) == CUDA_SUCCESS);
  CHECK(memcmp(h_in.data(), h_out.data(), 512) == 0);

  std::fill(h_out.begin(), h_out.end(), 0);
  CHECK(cuMemcpy(d2, d1, 512) == CUDA_SUCCESS);
  CHECK(cuMemcpyAsync(reinterpret_cast<CUdeviceptr>(h_out.data()), d2, 512, nullptr) == CUDA_SUCCESS);
  CHECK(memcmp(h_in.data(), h_out.data(), 512) == 0);

  /* cuMemsetD8/D16/D32 + Async + alignment errors */
  CHECK(cuMemsetD8(d1, 0xA5u, 512) == CUDA_SUCCESS);
  CHECK(cuMemsetD16(d1 + 1u, 0x1234u, 4) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuMemsetD16(d1, 0xBEEFu, 16) == CUDA_SUCCESS);
  CHECK(cuMemsetD32(d1 + 2u, 0x12345678u, 4) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuMemsetD32(d1 + 64u, 0xCAFEBABEu, 8) == CUDA_SUCCESS);
  CHECK(cuMemsetD8Async(d1 + 128u, 0x5Au, 16, nullptr) == CUDA_SUCCESS);
  CHECK(cuMemsetD16Async(d1 + 160u, 0x4321u, 8, nullptr) == CUDA_SUCCESS);
  CHECK(cuMemsetD32Async(d1 + 192u, 0xDEADBEEFu, 4, nullptr) == CUDA_SUCCESS);
  CHECK(cuMemcpyDtoH(h_out.data(), d1, 512) == CUDA_SUCCESS);
  uint16_t w16 = 0; uint32_t w32 = 0;
  memcpy(&w16, h_out.data(), 2); CHECK(w16 == 0xBEEFu);
  memcpy(&w32, h_out.data() + 64, 4); CHECK(w32 == 0xCAFEBABEu);
  CHECK(h_out[128] == 0x5Au);
  memcpy(&w16, h_out.data() + 160, 2); CHECK(w16 == 0x4321u);
  memcpy(&w32, h_out.data() + 192, 4); CHECK(w32 == 0xDEADBEEFu);

  /* cuMemAllocPitch + cuMemsetD2D8/16/32 + Async + cuMemcpy2D/Unaligned/Async */
  CUdeviceptr dp = 0;
  size_t pitch = 99u;
  CHECK(cuMemAllocPitch(&dp, &pitch, 100, 6, 3) == CUDA_ERROR_INVALID_VALUE && pitch == 0u);
  CHECK(cuMemAllocPitch(&dp, &pitch, 100, 6, 4) == CUDA_SUCCESS && pitch == 512u);
  CHECK(cuMemsetD2D8(dp, pitch, 0x11u, 100, 6) == CUDA_SUCCESS);
  CHECK(cuMemsetD2D8Async(dp, pitch, 0x22u, 100, 6, nullptr) == CUDA_SUCCESS);
  CHECK(cuMemsetD2D16(dp, pitch, 0x3344u, 32, 4) == CUDA_SUCCESS);
  CHECK(cuMemsetD2D16Async(dp, pitch, 0x5566u, 32, 4, nullptr) == CUDA_SUCCESS);
  CHECK(cuMemsetD2D32(dp, pitch, 0x778899AAu, 16, 4) == CUDA_SUCCESS);
  CHECK(cuMemsetD2D32Async(dp, pitch, 0x11223344u, 16, 4, nullptr) == CUDA_SUCCESS);

  std::vector<uint8_t> h2(64 * 4, 0);
  CUDA_MEMCPY2D c2 = {};
  c2.srcMemoryType = CU_MEMORYTYPE_DEVICE;
  c2.srcDevice = dp;
  c2.srcPitch = pitch;
  c2.dstMemoryType = CU_MEMORYTYPE_HOST;
  c2.dstHost = h2.data();
  c2.dstPitch = 64;
  c2.WidthInBytes = 64;
  c2.Height = 4;
  CHECK(cuMemcpy2D(&c2) == CUDA_SUCCESS);
  memcpy(&w32, h2.data(), 4); CHECK(w32 == 0x11223344u);
  std::fill(h2.begin(), h2.end(), 0);
  CHECK(cuMemcpy2DUnaligned(&c2) == CUDA_SUCCESS);
  memcpy(&w32, h2.data(), 4); CHECK(w32 == 0x11223344u);
  std::fill(h2.begin(), h2.end(), 0);
  CHECK(cuMemcpy2DAsync(&c2, nullptr) == CUDA_SUCCESS);
  memcpy(&w32, h2.data(), 4); CHECK(w32 == 0x11223344u);

  /* Fail-closed CUarray in cuMemcpy2D & cuMemcpy3D */
  CUDA_MEMCPY2D c2_arr = c2;
  c2_arr.srcMemoryType = CU_MEMORYTYPE_ARRAY;
  CHECK(cuMemcpy2D(&c2_arr) == CUDA_ERROR_INVALID_VALUE);  // no array
  c2_arr.srcArray = reinterpret_cast<CUarray>(static_cast<uintptr_t>(0x40));
  CHECK(cuMemcpy2D(&c2_arr) == CUDA_ERROR_NOT_SUPPORTED);

  /* cuMemcpy3D + cuMemcpy3DAsync */
  std::vector<uint8_t> h3_src(16 * 3 * 2), h3_dst(16 * 3 * 2, 0);
  for (size_t i = 0; i < h3_src.size(); ++i) h3_src[i] = uint8_t(i + 7u);
  CUDA_MEMCPY3D c3 = {};
  c3.srcMemoryType = CU_MEMORYTYPE_HOST;
  c3.srcHost = h3_src.data();
  c3.srcPitch = 16;
  c3.srcHeight = 3;
  c3.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  c3.dstDevice = dp;
  c3.dstPitch = pitch;
  c3.dstHeight = 3;
  c3.WidthInBytes = 16;
  c3.Height = 3;
  c3.Depth = 2;
  CHECK(cuMemcpy3D(&c3) == CUDA_SUCCESS);
  CUDA_MEMCPY3D c3_back = {};
  c3_back.srcMemoryType = CU_MEMORYTYPE_DEVICE;
  c3_back.srcDevice = dp;
  c3_back.srcPitch = pitch;
  c3_back.srcHeight = 3;
  c3_back.dstMemoryType = CU_MEMORYTYPE_HOST;
  c3_back.dstHost = h3_dst.data();
  c3_back.dstPitch = 16;
  c3_back.dstHeight = 3;
  c3_back.WidthInBytes = 16;
  c3_back.Height = 3;
  c3_back.Depth = 2;
  CHECK(cuMemcpy3DAsync(&c3_back, nullptr) == CUDA_SUCCESS);
  CHECK(memcmp(h3_src.data(), h3_dst.data(), h3_src.size()) == 0);
  CUDA_MEMCPY3D c3_arr = c3;
  c3_arr.dstMemoryType = CU_MEMORYTYPE_ARRAY;
  CHECK(cuMemcpy3D(&c3_arr) == CUDA_ERROR_INVALID_VALUE);  // no array
  c3_arr.dstArray = reinterpret_cast<CUarray>(static_cast<uintptr_t>(0x40));
  CHECK(cuMemcpy3D(&c3_arr) == CUDA_ERROR_NOT_SUPPORTED);

  /* Host alloc, host register, managed, stream-ordered async alloc */
  void* hp = nullptr;
  void* hp2 = nullptr;
  CHECK(cuMemAllocHost(&hp, 128) == CUDA_SUCCESS && hp != nullptr);
  CHECK(cuMemHostAlloc(&hp2, 128, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE) == CUDA_SUCCESS && hp2 != nullptr);
  CUdeviceptr hdp = 0;
  unsigned int hfl = 0;
  CHECK(cuMemHostGetDevicePointer(&hdp, hp2, 0) == CUDA_SUCCESS && hdp == reinterpret_cast<CUdeviceptr>(hp2));
  CHECK(cuMemHostGetFlags(&hfl, hp2) == CUDA_SUCCESS && hfl == CU_MEMHOSTALLOC_DEVICEMAP);
  CHECK(cuMemFreeHost(hp) == CUDA_SUCCESS);
  CHECK(cuMemFreeHost(hp2) == CUDA_SUCCESS);

  alignas(64) uint8_t reg[128] = {};
  CHECK(cuMemHostRegister(reg, sizeof(reg), CU_MEMHOSTREGISTER_DEVICEMAP) == CUDA_SUCCESS);
  CHECK(cuMemHostRegister(reg, sizeof(reg), 0) == CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED);
  CHECK(cuMemHostUnregister(reg) == CUDA_SUCCESS);
  CHECK(cuMemHostUnregister(reg) == CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED);

  CUdeviceptr um = 0, da = 0;
  CHECK(cuMemAllocManaged(&um, 256, CU_MEM_ATTACH_GLOBAL) == CUDA_SUCCESS && um != 0);
  CHECK(cuMemAllocAsync(&da, 128, nullptr) == CUDA_SUCCESS && da != 0);
  CHECK(cuMemFreeAsync(da, nullptr) == CUDA_SUCCESS);

  /* cuPointerGetAttribute, cuPointerGetAttributes, cuPointerSetAttribute */
  unsigned int mt_out = 0, is_managed = 0, sync_memops = 0;
  int dev_ord = -1;
  uint64_t buf_id = 0;
  CUpointer_attribute attrs[4] = {
    CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
    CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
    CU_POINTER_ATTRIBUTE_IS_MANAGED,
    CU_POINTER_ATTRIBUTE_BUFFER_ID
  };
  void* ptrs[4] = {&mt_out, &dev_ord, &is_managed, &buf_id};
  CHECK(cuPointerGetAttributes(4, attrs, ptrs, um) == CUDA_SUCCESS);
  CHECK(mt_out == CU_MEMORYTYPE_DEVICE && dev_ord == 0 && is_managed == 1 && buf_id != 0);
  unsigned int set_val = 1u;
  CHECK(cuPointerSetAttribute(&set_val, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, um) == CUDA_SUCCESS);
  CHECK(cuPointerGetAttribute(&sync_memops, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, um) == CUDA_SUCCESS && sync_memops == 1u);

  /* Runtime <-> Driver interoperability: free cuMemAlloc via cudaFree, and vice-versa */
  void* rt_ptr = nullptr;
  CHECK(cudaMalloc(&rt_ptr, 64) == cudaSuccess);
  CHECK(cuMemFree(reinterpret_cast<CUdeviceptr>(rt_ptr)) == CUDA_SUCCESS);
  CHECK(cudaFree(reinterpret_cast<void*>(static_cast<uintptr_t>(d1))) == cudaSuccess);

  CHECK(cuMemFree(d2) == CUDA_SUCCESS);
  CHECK(cuMemFree(dp) == CUDA_SUCCESS);
  CHECK(cuMemFree(um) == CUDA_SUCCESS);
  CHECK(cuMemFree(0) == CUDA_SUCCESS);
}

void test_driver_streams_events_and_callbacks() {
  emu::rt::reset_all_for_test();
  CHECK(cuInit(0) == CUDA_SUCCESS);
  CUcontext pctx = nullptr;
  CHECK(cuDevicePrimaryCtxRetain(&pctx, 0) == CUDA_SUCCESS);
  CHECK(cuCtxSetCurrent(pctx) == CUDA_SUCCESS);

  CUstream s1 = nullptr, s2 = nullptr;
  CHECK(cuStreamCreate(&s1, CU_STREAM_DEFAULT) == CUDA_SUCCESS && s1 != nullptr);
  CHECK(cuStreamCreateWithPriority(&s2, CU_STREAM_NON_BLOCKING, -99) == CUDA_SUCCESS && s2 != nullptr);

  unsigned int sfl = 99;
  int sprio = 99;
  unsigned long long sid = 0;
  CUcontext sctx = nullptr;
  CUstreamCaptureStatus cap = CU_STREAM_CAPTURE_STATUS_INVALIDATED;
  CHECK(cuStreamGetFlags(s2, &sfl) == CUDA_SUCCESS && sfl == CU_STREAM_NON_BLOCKING);
  CHECK(cuStreamGetPriority(s2, &sprio) == CUDA_SUCCESS && sprio == -5);
  CHECK(cuStreamGetId(s2, &sid) == CUDA_SUCCESS && sid != 0);
  CHECK(cuStreamGetCtx(s2, &sctx) == CUDA_SUCCESS && sctx == pctx);
  CHECK(cuStreamIsCapturing(s2, &cap) == CUDA_SUCCESS && cap == CU_STREAM_CAPTURE_STATUS_NONE);
  CHECK(cuStreamQuery(s1) == CUDA_SUCCESS);
  CHECK(cuStreamSynchronize(s1) == CUDA_SUCCESS);

  DrvCbRecord r1, r2;
  CHECK(cuLaunchHostFunc(s1, drv_host_fn, &r1) == CUDA_SUCCESS);
  CHECK(r1.calls == 1 && r1.reent_cu == CUDA_ERROR_NOT_PERMITTED);
  CHECK(cuStreamAddCallback(s1, drv_stream_cb, &r2, 1) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuStreamAddCallback(s1, drv_stream_cb, &r2, 0) == CUDA_SUCCESS);
  CHECK(r2.calls == 1 && r2.seen_status == CUDA_SUCCESS && r2.reent_cu == CUDA_ERROR_NOT_PERMITTED);

  CUevent e1 = nullptr, e2 = nullptr;
  CHECK(cuEventCreate(&e1, CU_EVENT_DEFAULT) == CUDA_SUCCESS);
  CHECK(cuEventCreate(&e2, CU_EVENT_DEFAULT) == CUDA_SUCCESS);
  CHECK(cuEventQuery(e1) == CUDA_SUCCESS);
  CHECK(cuEventSynchronize(e1) == CUDA_SUCCESS);
  CHECK(cuEventRecord(e1, s1) == CUDA_SUCCESS);
  CHECK(cuEventRecordWithFlags(e2, s1, CU_EVENT_RECORD_DEFAULT) == CUDA_SUCCESS);
  float ms = -1.0f;
  CHECK(cuEventElapsedTime(&ms, e1, e2) == CUDA_SUCCESS && ms >= 0.0f);
  CHECK(cuStreamWaitEvent(s2, e2, 0) == CUDA_SUCCESS);

  /* Runtime <-> Driver stream/event interoperability */
  CHECK(cudaStreamSynchronize(s1) == cudaSuccess);
  CHECK(cudaEventSynchronize(e2) == cudaSuccess);

  CHECK(cuEventDestroy(e1) == CUDA_SUCCESS);
  CHECK(cuEventDestroy(e2) == CUDA_SUCCESS);
  CHECK(cuStreamDestroy(s1) == CUDA_SUCCESS);
  CHECK(cuStreamDestroy(s2) == CUDA_SUCCESS);
}

}  // namespace

int main() {
  test_init_errors_and_devices();
  test_primary_and_explicit_contexts();
  test_driver_memory_and_pointers();
  test_driver_streams_events_and_callbacks();
  if (g_failures != 0) {
    fprintf(stderr, "check_driver: %d failure(s)\n", g_failures);
    return 1;
  }
  printf("check_driver: all 98 canonical Driver API checks passed\n");
  return 0;
}
