/* check_driver_tensormap.cpp — unit tests for PR 5 TMA TensorMap, Multicast, Checkpoint & Diag APIs.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
      return 1;                                                                  \
    }                                                                            \
  } while (0)

int main() {
  CHECK(cuInit(0) == CUDA_SUCCESS);
  CUcontext pctx = nullptr;
  CHECK(cuDevicePrimaryCtxRetain(&pctx, 0) == CUDA_SUCCESS);
  CHECK(cuCtxSetCurrent(pctx) == CUDA_SUCCESS);

  /* 1. TMA CUtensorMap EncodeTiled, Im2col, Im2colWide, ReplaceAddress, SetAllocationClass */
  {
    CUdeviceptr d = 0;
    CHECK(cuMemAlloc(&d, 1024 * 1024) == CUDA_SUCCESS);
    void* addr = reinterpret_cast<void*>(static_cast<uintptr_t>(d));
    CUtensorMap tm{};
    cuuint64_t gd[5] = {64, 64, 4, 2, 1};
    cuuint64_t gs[4] = {256, 16384, 65536, 131072};
    cuuint32_t bd[5] = {16, 16, 2, 1, 1};
    cuuint32_t es[5] = {1, 1, 1, 1, 1};

    CHECK(cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, addr, gd, gs, bd, es,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                 CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS);
    CHECK(tm.opaque[0] == static_cast<cuuint64_t>(d));

    /* ReplaceAddress updates ONLY opaque[0] */
    CUtensorMap copy = tm;
    void* addr2 = static_cast<uint8_t*>(addr) + 256;
    CHECK(cuTensorMapReplaceAddress(&tm, addr2) == CUDA_SUCCESS);
    CHECK(tm.opaque[0] == static_cast<cuuint64_t>(reinterpret_cast<uintptr_t>(addr2)));
    for (int i = 1; i < 16; ++i) CHECK(tm.opaque[i] == copy.opaque[i]);
    CHECK(cuTensorMapReplaceAddress(&tm, static_cast<uint8_t*>(addr) + 4) == CUDA_ERROR_INVALID_VALUE);
    CHECK(cuTensorMapReplaceAddress(&tm, nullptr) == CUDA_ERROR_INVALID_VALUE);

    /* SetAllocationClass contract */
    CUtensorMapAllocClass eff = CU_TENSOR_MAP_ALLOC_CLASS_AUTO;
    CHECK(cuTensorMapSetAllocationClass(&tm, CU_TENSOR_MAP_ALLOC_CLASS_LARGE, &eff) == CUDA_SUCCESS);
    CHECK(eff == CU_TENSOR_MAP_ALLOC_CLASS_LARGE);
    CHECK(cuTensorMapSetAllocationClass(&tm, CU_TENSOR_MAP_ALLOC_CLASS_SMALL, &eff) == CUDA_SUCCESS);
    CHECK(eff == CU_TENSOR_MAP_ALLOC_CLASS_SMALL);
    CHECK(cuTensorMapSetAllocationClass(&tm, CU_TENSOR_MAP_ALLOC_CLASS_AUTO, &eff) == CUDA_SUCCESS);
    CHECK(eff == CU_TENSOR_MAP_ALLOC_CLASS_SMALL || eff == CU_TENSOR_MAP_ALLOC_CLASS_LARGE);
    /* Invalid allocClass initializes outAllocClass to SMALL and returns INVALID_VALUE */
    eff = CU_TENSOR_MAP_ALLOC_CLASS_LARGE;
    CHECK(cuTensorMapSetAllocationClass(&tm, static_cast<CUtensorMapAllocClass>(99), &eff) == CUDA_ERROR_INVALID_VALUE);
    CHECK(eff == CU_TENSOR_MAP_ALLOC_CLASS_SMALL);

    /* All 16 data types & 7 swizzles */
    for (int dt = 0; dt <= 15; ++dt) {
      cuuint64_t d2[2] = {128, 64};
      cuuint64_t s2[1] = {512};
      cuuint32_t b2[2] = {16, 16};
      cuuint32_t e2[2] = {1, 1};
      CHECK(cuTensorMapEncodeTiled(&tm, static_cast<CUtensorMapDataType>(dt), 2, addr, d2, s2, b2, e2,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                   CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS);
    }
    for (int sw = 0; sw <= 6; ++sw) {
      cuuint64_t d2[2] = {64, 64};
      cuuint64_t s2[1] = {128};
      cuuint32_t b2[2] = {16, 16};
      cuuint32_t e2[2] = {1, 1};
      CHECK(cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, addr, d2, s2, b2, e2,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, static_cast<CUtensorMapSwizzle>(sw),
                                   CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS);
    }

    /* Im2col & Im2colWide */
    cuuint64_t igd[4] = {16, 8, 8, 2};
    cuuint64_t igs[3] = {32, 256, 2048};
    int lo[2] = {-1, -1}, hi[2] = {1, 1};
    cuuint32_t ies[4] = {1, 1, 1, 1};
    CHECK(cuTensorMapEncodeIm2col(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4, addr, igd, igs, lo, hi, 16, 16, ies,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_32B,
                                  CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS);
    CHECK(cuTensorMapEncodeIm2colWide(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4, addr, igd, igs, -1, 1, 16, 16, ies,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_IM2COL_WIDE_MODE_W,
                                      CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_ERROR_INVALID_VALUE);
    CHECK(cuTensorMapEncodeIm2colWide(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4, addr, igd, igs, -1, 1, 16, 16, ies,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_IM2COL_WIDE_MODE_W,
                                      CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS);
    CHECK(cuMemFree(d) == CUDA_SUCCESS);
  }

  /* 2. Multicast, Checkpoint, CIG, Decompress, Fabric, ExportTable, NvSciSync */
  {
    CUmulticastObjectProp mp{1, 2 * 1024 * 1024, 0, 0};
    size_t gran = 0;
    CUmemGenericAllocationHandle mh = 0;
    CHECK(cuMulticastGetGranularity(&gran, &mp, CU_MULTICAST_GRANULARITY_MINIMUM) == CUDA_ERROR_NOT_SUPPORTED);
    CHECK(cuMulticastCreate(&mh, &mp) == CUDA_ERROR_NOT_SUPPORTED);
    CHECK(cuMulticastAddDevice(1, 0) == CUDA_ERROR_NOT_SUPPORTED);
    CHECK(cuMulticastBindMem(1, 0, 2, 0, 4096, 0) == CUDA_ERROR_NOT_SUPPORTED);
    CHECK(cuMulticastBindMem_v2(1, 0, 0, 2, 0, 4096, 0) == CUDA_ERROR_NOT_SUPPORTED);
    CHECK(cuMulticastBindAddr(1, 0, 0x1000, 4096, 0) == CUDA_ERROR_NOT_SUPPORTED);
    CHECK(cuMulticastBindAddr_v2(1, 0, 0, 0x1000, 4096, 0) == CUDA_ERROR_NOT_SUPPORTED);
    CHECK(cuMulticastUnbind(1, 0, 0, 4096) == CUDA_ERROR_NOT_SUPPORTED);

    CUprocessState pst = CU_PROCESS_STATE_FAILED;
    int tid = -1;
    CHECK(cuCheckpointProcessGetState(getpid(), &pst) == CUDA_SUCCESS && pst == CU_PROCESS_STATE_RUNNING);
    CHECK(cuCheckpointProcessGetState(-1, &pst) == CUDA_ERROR_OPERATING_SYSTEM);
    CHECK(cuCheckpointProcessGetRestoreThreadId(getpid(), &tid) == CUDA_SUCCESS && tid == getpid());
    CUcheckpointLockArgs la{};
    CUcheckpointCheckpointArgs ca{};
    CUcheckpointRestoreArgs ra{};
    CUcheckpointUnlockArgs ua{};
    CHECK(cuCheckpointProcessLock(getpid(), &la) == CUDA_ERROR_NOT_SUPPORTED);
    CHECK(cuCheckpointProcessCheckpoint(getpid(), &ca) == CUDA_ERROR_ILLEGAL_STATE);
    CHECK(cuCheckpointProcessRestore(getpid(), &ra) == CUDA_ERROR_ILLEGAL_STATE);
    CHECK(cuCheckpointProcessUnlock(getpid(), &ua) == CUDA_ERROR_ILLEGAL_STATE);
    CHECK(cuCheckpointOperationComplete(reinterpret_cast<CUcheckpointOperationHandle>(0x1)) == CUDA_ERROR_NOT_SUPPORTED);

    CUstreamCigParam cp{STREAM_CIG_DATA_TYPE_VULKAN_COMMAND_BUFFER_HANDLE_NV, nullptr};
    CUstreamCigCaptureParams ccp{&cp};
    CHECK(cuStreamBeginCaptureToCig(0, &ccp) == CUDA_ERROR_NOT_SUPPORTED);
    CHECK(cuStreamEndCaptureToCig(0) == CUDA_ERROR_ILLEGAL_STATE);
    CHECK(cuMemBatchDecompressAsync(nullptr, 0, 0, nullptr, 0) == CUDA_ERROR_NOT_SUPPORTED);
    CHECK(cuFabricCpyBatchAsync(0, nullptr, 0, 0) == CUDA_ERROR_NOT_SUPPORTED);

    const void* tbl = nullptr;
    CUuuid z{};
    CHECK(cuGetExportTable(&tbl, &z) == CUDA_ERROR_INVALID_VALUE);
    CHECK(cudaGetExportTable(&tbl, &z) == cudaErrorInvalidValue);
    CHECK(cuDeviceGetNvSciSyncAttributes(nullptr, 0, 0) == CUDA_ERROR_NOT_SUPPORTED);
    CHECK(cudaDeviceGetNvSciSyncAttributes(nullptr, 0, 0) == cudaErrorNotSupported);
  }

  /* 3. Verify all 24 new Driver APIs resolve via cuGetProcAddress_v2 */
  {
    static const char* kSyms[] = {
      "cuTensorMapEncodeTiled", "cuTensorMapEncodeIm2col", "cuTensorMapEncodeIm2colWide",
      "cuTensorMapReplaceAddress", "cuTensorMapSetAllocationClass",
      "cuMulticastCreate", "cuMulticastAddDevice", "cuMulticastBindMem", "cuMulticastBindAddr",
      "cuMulticastUnbind", "cuMulticastGetGranularity",
      "cuCheckpointProcessGetState", "cuCheckpointProcessLock", "cuCheckpointProcessCheckpoint",
      "cuCheckpointProcessRestore", "cuCheckpointProcessUnlock",
      "cuCheckpointOperationComplete", "cuCheckpointProcessGetRestoreThreadId",
      "cuStreamBeginCaptureToCig", "cuStreamEndCaptureToCig",
      "cuMemBatchDecompressAsync", "cuFabricCpyBatchAsync",
      "cuGetExportTable", "cuDeviceGetNvSciSyncAttributes"
    };
    for (size_t i = 0; i < sizeof(kSyms) / sizeof(kSyms[0]); ++i) {
      void* fn = nullptr;
      CUdriverProcAddressQueryResult st = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
      CHECK(cuGetProcAddress_v2(kSyms[i], &fn, 13050, 0, &st) == CUDA_SUCCESS);
      CHECK(st == CU_GET_PROC_ADDRESS_SUCCESS && fn != nullptr);
    }
  }

  CHECK(cuDevicePrimaryCtxRelease(0) == CUDA_SUCCESS);
  printf("check_driver_tensormap: all 24 Driver + 2 Runtime PR 5 APIs passed\n");
  return 0;
}
