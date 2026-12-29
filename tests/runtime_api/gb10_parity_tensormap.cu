/* gb10_parity_tensormap.cu — unchanged CUDA program for PR 5 TMA TensorMap & Diag GB10 parity.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

int main() {
  cudaFree(0);
  CUdeviceptr d = 0;
  cuMemAlloc(&d, 4 * 1024 * 1024);
  void* addr = reinterpret_cast<void*>(static_cast<uintptr_t>(d));
  cuuint64_t gdim[5] = {64, 64, 4, 2, 1};
  cuuint64_t gstr[4] = {256, 16384, 65536, 131072};
  cuuint32_t bdim[5] = {16, 16, 2, 1, 1};
  cuuint32_t estr[5] = {1, 1, 1, 1, 1};
  CUtensorMap tm{}, tm2{};

  int r_ok2 = (int)cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, addr, gdim, gstr, bdim, estr,
                                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                          CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  int r_rk1_ok = (int)cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 1, addr, gdim, gstr, bdim, estr,
                                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                             CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  int r_rk1_null = (int)cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 1, addr, gdim, nullptr, bdim, estr,
                                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                               CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  int r_ok5 = (int)cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 5, addr, gdim, gstr, bdim, estr,
                                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_32B,
                                          CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA);
  int r_rk0 = (int)cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 0, addr, gdim, gstr, bdim, estr,
                                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                          CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  int r_rk6 = (int)cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 6, addr, gdim, gstr, bdim, estr,
                                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                          CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  int r_unalign_a = (int)cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, static_cast<uint8_t*>(addr) + 4,
                                                gdim, gstr, bdim, estr,
                                                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                                CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  cuuint64_t bad_str[1] = {260};
  int r_unalign_s = (int)cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, addr, gdim, bad_str, bdim, estr,
                                                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                                CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  cuuint32_t box0[2] = {0, 16}, box257[2] = {257, 16}, es0[2] = {0, 1}, es9[2] = {9, 1};
  int r_box0 = (int)cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, addr, gdim, gstr, box0, estr,
                                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                           CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  int r_box257 = (int)cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, addr, gdim, gstr, box257, estr,
                                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                             CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  int r_es0 = (int)cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, addr, gdim, gstr, bdim, es0,
                                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                          CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  int r_es9 = (int)cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, addr, gdim, gstr, bdim, es9,
                                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                          CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  int r_oob_int = (int)cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, addr, gdim, gstr, bdim, estr,
                                              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                              CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA);
  int r_swz_over = (int)cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, addr, gdim, gstr, bdim, estr,
                                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_32B,
                                               CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  int r_swz_ok = (int)cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, addr, gdim, gstr, bdim, estr,
                                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                                             CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

  int dt_rc[16]{};
  for (int dt = 0; dt < 16; ++dt) {
    cuuint64_t gd[2] = {128, 64}, gs[1] = {512};
    cuuint32_t bd[2] = {16, 16}, es[2] = {1, 1};
    if (dt >= 13) bd[0] = 128;
    dt_rc[dt] = (int)cuTensorMapEncodeTiled(&tm, (CUtensorMapDataType)dt, 2, addr, gd, gs, bd, es,
                                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                            CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  }
  int sw_rc[7]{};
  for (int sw = 0; sw < 7; ++sw) {
    cuuint64_t gd[2] = {64, 64}, gs[1] = {128};
    cuuint32_t bd[2] = {16, 16}, es[2] = {1, 1};
    sw_rc[sw] = (int)cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, addr, gd, gs, bd, es,
                                            CU_TENSOR_MAP_INTERLEAVE_NONE, (CUtensorMapSwizzle)sw,
                                            CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  }

  /* ReplaceAddress updates only opaque[0] */
  cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, addr, gdim, gstr, bdim, estr,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                         CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  tm2 = tm;
  int r_rep_ok = (int)cuTensorMapReplaceAddress(&tm2, static_cast<uint8_t*>(addr) + 256);
  int q0_match = (tm.opaque[0] == (cuuint64_t)(uintptr_t)addr) &&
                 (tm2.opaque[0] == (cuuint64_t)(uintptr_t)addr + 256ull);
  int other_same = 1;
  for (int i = 1; i < 16; ++i) if (tm.opaque[i] != tm2.opaque[i]) other_same = 0;
  int r_rep_bad = (int)cuTensorMapReplaceAddress(&tm2, static_cast<uint8_t*>(addr) + 4);
  int r_rep_null = (int)cuTensorMapReplaceAddress(&tm2, nullptr);

  /* Im2col */
  cuuint64_t igd[4] = {16, 8, 8, 2}, igs[3] = {32, 256, 2048};
  int lo[2] = {-1, -1}, hi[2] = {1, 1};
  cuuint32_t ies[4] = {1, 1, 1, 1};
  int r_im2_ok = (int)cuTensorMapEncodeIm2col(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4, addr, igd, igs, lo, hi, 16, 16, ies,
                                              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_32B,
                                              CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  int r_im2_rk2 = (int)cuTensorMapEncodeIm2col(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, addr, igd, igs, lo, hi, 16, 16, ies,
                                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                               CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

  /* Multicast, Checkpoint, Decompress, ExportTable, NvSciSync */
  CUmulticastObjectProp mp{1, 2 * 1024 * 1024, 0, 0};
  size_t mgran = 0;
  CUmemGenericAllocationHandle mh = 0;
  int r_mg = (int)cuMulticastGetGranularity(&mgran, &mp, CU_MULTICAST_GRANULARITY_MINIMUM);
  int r_mc = (int)cuMulticastCreate(&mh, &mp);

  CUprocessState pst = (CUprocessState)99;
  int r_cps = (int)cuCheckpointProcessGetState(getpid(), &pst);
  int r_cp_bad1 = (int)cuCheckpointProcessGetState(-1, &pst);
  int r_cp_bad2 = (int)cuCheckpointProcessGetState(99999999, &pst);
  int tid = -1;
  int r_cpt = (int)cuCheckpointProcessGetRestoreThreadId(getpid(), &tid);
  CUcheckpointUnlockArgs ua{};
  int r_cpu = (int)cuCheckpointProcessUnlock(getpid(), &ua);

  int r_dec0 = (int)cuMemBatchDecompressAsync(nullptr, 0, 0, nullptr, 0);
  const void* tbl = nullptr;
  CUuuid z{};
  int r_et_cu = (int)cuGetExportTable(&tbl, &z);
  int r_et_rt = (int)cudaGetExportTable(&tbl, (const cudaUUID_t*)&z);
  int r_nv_cu = (int)cuDeviceGetNvSciSyncAttributes(nullptr, 0, 0);
  int r_nv_rt = (int)cudaDeviceGetNvSciSyncAttributes(nullptr, 0, 0);

  cuMemFree(d);

  printf("{\n");
  printf("  \"tensormap\": {\n");
  printf("    \"tiled_rules\": [%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d],\n",
         r_ok2, r_rk1_ok, r_rk1_null, r_ok5, r_rk0, r_rk6, r_unalign_a, r_unalign_s,
         r_box0, r_box257, r_es0, r_es9, r_oob_int, r_swz_over, r_swz_ok);
  printf("    \"datatypes\": [");
  for (int i = 0; i < 16; ++i) printf("%d%s", dt_rc[i], i + 1 < 16 ? ", " : "");
  printf("],\n");
  printf("    \"swizzles\": [");
  for (int i = 0; i < 7; ++i) printf("%d%s", sw_rc[i], i + 1 < 7 ? ", " : "");
  printf("],\n");
  printf("    \"replace_and_im2col\": [%d, %d, %d, %d, %d, %d, %d]\n",
         r_rep_ok, q0_match, other_same, r_rep_bad, r_rep_null, r_im2_ok, r_im2_rk2);
  printf("  },\n");
  printf("  \"diag_and_caps\": {\n");
  printf("    \"multicast\": [%d, %d],\n", r_mg, r_mc);
  printf("    \"checkpoint\": [%d, %d, %d, %d, %d, %d, %d],\n",
         r_cps, (int)pst, r_cp_bad1, r_cp_bad2, r_cpt, (int)(tid > 0), r_cpu);
  printf("    \"misc\": [%d, %d, %d, %d, %d]\n",
         r_dec0, r_et_cu, r_et_rt, r_nv_cu, r_nv_rt);
  printf("  }\n");
  printf("}\n");
  return 0;
}
