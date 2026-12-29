// Unchanged CUDA 13.5 Driver Launch & Legacy Param API parity test.
// Compiled with nvcc -arch=sm_121a on GB10 and with g++ against cuda-emulator on CPU.
// Prints deterministic JSON of all return codes, error states, and proc-address lookups.

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

static const char* kNoopPtx =
    ".version 8.0\n"
    ".target sm_90\n"
    ".address_size 64\n"
    ".visible .entry noop_kern()\n"
    "{\n"
    "    ret;\n"
    "}\n"
    ".visible .entry param_kern(\n"
    "    .param .u64 p_ptr,\n"
    "    .param .u32 p_n,\n"
    "    .param .f32 p_scale\n"
    ")\n"
    "{\n"
    "    ret;\n"
    "}\n";

struct CallbackProbe {
  CUfunction fn;
  CUresult r_launch_kernel;
  CUresult r_launch_ex;
  CUresult r_launch_coop;
};

static void CUDA_CB launch_in_cb(void* userdata) {
  auto* p = static_cast<CallbackProbe*>(userdata);
  p->r_launch_kernel = cuLaunchKernel(p->fn, 1, 1, 1, 32, 1, 1, 0, nullptr, nullptr, nullptr);
  CUlaunchConfig cfg{};
  cfg.gridDimX = 1; cfg.gridDimY = 1; cfg.gridDimZ = 1;
  cfg.blockDimX = 32; cfg.blockDimY = 1; cfg.blockDimZ = 1;
  p->r_launch_ex = cuLaunchKernelEx(&cfg, p->fn, nullptr, nullptr);
  p->r_launch_coop = cuLaunchCooperativeKernel(p->fn, 1, 1, 1, 32, 1, 1, 0, nullptr, nullptr);
}

int main() {
  CUresult r_init = cuInit(0);
  CUdevice dev = 0;
  CUresult r_dev = cuDeviceGet(&dev, 0);
  CUcontext ctx = nullptr;
  CUresult r_pctx = cuDevicePrimaryCtxRetain(&ctx, dev);
  CUresult r_setctx = cuCtxSetCurrent(ctx);

  CUmodule mod = nullptr;
  CUresult r_mod = cuModuleLoadData(&mod, kNoopPtx);
  CUfunction f_noop = nullptr;
  CUfunction f_param = nullptr;
  CUresult r_fn_noop = cuModuleGetFunction(&f_noop, mod, "noop_kern");
  CUresult r_fn_param = cuModuleGetFunction(&f_param, mod, "param_kern");

  CUstream stream = nullptr;
  CUresult r_stream = cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING);

  // 1. cuLaunchKernel error boundaries + valid launches
  CUresult lk_null = cuLaunchKernel(nullptr, 1, 1, 1, 32, 1, 1, 0, nullptr, nullptr, nullptr);
  CUresult lk_grid0 = cuLaunchKernel(f_noop, 0, 1, 1, 32, 1, 1, 0, nullptr, nullptr, nullptr);
  CUresult lk_blk0 = cuLaunchKernel(f_noop, 1, 1, 1, 0, 1, 1, 0, nullptr, nullptr, nullptr);
  CUresult lk_blk1025 = cuLaunchKernel(f_noop, 1, 1, 1, 1025, 1, 1, 0, nullptr, nullptr, nullptr);
  CUresult lk_blkprod = cuLaunchKernel(f_noop, 1, 1, 1, 32, 32, 2, 0, nullptr, nullptr, nullptr);
  CUresult lk_blkz65 = cuLaunchKernel(f_noop, 1, 1, 1, 1, 1, 65, 0, nullptr, nullptr, nullptr);
  CUresult lk_smem_49152 = cuLaunchKernel(f_noop, 1, 1, 1, 32, 1, 1, 49152, stream, nullptr, nullptr);
  CUresult lk_smem_49153 = cuLaunchKernel(f_noop, 1, 1, 1, 32, 1, 1, 49153, stream, nullptr, nullptr);

  CUresult r_optin = cuFuncSetAttribute(f_noop, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 101376);
  CUresult lk_smem_101376 = cuLaunchKernel(f_noop, 1, 1, 1, 32, 1, 1, 101376, stream, nullptr, nullptr);
  CUresult lk_smem_101377 = cuLaunchKernel(f_noop, 1, 1, 1, 32, 1, 1, 101377, stream, nullptr, nullptr);
  // Restore default smem cap
  (void)cuFuncSetAttribute(f_noop, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 49152);

  CUresult lk_valid = cuLaunchKernel(f_noop, 2, 1, 1, 32, 1, 1, 0, stream, nullptr, nullptr);

  // kernelParams & extra with param_kern
  uint64_t a_ptr = 0;
  uint32_t a_n = 7;
  float a_s = 2.5f;
  void* kparams[3] = { &a_ptr, &a_n, &a_s };
  CUresult lk_kparams = cuLaunchKernel(f_param, 1, 1, 1, 32, 1, 1, 0, stream, kparams, nullptr);

  struct ParamBuf {
    uint64_t ptr;
    uint32_t n;
    float s;
  } pbuf{ 0, 7, 2.5f };
  size_t pbuf_sz = sizeof(pbuf);
  void* extra_ok[5] = {
    CU_LAUNCH_PARAM_BUFFER_POINTER, &pbuf,
    CU_LAUNCH_PARAM_BUFFER_SIZE, &pbuf_sz,
    CU_LAUNCH_PARAM_END
  };
  CUresult lk_extra = cuLaunchKernel(f_param, 1, 1, 1, 32, 1, 1, 0, stream, nullptr, extra_ok);
  CUresult lk_both = cuLaunchKernel(f_param, 1, 1, 1, 32, 1, 1, 0, stream, kparams, extra_ok);

  // 2. cuLaunchKernelEx
  CUlaunchConfig cfg{};
  cfg.gridDimX = 2; cfg.gridDimY = 1; cfg.gridDimZ = 1;
  cfg.blockDimX = 32; cfg.blockDimY = 1; cfg.blockDimZ = 1;
  cfg.sharedMemBytes = 0;
  cfg.hStream = stream;
  CUresult lex_null_cfg = cuLaunchKernelEx(nullptr, f_noop, nullptr, nullptr);
  CUresult lex_null_fn = cuLaunchKernelEx(&cfg, nullptr, nullptr, nullptr);
  CUresult lex_valid = cuLaunchKernelEx(&cfg, f_noop, nullptr, nullptr);

  CUlaunchConfig cfg_bad = cfg;
  cfg_bad.gridDimX = 0;
  CUresult lex_grid0 = cuLaunchKernelEx(&cfg_bad, f_noop, nullptr, nullptr);

  // Cluster dim attribute: 2 (portable), 9 (without opt-in), 9 (with opt-in), 13 (over max)
  CUlaunchAttribute cl_attr{};
  cl_attr.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
  cl_attr.value.clusterDim.x = 2;
  cl_attr.value.clusterDim.y = 1;
  cl_attr.value.clusterDim.z = 1;
  CUlaunchConfig cfg_cl = cfg;
  cfg_cl.gridDimX = 2;
  cfg_cl.attrs = &cl_attr;
  cfg_cl.numAttrs = 1;
  CUresult lex_cl2 = cuLaunchKernelEx(&cfg_cl, f_noop, nullptr, nullptr);

  cl_attr.value.clusterDim.x = 9;
  cfg_cl.gridDimX = 9;
  CUresult lex_cl9_no_optin = cuLaunchKernelEx(&cfg_cl, f_noop, nullptr, nullptr);

  CUresult r_cl_optin = cuFuncSetAttribute(f_noop, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1);
  CUresult lex_cl9_optin = cuLaunchKernelEx(&cfg_cl, f_noop, nullptr, nullptr);

  cl_attr.value.clusterDim.x = 13;
  cfg_cl.gridDimX = 13;
  CUresult lex_cl13 = cuLaunchKernelEx(&cfg_cl, f_noop, nullptr, nullptr);
  (void)cuFuncSetAttribute(f_noop, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 0);

  // Cooperative attribute via cuLaunchKernelEx
  CUlaunchAttribute coop_attr{};
  coop_attr.id = CU_LAUNCH_ATTRIBUTE_COOPERATIVE;
  coop_attr.value.cooperative = 1;
  CUlaunchConfig cfg_coop = cfg;
  cfg_coop.gridDimX = 2;
  cfg_coop.attrs = &coop_attr;
  cfg_coop.numAttrs = 1;
  CUresult lex_coop_ok = cuLaunchKernelEx(&cfg_coop, f_noop, nullptr, nullptr);
  cfg_coop.gridDimX = 100000;
  CUresult lex_coop_big = cuLaunchKernelEx(&cfg_coop, f_noop, nullptr, nullptr);

  // 3. cuLaunchCooperativeKernel
  CUresult lcoop_null = cuLaunchCooperativeKernel(nullptr, 1, 1, 1, 32, 1, 1, 0, stream, nullptr);
  CUresult lcoop_grid0 = cuLaunchCooperativeKernel(f_noop, 0, 1, 1, 32, 1, 1, 0, stream, nullptr);
  CUresult lcoop_blk1025 = cuLaunchCooperativeKernel(f_noop, 1, 1, 1, 1025, 1, 1, 0, stream, nullptr);
  CUresult lcoop_ok = cuLaunchCooperativeKernel(f_noop, 2, 1, 1, 32, 1, 1, 0, stream, nullptr);
  CUresult lcoop_big = cuLaunchCooperativeKernel(f_noop, 100000, 1, 1, 32, 1, 1, 0, stream, nullptr);

  // 4. cuLaunchCooperativeKernelMultiDevice
  CUDA_LAUNCH_PARAMS mlp{};
  mlp.function = f_noop;
  mlp.gridDimX = 2; mlp.gridDimY = 1; mlp.gridDimZ = 1;
  mlp.blockDimX = 32; mlp.blockDimY = 1; mlp.blockDimZ = 1;
  mlp.sharedMemBytes = 0;
  mlp.hStream = stream;
  mlp.kernelParams = nullptr;
  CUresult lmd_null = cuLaunchCooperativeKernelMultiDevice(nullptr, 1, 0);
  CUresult lmd_num0 = cuLaunchCooperativeKernelMultiDevice(&mlp, 0, 0);
  CUresult lmd_badflags = cuLaunchCooperativeKernelMultiDevice(&mlp, 1, 0xFFu);
  CUresult lmd_ok = cuLaunchCooperativeKernelMultiDevice(&mlp, 1, CUDA_COOPERATIVE_LAUNCH_MULTI_DEVICE_NO_PRE_LAUNCH_SYNC);
  CUDA_LAUNCH_PARAMS mlp2[2] = { mlp, mlp };
  CUresult lmd_num2 = cuLaunchCooperativeKernelMultiDevice(mlp2, 2, 0);

  // 5. Legacy cuParamSet* & cuLaunch / cuLaunchGrid / cuLaunchGridAsync
  CUresult ps_null = cuParamSetSize(nullptr, 16);
  CUresult pi_null = cuParamSeti(nullptr, 0, 1u);
  CUresult pf_null = cuParamSetf(nullptr, 0, 1.0f);
  CUresult pv_null = cuParamSetv(nullptr, 0, &a_ptr, 8);
  CUresult pv_null_ptr = cuParamSetv(f_param, 0, nullptr, 8);
  CUresult ptr_null = cuParamSetTexRef(nullptr, CU_PARAM_TR_DEFAULT, nullptr);
  CUresult ptr_bad_unit = cuParamSetTexRef(f_noop, 0, nullptr);

  CUresult r_bshape = cuFuncSetBlockShape(f_noop, 32, 1, 1);
  CUresult ps_noop = cuParamSetSize(f_noop, 0);
  CUresult leg_launch_null = cuLaunch(nullptr);
  CUresult leg_launch_ok = cuLaunch(f_noop);
  CUresult leg_grid_null = cuLaunchGrid(nullptr, 1, 1);
  CUresult leg_grid_0 = cuLaunchGrid(f_noop, 0, 1);
  CUresult leg_grid_neg = cuLaunchGrid(f_noop, -1, 1);
  CUresult leg_grid_ok = cuLaunchGrid(f_noop, 2, 1);
  CUresult leg_grida_null = cuLaunchGridAsync(nullptr, 1, 1, stream);
  CUresult leg_grida_0 = cuLaunchGridAsync(f_noop, 0, 1, stream);
  CUresult leg_grida_ok = cuLaunchGridAsync(f_noop, 2, 1, stream);

  CUresult r_bshape_p = cuFuncSetBlockShape(f_param, 32, 1, 1);
  CUresult ps_param = cuParamSetSize(f_param, 16);
  CUresult pv_param = cuParamSetv(f_param, 0, &a_ptr, 8);
  CUresult pi_param = cuParamSeti(f_param, 8, 42u);
  CUresult pf_param = cuParamSetf(f_param, 12, 3.25f);
  CUresult leg_param_launch = cuLaunchGridAsync(f_param, 1, 1, stream);

  // 6. Callback restriction probe
  CallbackProbe cbp{ f_noop, CUDA_SUCCESS, CUDA_SUCCESS, CUDA_SUCCESS };
  CUresult r_cb = cuLaunchHostFunc(stream, launch_in_cb, &cbp);
  CUresult r_sync = cuStreamSynchronize(stream);

  // 7. cuGetProcAddress_v2 for all 12 symbols
  const char* syms[12] = {
    "cuLaunchKernel", "cuLaunchKernelEx", "cuLaunchCooperativeKernel",
    "cuLaunchCooperativeKernelMultiDevice", "cuLaunch", "cuLaunchGrid",
    "cuLaunchGridAsync", "cuParamSetSize", "cuParamSeti",
    "cuParamSetf", "cuParamSetv", "cuParamSetTexRef"
  };
  int found_count = 0;
  for (int i = 0; i < 12; ++i) {
    void* pfn = nullptr;
    CUdriverProcAddressQueryResult st = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    CUresult gr = cuGetProcAddress_v2(syms[i], &pfn, 13000, CU_GET_PROC_ADDRESS_DEFAULT, &st);
    if (gr == CUDA_SUCCESS && pfn != nullptr && st == CU_GET_PROC_ADDRESS_SUCCESS) {
      ++found_count;
    }
  }

  (void)cuStreamDestroy(stream);
  (void)cuModuleUnload(mod);
  (void)cuDevicePrimaryCtxRelease(dev);

  std::printf(
      "{\n"
      "  \"r_init\": %d, \"r_dev\": %d, \"r_pctx\": %d, \"r_setctx\": %d,\n"
      "  \"r_mod\": %d, \"r_fn_noop\": %d, \"r_fn_param\": %d, \"r_stream\": %d,\n"
      "  \"lk_null\": %d, \"lk_grid0\": %d, \"lk_blk0\": %d, \"lk_blk1025\": %d, \"lk_blkprod\": %d, \"lk_blkz65\": %d,\n"
      "  \"lk_smem_49152\": %d, \"lk_smem_49153\": %d, \"r_optin\": %d, \"lk_smem_101376\": %d, \"lk_smem_101377\": %d,\n"
      "  \"lk_valid\": %d, \"lk_kparams\": %d, \"lk_extra\": %d, \"lk_both\": %d,\n"
      "  \"lex_null_cfg\": %d, \"lex_null_fn\": %d, \"lex_valid\": %d, \"lex_grid0\": %d,\n"
      "  \"lex_cl2\": %d, \"lex_cl9_no_optin\": %d, \"r_cl_optin\": %d, \"lex_cl9_optin\": %d, \"lex_cl13\": %d,\n"
      "  \"lex_coop_ok\": %d, \"lex_coop_big\": %d,\n"
      "  \"lcoop_null\": %d, \"lcoop_grid0\": %d, \"lcoop_blk1025\": %d, \"lcoop_ok\": %d, \"lcoop_big\": %d,\n"
      "  \"lmd_null\": %d, \"lmd_num0\": %d, \"lmd_badflags\": %d, \"lmd_ok\": %d, \"lmd_num2\": %d,\n"
      "  \"ps_null\": %d, \"pi_null\": %d, \"pf_null\": %d, \"pv_null\": %d, \"pv_null_ptr\": %d,\n"
      "  \"ptr_null\": %d, \"ptr_bad_unit\": %d,\n"
      "  \"r_bshape\": %d, \"ps_noop\": %d, \"leg_launch_null\": %d, \"leg_launch_ok\": %d,\n"
      "  \"leg_grid_null\": %d, \"leg_grid_0\": %d, \"leg_grid_neg\": %d, \"leg_grid_ok\": %d,\n"
      "  \"leg_grida_null\": %d, \"leg_grida_0\": %d, \"leg_grida_ok\": %d,\n"
      "  \"r_bshape_p\": %d, \"ps_param\": %d, \"pv_param\": %d, \"pi_param\": %d, \"pf_param\": %d, \"leg_param_launch\": %d,\n"
      "  \"r_cb\": %d, \"r_sync\": %d, \"cb_lk\": %d, \"cb_lex\": %d, \"cb_lcoop\": %d,\n"
      "  \"proc_found_12\": %d\n"
      "}\n",
      (int)r_init, (int)r_dev, (int)r_pctx, (int)r_setctx,
      (int)r_mod, (int)r_fn_noop, (int)r_fn_param, (int)r_stream,
      (int)lk_null, (int)lk_grid0, (int)lk_blk0, (int)lk_blk1025, (int)lk_blkprod, (int)lk_blkz65,
      (int)lk_smem_49152, (int)lk_smem_49153, (int)r_optin, (int)lk_smem_101376, (int)lk_smem_101377,
      (int)lk_valid, (int)lk_kparams, (int)lk_extra, (int)lk_both,
      (int)lex_null_cfg, (int)lex_null_fn, (int)lex_valid, (int)lex_grid0,
      (int)lex_cl2, (int)lex_cl9_no_optin, (int)r_cl_optin, (int)lex_cl9_optin, (int)lex_cl13,
      (int)lex_coop_ok, (int)lex_coop_big,
      (int)lcoop_null, (int)lcoop_grid0, (int)lcoop_blk1025, (int)lcoop_ok, (int)lcoop_big,
      (int)lmd_null, (int)lmd_num0, (int)lmd_badflags, (int)lmd_ok, (int)lmd_num2,
      (int)ps_null, (int)pi_null, (int)pf_null, (int)pv_null, (int)pv_null_ptr,
      (int)ptr_null, (int)ptr_bad_unit,
      (int)r_bshape, (int)ps_noop, (int)leg_launch_null, (int)leg_launch_ok,
      (int)leg_grid_null, (int)leg_grid_0, (int)leg_grid_neg, (int)leg_grid_ok,
      (int)leg_grida_null, (int)leg_grida_0, (int)leg_grida_ok,
      (int)r_bshape_p, (int)ps_param, (int)pv_param, (int)pi_param, (int)pf_param, (int)leg_param_launch,
      (int)r_cb, (int)r_sync, (int)cbp.r_launch_kernel, (int)cbp.r_launch_ex, (int)cbp.r_launch_coop,
      found_count);
  return 0;
}
