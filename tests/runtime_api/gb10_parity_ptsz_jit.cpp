#define CUDA_API_PER_THREAD_DEFAULT_STREAM
#include <cuda.h>
#include <cstdio>
#include <cstring>

namespace {
constexpr char kValidPtx[] =
    ".version 8.5\n"
    ".target sm_90\n"
    ".address_size 64\n"
    ".visible .entry entry() { ret; }\n";

constexpr char kBadPtx[] = "not valid ptx at all !!!\n";

void CUDA_CB host_cb(void* ud) {
  int* p = static_cast<int*>(ud);
  *p += 17;
}
}  // namespace

int main() {
  CUdevice dev = 0;
  CUcontext ctx = nullptr;
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&dev, 0) != CUDA_SUCCESS ||
      cuCtxCreate(&ctx, nullptr, 0, dev) != CUDA_SUCCESS) {
    return 1;
  }

  CUcontext out_ctx = nullptr;
  CUgreenCtx out_gctx = reinterpret_cast<CUgreenCtx>(0x1);
  const int r_sctx_0 = int(cuStreamGetCtx_v2(nullptr, &out_ctx, &out_gctx));
  const int r_sctx_pt = int(cuStreamGetCtx_v2(CU_STREAM_PER_THREAD, &out_ctx, &out_gctx));
  std::printf("ptsz_stream_get_ctx %d %d same_ctx=%d gctx_null=%d\n",
              r_sctx_0, r_sctx_pt, int(out_ctx == ctx), int(out_gctx == nullptr));

  int counter = 5;
  const int r_hf = int(cuLaunchHostFunc(nullptr, host_cb, &counter));
  (void)cuStreamSynchronize(CU_STREAM_PER_THREAD);
  std::printf("ptsz_host_func %d counter=%d\n", r_hf, counter);

  void *pfn_ptsz = nullptr, *pfn_leg = nullptr, *pfn_hf_ptsz = nullptr, *pfn_hf_leg = nullptr;
  CUdriverProcAddressQueryResult st1 = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
  CUdriverProcAddressQueryResult st2 = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
  const int r_gpa1 = int(cuGetProcAddress_v2("cuStreamGetCtx", &pfn_ptsz, 12050, 0, &st1));
  const int r_gpa2 = int(cuGetProcAddress_v2("cuStreamGetCtx", &pfn_leg, 12050, CU_GET_PROC_ADDRESS_LEGACY_STREAM, &st2));
  const int r_gpa3 = int(cuGetProcAddress_v2("cuLaunchHostFunc", &pfn_hf_ptsz, 12050, 0, &st1));
  const int r_gpa4 = int(cuGetProcAddress_v2("cuLaunchHostFunc", &pfn_hf_leg, 12050, CU_GET_PROC_ADDRESS_LEGACY_STREAM, &st2));
  std::printf("ptsz_get_proc %d %d diff_sctx=%d %d %d diff_hf=%d\n",
              r_gpa1, r_gpa2, int(pfn_ptsz != nullptr && pfn_leg != nullptr && pfn_ptsz != pfn_leg),
              r_gpa3, r_gpa4, int(pfn_hf_ptsz != nullptr && pfn_hf_leg != nullptr && pfn_hf_ptsz != pfn_hf_leg));

  char info_buf[256] = {0};
  char err_buf[256] = {0};
  size_t info_sz = sizeof(info_buf);
  size_t err_sz = sizeof(err_buf);
  float wall_ms = -1.0f;
  CUjit_option opts[5] = {
      CU_JIT_INFO_LOG_BUFFER,
      CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
      CU_JIT_ERROR_LOG_BUFFER,
      CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
      CU_JIT_WALL_TIME,
  };
  void* vals[5] = {
      info_buf,
      reinterpret_cast<void*>(info_sz),
      err_buf,
      reinterpret_cast<void*>(err_sz),
      &wall_ms,
  };
  CUmodule mod = nullptr;
  const int r_ok = int(cuModuleLoadDataEx(&mod, kValidPtx, 5, opts, vals));
  const size_t ok_err_len = reinterpret_cast<size_t>(vals[3]);
  const int ok_wall_nonneg = (wall_ms >= 0.0f) ? 1 : 0;
  if (mod) (void)cuModuleUnload(mod);

  std::memset(err_buf, 0, sizeof(err_buf));
  vals[1] = reinterpret_cast<void*>(sizeof(info_buf));
  vals[3] = reinterpret_cast<void*>(sizeof(err_buf));
  wall_ms = -1.0f;
  CUmodule bad_mod = nullptr;
  const int r_bad = int(cuModuleLoadDataEx(&bad_mod, kBadPtx, 5, opts, vals));
  const size_t bad_err_len = reinterpret_cast<size_t>(vals[3]);
  std::printf("jit_mod_load ok=%d ok_err_len=%zu wall_ok=%d bad=%d bad_has_err=%d\n",
              r_ok, ok_err_len, ok_wall_nonneg, r_bad, int(bad_err_len > 0 && err_buf[0] != '\0'));

  CUjit_option bad_opt = static_cast<CUjit_option>(9999);
  void* bad_val = nullptr;
  const int r_bad_opt = int(cuModuleLoadDataEx(&bad_mod, kValidPtx, 1, &bad_opt, &bad_val));
  std::printf("jit_bad_opt %d\n", r_bad_opt);

  (void)cuCtxDestroy(ctx);
  return 0;
}
