#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(cond)                                                                           \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                         \
      exit(1);                                                                                \
    }                                                                                         \
  } while (0)

static const char* kTestPtx =
    ".version 8.5\n"
    ".target sm_121\n"
    ".address_size 64\n"
    ".visible .global .align 4 .u32 g_magic[4] = { 0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF00 };\n"
    ".visible .global .align 8 .u64 g_scalar = 0x0102030405060708;\n"
    ".visible .entry k_alpha(\n"
    "    .param .u64 p_ptr,\n"
    "    .param .u32 p_len,\n"
    "    .param .u8  p_flag,\n"
    "    .param .u64 p_out\n"
    ")\n"
    "{\n"
    "    ret;\n"
    "}\n"
    ".visible .entry k_beta(\n"
    "    .param .f32 p_scale,\n"
    "    .param .u16 p_tag\n"
    ")\n"
    "{\n"
    "    ret;\n"
    "}\n";

static void dummy_host_kernel(int*) {}

int main() {
  /* 1. Pre-init checks */
  CUmodule m0 = nullptr;
  CUlibrary l0 = nullptr;
  CUmoduleLoadingMode lm0 = CU_MODULE_EAGER_LOADING;
  CHECK(cuModuleLoadData(&m0, kTestPtx) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuLibraryLoadData(&l0, kTestPtx, nullptr, nullptr, 0, nullptr, nullptr, 0) == CUDA_ERROR_NOT_INITIALIZED);
  CHECK(cuModuleGetLoadingMode(&lm0) == CUDA_ERROR_NOT_INITIALIZED);

  CHECK(cuInit(0) == CUDA_SUCCESS);
  CHECK(cudaSetDevice(0) == cudaSuccess);
  CHECK(cudaFree(nullptr) == cudaSuccess);

  /* 2. Loading mode */
  CUmoduleLoadingMode lm = CU_MODULE_EAGER_LOADING;
  CHECK(cuModuleGetLoadingMode(&lm) == CUDA_SUCCESS && lm == CU_MODULE_LAZY_LOADING);
  CHECK(cuModuleGetLoadingMode(nullptr) == CUDA_ERROR_INVALID_VALUE);

  /* 3. Write PID-scoped PTX file */
  char ptx_path[128];
  snprintf(ptx_path, sizeof(ptx_path), "/tmp/cuda_emu_check_p8_%d.ptx", static_cast<int>(getpid()));
  FILE* fp = fopen(ptx_path, "wb");
  CHECK(fp != nullptr);
  fwrite(kTestPtx, 1, strlen(kTestPtx), fp);
  fclose(fp);

  /* 4. Driver Module APIs + initializers + double-unload invalidation */
  CUmodule mod = nullptr;
  CHECK(cuModuleLoadData(&mod, "GARBAGE") == CUDA_ERROR_INVALID_IMAGE);
  const char* unsupported_initializer =
      ".version 8.5\n.target sm_90\n.address_size 64\n"
      ".global .u32 value = 42;\n.global .u64 pointer = generic(missing);\n";
  CHECK(cuModuleLoadData(&mod, unsupported_initializer) == CUDA_ERROR_INVALID_IMAGE);
  const char* addresses =
      ".version 8.5\n.target sm_90\n.address_size 64\n"
      ".global .u32 value[4] = {42, 43, 44, 45};\n.global .u64 pointer[3] = {7, generic(value), generic(value)+8};\n";
  CUdeviceptr value_at = 0, pointer_at = 0;
  unsigned long long words[3] = {};
  CHECK(cuModuleLoadData(&mod, addresses) == CUDA_SUCCESS);
  CHECK(cuModuleGetGlobal(&value_at, nullptr, mod, "value") == CUDA_SUCCESS && cuModuleGetGlobal(&pointer_at, nullptr, mod, "pointer") == CUDA_SUCCESS);
  CHECK(cuMemcpyDtoH(words, pointer_at, sizeof words) == CUDA_SUCCESS && words[0] == 7 && words[1] == value_at && words[2] == value_at + 8);
  CHECK(cuModuleUnload(mod) == CUDA_SUCCESS);
  CHECK(cuModuleLoad(&mod, "/nonexistent_xyz.ptx") == CUDA_ERROR_FILE_NOT_FOUND);
  CHECK(cuModuleLoadFatBinary(&mod, nullptr) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuModuleLoad(&mod, ptx_path) == CUDA_SUCCESS && mod != nullptr);

  unsigned int fcnt = 0;
  CHECK(cuModuleGetFunctionCount(&fcnt, mod) == CUDA_SUCCESS && fcnt == 2);
  CUfunction fns[2] = {};
  CHECK(cuModuleEnumerateFunctions(fns, 2, mod) == CUDA_SUCCESS && fns[0] != nullptr && fns[1] != nullptr);
  CUfunction fn_a = nullptr;
  CHECK(cuModuleGetFunction(&fn_a, mod, "k_alpha") == CUDA_SUCCESS && fn_a == fns[0]);
  CHECK(cuModuleGetFunction(&fn_a, mod, "missing") == CUDA_ERROR_NOT_FOUND);

  CUdeviceptr gptr = 0;
  size_t gsz = 0;
  CHECK(cuModuleGetGlobal(&gptr, &gsz, mod, "g_magic") == CUDA_SUCCESS && gsz == 16);
  uint32_t h_magic[4] = {};
  CHECK(cuMemcpyDtoH(h_magic, gptr, sizeof(h_magic)) == CUDA_SUCCESS);
  CHECK(h_magic[0] == 0x11223344u && h_magic[1] == 0x55667788u &&
        h_magic[2] == 0x99AABBCCu && h_magic[3] == 0xDDEEFF00u);

  CUtexref tref = nullptr;
  CUsurfref sref = nullptr;
  CHECK(cuModuleGetTexRef(&tref, mod, "t0") == CUDA_ERROR_NOT_FOUND);
  CHECK(cuModuleGetSurfRef(&sref, mod, "s0") == CUDA_ERROR_NOT_FOUND);
  CHECK(cuModuleUnload(mod) == CUDA_SUCCESS);
  CHECK(cuModuleUnload(mod) == CUDA_ERROR_INVALID_HANDLE);
  CHECK(cuModuleGetFunctionCount(&fcnt, mod) == CUDA_ERROR_INVALID_HANDLE);

  /* 5. Driver Library & Kernel APIs including CUDA 13.5 cuKernelGetParamCount */
  CUlibrary lib = nullptr;
  CHECK(cuLibraryLoadFromFile(&lib, ptx_path, nullptr, nullptr, 0, nullptr, nullptr, 0) == CUDA_SUCCESS);
  unsigned int kcnt = 0;
  CHECK(cuLibraryGetKernelCount(&kcnt, lib) == CUDA_SUCCESS && kcnt == 2);
  CUkernel ks[2] = {};
  CHECK(cuLibraryEnumerateKernels(ks, 2, lib) == CUDA_SUCCESS);
  CUkernel ka = nullptr, kb = nullptr;
  CHECK(cuLibraryGetKernel(&ka, lib, "k_alpha") == CUDA_SUCCESS && ka == ks[0]);
  CHECK(cuLibraryGetKernel(&kb, lib, "k_beta") == CUDA_SUCCESS && kb == ks[1]);

  size_t pcnt = 0;
  CHECK(cuKernelGetParamCount(ka, &pcnt) == CUDA_SUCCESS && pcnt == 4);
  CHECK(cuKernelGetParamCount(kb, &pcnt) == CUDA_SUCCESS && pcnt == 2);
  size_t off = 0, sz = 0;
  CHECK(cuKernelGetParamInfo(ka, 0, &off, &sz) == CUDA_SUCCESS && off == 0 && sz == 8);
  CHECK(cuKernelGetParamInfo(ka, 1, &off, &sz) == CUDA_SUCCESS && off == 8 && sz == 4);
  CHECK(cuKernelGetParamInfo(ka, 2, &off, &sz) == CUDA_SUCCESS && off == 12 && sz == 1);
  CHECK(cuKernelGetParamInfo(ka, 3, &off, &sz) == CUDA_SUCCESS && off == 16 && sz == 8);
  CHECK(cuKernelGetParamInfo(ka, 4, &off, &sz) == CUDA_ERROR_INVALID_VALUE);

  const char* kname = nullptr;
  CHECK(cuKernelGetName(&kname, ka) == CUDA_SUCCESS && strcmp(kname, "k_alpha") == 0);
  CUlibrary parent_lib = nullptr;
  CUfunction kfn = nullptr;
  CUmodule lmod = nullptr;
  CHECK(cuKernelGetLibrary(&parent_lib, ka) == CUDA_SUCCESS && parent_lib == lib);
  CHECK(cuKernelGetFunction(&kfn, ka) == CUDA_SUCCESS && kfn != nullptr);
  CHECK(cuLibraryGetModule(&lmod, lib) == CUDA_SUCCESS && lmod != nullptr);

  int val = 0;
  CHECK(cuKernelGetAttribute(&val, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, ka, 0) == CUDA_SUCCESS && val == 49152);
  CHECK(cuKernelSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 98304, ka, 0) == CUDA_SUCCESS);
  CHECK(cuKernelGetAttribute(&val, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, ka, 0) == CUDA_SUCCESS && val == 98304);
  CHECK(cuKernelSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 101377, ka, 0) == CUDA_ERROR_INVALID_VALUE);
  CHECK(cuKernelSetCacheConfig(ka, CU_FUNC_CACHE_PREFER_L1, 0) == CUDA_SUCCESS);

  CUdeviceptr sc_ptr = 0;
  size_t sc_sz = 0;
  CHECK(cuLibraryGetGlobal(&sc_ptr, &sc_sz, lib, "g_scalar") == CUDA_SUCCESS && sc_sz == 8);
  uint64_t sc_val = 0;
  CHECK(cuMemcpyDtoH(&sc_val, sc_ptr, sizeof(sc_val)) == CUDA_SUCCESS && sc_val == 0x0102030405060708ull);

  CHECK(cuLibraryUnload(lib) == CUDA_SUCCESS);
  CHECK(cuLibraryUnload(lib) == CUDA_ERROR_INVALID_HANDLE);
  CHECK(cuKernelGetParamCount(ka, &pcnt) == CUDA_ERROR_INVALID_HANDLE);

  /* 6. Runtime Library & Kernel APIs + all 4 C++ templates */
  cudaLibrary_t rlib = nullptr;
  CHECK(cudaLibraryLoadData(&rlib, kTestPtx, nullptr, nullptr, 0, nullptr, nullptr, 0) == cudaSuccess);
  uint32_t* rg_magic = nullptr;
  size_t rg_sz = 0;
  CHECK(cudaLibraryGetGlobal(&rg_magic, &rg_sz, rlib, "g_magic") == cudaSuccess && rg_sz == 16);
  uint32_t* rman = nullptr;
  void (*runi)() = nullptr;
  CHECK(cudaLibraryGetManaged(&rman, &rg_sz, rlib, "no_man") == cudaErrorSymbolNotFound);
  CHECK(cudaLibraryGetUnifiedFunction(&runi, rlib, "no_uni") == cudaErrorInvalidValue);
  cudaKernel_t rka = nullptr;
  CHECK(cudaLibraryGetKernel(&rka, rlib, "k_alpha") == cudaSuccess);
  CHECK(cudaKernelSetAttributeForDevice(rka, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536, 0) == cudaSuccess);
  CHECK(cudaLibraryUnload(rlib) == cudaSuccess);

  cudaKernel_t hk = nullptr;
  CHECK(cudaGetKernel(&hk, dummy_host_kernel) == cudaSuccess && hk != nullptr);
  CHECK(cudaKernelSetAttributeForDevice(hk, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536, 0) == cudaSuccess);
  CHECK(cuKernelGetAttribute(&val, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, hk, 0) == CUDA_SUCCESS && val == 65536);

  /* 7. cuGetProcAddress_v2 for all 30 Driver symbols (+ cuModuleGetGlobal alias) */
  const char* syms13000[] = {
      "cuModuleLoad", "cuModuleLoadData", "cuModuleLoadDataEx", "cuModuleLoadFatBinary",
      "cuModuleUnload", "cuModuleGetLoadingMode", "cuModuleGetFunction",
      "cuModuleGetFunctionCount", "cuModuleEnumerateFunctions", "cuModuleGetGlobal",
      "cuModuleGetGlobal_v2", "cuModuleGetTexRef", "cuModuleGetSurfRef",
      "cuLibraryLoadData", "cuLibraryLoadFromFile", "cuLibraryUnload",
      "cuLibraryGetKernel", "cuLibraryGetKernelCount", "cuLibraryEnumerateKernels",
      "cuLibraryGetModule", "cuLibraryGetGlobal", "cuLibraryGetManaged",
      "cuLibraryGetUnifiedFunction", "cuKernelGetFunction", "cuKernelGetLibrary",
      "cuKernelGetAttribute", "cuKernelSetAttribute", "cuKernelSetCacheConfig",
      "cuKernelGetName", "cuKernelGetParamInfo",
  };
  for (size_t i = 0; i < sizeof(syms13000) / sizeof(syms13000[0]); ++i) {
    void* fn = nullptr;
    CUdriverProcAddressQueryResult st = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    CHECK(cuGetProcAddress_v2(syms13000[i], &fn, 13000, 0, &st) == CUDA_SUCCESS);
    CHECK(st == CU_GET_PROC_ADDRESS_SUCCESS && fn != nullptr);
  }
  void* pcnt_fn = nullptr;
  CUdriverProcAddressQueryResult pcnt_st = CU_GET_PROC_ADDRESS_SUCCESS;
  CHECK(cuGetProcAddress_v2("cuKernelGetParamCount", &pcnt_fn, 13000, 0, &pcnt_st) == CUDA_SUCCESS);
  CHECK(pcnt_st == CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT && pcnt_fn == nullptr);
  CHECK(cuGetProcAddress_v2("cuKernelGetParamCount", &pcnt_fn, 13050, 0, &pcnt_st) == CUDA_SUCCESS);
  CHECK(pcnt_st == CU_GET_PROC_ADDRESS_SUCCESS && pcnt_fn == reinterpret_cast<void*>(&cuKernelGetParamCount));

  remove(ptx_path);
  printf("check_library_module: PASS\n");
  return 0;
}
