/* Unchanged CUDA host + kernel parity test for PR 8:
 * Driver Module/Library/Kernel (30 APIs) and Runtime Library/Kernel (11 APIs + 4 C++ templates).
 * Compiled unchanged with nvcc -arch=sm_121a on NVIDIA GB10 and with the CPU emulator.
 */
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

namespace {
struct Sha256 {
  uint32_t h[8];
  uint8_t buf[64];
  size_t len;
  uint64_t total;
  static uint32_t rotr(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }
  void init() {
    h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u; h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
    h[4] = 0x510e527fu; h[5] = 0x9b05688cu; h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
    len = 0; total = 0;
  }
  void block(const uint8_t p[64]) {
    static const uint32_t k[64] = {
      0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
      0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
      0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
      0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
      0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
      0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
      0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
      0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t(p[4*i]) << 24) | (uint32_t(p[4*i+1]) << 16) | (uint32_t(p[4*i+2]) << 8) | uint32_t(p[4*i+3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
      uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
      w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ (~e & g);
      uint32_t t1 = hh + S1 + ch + k[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = S0 + maj;
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
  }
  void update(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    total += n;
    while (n > 0) {
      size_t take = (64 - len < n) ? (64 - len) : n;
      memcpy(buf + len, p, take);
      len += take; p += take; n -= take;
      if (len == 64) { block(buf); len = 0; }
    }
  }
  void hex(char out[65]) {
    uint64_t bits = total * 8u;
    uint8_t pad = 0x80u;
    update(&pad, 1);
    uint8_t z = 0;
    while (len != 56) update(&z, 1);
    uint8_t lb[8];
    for (int i = 0; i < 8; ++i) lb[i] = static_cast<uint8_t>((bits >> (56 - 8*i)) & 0xFFu);
    update(lb, 8);
    static const char* hx = "0123456789abcdef";
    for (int i = 0; i < 8; ++i) {
      for (int j = 0; j < 8; ++j) out[i*8 + j] = hx[(h[i] >> (28 - 4*j)) & 0xFu];
    }
    out[64] = '\0';
  }
};

static const char* kTestPtx =
    ".version 8.5\n"
    ".target sm_90\n"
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

static const char kPtxInitializersAndLayout[] = R"ptx(
.version 8.5
.target sm_90
.address_size 64
.visible .global .f32 f32_values[6] = {0f80000000, 0f00000001, 0f7F800000, 0fFFC12345, 1.0000000596046448, -0.5};
.visible .const .f64 f64_values[6] = {0d8000000000000000, 0d0000000000000001, 0dFFF0000000000000, 0d7FF8123456789ABC, 1.25, -0.5};
.visible .entry layout(.param .u32 a, .param .b8 b[8], .param .u32 c,
                       .param .b8 d[3], .param .u16 e, .param .align 16 .b8 f[3], .param .u32 g) { ret; }
)ptx";

static bool capture_initializers_and_layout(char (&digest)[65], size_t (&offsets)[7], size_t (&sizes)[7]) {
  CUlibrary library = nullptr;
  CUkernel kernel = nullptr;
  CUdeviceptr f32 = 0, f64 = 0;
  size_t f32_size = 0, f64_size = 0;
  uint32_t f32_bytes[6] = {};
  uint64_t f64_bytes[6] = {};
  const CUresult load = cuLibraryLoadData(&library, kPtxInitializersAndLayout, nullptr, nullptr, 0, nullptr, nullptr, 0);
  if (load != CUDA_SUCCESS) {
    fprintf(stderr, "PTX initializer and layout module load failed: %d\n", int(load));
    return false;
  }
  bool ok = cuLibraryGetKernel(&kernel, library, "layout") == CUDA_SUCCESS &&
            cuLibraryGetGlobal(&f32, &f32_size, library, "f32_values") == CUDA_SUCCESS &&
            cuLibraryGetGlobal(&f64, &f64_size, library, "f64_values") == CUDA_SUCCESS &&
            f32_size == sizeof(f32_bytes) && f64_size == sizeof(f64_bytes) &&
            cuMemcpyDtoH(f32_bytes, f32, sizeof(f32_bytes)) == CUDA_SUCCESS &&
            cuMemcpyDtoH(f64_bytes, f64, sizeof(f64_bytes)) == CUDA_SUCCESS;
  for (size_t i = 0; ok && i < 7; ++i) {
    ok = cuKernelGetParamInfo(kernel, i, &offsets[i], &sizes[i]) == CUDA_SUCCESS;
  }
  if (cuLibraryUnload(library) != CUDA_SUCCESS || !ok) {
    fprintf(stderr, "PTX initializer or parameter layout query failed\n");
    return false;
  }
  Sha256 sha;
  sha.init();
  sha.update(f32_bytes, sizeof(f32_bytes));
  sha.update(f64_bytes, sizeof(f64_bytes));
  sha.hex(digest);
  return true;
}
}  // namespace

__global__ void host_reg_kernel_p8(int* out) {
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = 42;
}

static void CUDART_CB cb_lib_parity(void* ud) {
  int* o = static_cast<int*>(ud);
  cudaLibrary_t lib = nullptr;
  cudaKernel_t k = nullptr;
  o[0] = static_cast<int>(cudaLibraryLoadData(&lib, kTestPtx, nullptr, nullptr, 0, nullptr, nullptr, 0));
  o[1] = static_cast<int>(cudaLibraryUnload(nullptr));
  o[2] = static_cast<int>(cudaGetKernel(&k, reinterpret_cast<const void*>(host_reg_kernel_p8)));
}

int main() {
  /* 1. Pre-init checks */
  CUmodule m0 = nullptr;
  CUlibrary l0 = nullptr;
  CUmoduleLoadingMode lm0 = CU_MODULE_EAGER_LOADING;
  int preinit[3] = {
      static_cast<int>(cuModuleLoadData(&m0, kTestPtx)),
      static_cast<int>(cuLibraryLoadData(&l0, kTestPtx, nullptr, nullptr, 0, nullptr, nullptr, 0)),
      static_cast<int>(cuModuleGetLoadingMode(&lm0)),
  };

  (void)cuInit(0);
  (void)cudaSetDevice(0);
  (void)cudaFree(nullptr);

  /* 2. Loading mode */
  CUmoduleLoadingMode lm = CU_MODULE_EAGER_LOADING;
  int lm_rc = static_cast<int>(cuModuleGetLoadingMode(&lm));

  /* 3. Error cases on invalid loads */
  CUmodule mb = nullptr;
  CUlibrary lb = nullptr;
  cudaLibrary_t rlb = nullptr;
  int bad_loads[8] = {
      static_cast<int>(cuModuleLoadData(&mb, nullptr)),
      static_cast<int>(cuModuleLoadData(&mb, "NOT_PTX_GARBAGE")),
      static_cast<int>(cuModuleLoad(&mb, "/nonexistent_ptx_file_xyz.ptx")),
      static_cast<int>(cuModuleLoadFatBinary(&mb, nullptr)),
      static_cast<int>(cuLibraryLoadData(&lb, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0)),
      static_cast<int>(cuLibraryLoadFromFile(&lb, "/nonexistent_ptx_file_xyz.ptx", nullptr, nullptr, 0, nullptr, nullptr, 0)),
      static_cast<int>(cudaLibraryLoadData(&rlb, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0)),
      static_cast<int>(cudaLibraryLoadFromFile(&rlb, "/nonexistent_ptx_file_xyz.ptx", nullptr, nullptr, 0, nullptr, nullptr, 0)),
  };

  /* Write PID-scoped PTX file for LoadFromFile / cuModuleLoad */
  char ptx_path[128];
  snprintf(ptx_path, sizeof(ptx_path), "/tmp/cuda_emu_parity_p8_%d.ptx", static_cast<int>(getpid()));
  FILE* fp = fopen(ptx_path, "wb");
  if (!fp) return 2;
  fwrite(kTestPtx, 1, strlen(kTestPtx), fp);
  fclose(fp);

  /* 4. Driver Module APIs */
  CUmodule mod = nullptr, mod_f = nullptr, mod_ex = nullptr;
  int r_mod_data = static_cast<int>(cuModuleLoadData(&mod, kTestPtx));
  int r_mod_file = static_cast<int>(cuModuleLoad(&mod_f, ptx_path));
  int r_mod_ex = static_cast<int>(cuModuleLoadDataEx(&mod_ex, kTestPtx, 0, nullptr, nullptr));
  unsigned int fcnt = 99;
  int r_mod_fcnt = static_cast<int>(cuModuleGetFunctionCount(&fcnt, mod));
  CUfunction fns[4] = {};
  int r_mod_enum = static_cast<int>(cuModuleEnumerateFunctions(fns, 2, mod));
  CUfunction fa = nullptr, fmiss = nullptr;
  int r_mod_fn_ok = static_cast<int>(cuModuleGetFunction(&fa, mod, "k_alpha"));
  int r_mod_fn_miss = static_cast<int>(cuModuleGetFunction(&fmiss, mod, "no_such_kernel"));
  CUdeviceptr gptr = 0;
  size_t gsz = 0;
  int r_mod_glob_ok = static_cast<int>(cuModuleGetGlobal(&gptr, &gsz, mod, "g_magic"));
  CUdeviceptr gptr_miss = 0;
  size_t gsz_miss = 0;
  int r_mod_glob_miss = static_cast<int>(cuModuleGetGlobal(&gptr_miss, &gsz_miss, mod, "no_such_glob"));
  uint32_t h_init[4] = {};
  (void)cuMemcpyDtoH(h_init, gptr, sizeof(h_init));
  uint32_t h_write[4] = {0xCAFEBABEu, 0x12345678u, 0x9ABCDEF0u, 0x0F1E2D3Cu};
  uint32_t h_read[4] = {};
  (void)cuMemcpyHtoD(gptr, h_write, sizeof(h_write));
  (void)cuMemcpyDtoH(h_read, gptr, sizeof(h_read));
  CUtexref tref = nullptr;
  CUsurfref sref = nullptr;
  int r_tex_miss = static_cast<int>(cuModuleGetTexRef(&tref, mod, "no_tex"));
  int r_surf_miss = static_cast<int>(cuModuleGetSurfRef(&sref, mod, "no_surf"));

  /* 5. Driver Library & Kernel APIs */
  CUlibrary lib = nullptr, lib_f = nullptr;
  int r_lib_data = static_cast<int>(cuLibraryLoadData(&lib, kTestPtx, nullptr, nullptr, 0, nullptr, nullptr, 0));
  int r_lib_file = static_cast<int>(cuLibraryLoadFromFile(&lib_f, ptx_path, nullptr, nullptr, 0, nullptr, nullptr, 0));
  unsigned int kcnt = 99;
  int r_lib_kcnt = static_cast<int>(cuLibraryGetKernelCount(&kcnt, lib));
  CUkernel ks[4] = {};
  int r_lib_enum = static_cast<int>(cuLibraryEnumerateKernels(ks, 2, lib));
  CUkernel ka = nullptr, kb = nullptr, kmiss = nullptr;
  int r_lib_ka = static_cast<int>(cuLibraryGetKernel(&ka, lib, "k_alpha"));
  int r_lib_kb = static_cast<int>(cuLibraryGetKernel(&kb, lib, "k_beta"));
  int r_lib_kmiss = static_cast<int>(cuLibraryGetKernel(&kmiss, lib, "no_such"));
  const char* kname_a = nullptr;
  const char* kname_b = nullptr;
  int r_kname_a = static_cast<int>(cuKernelGetName(&kname_a, ka));
  int r_kname_b = static_cast<int>(cuKernelGetName(&kname_b, kb));
  CUlibrary klib = nullptr;
  CUfunction kfn = nullptr;
  CUmodule lmod = nullptr;
  int r_kgetlib = static_cast<int>(cuKernelGetLibrary(&klib, ka));
  int r_kgetfn = static_cast<int>(cuKernelGetFunction(&kfn, ka));
  int r_libgetmod = static_cast<int>(cuLibraryGetModule(&lmod, lib));

  size_t pa_off[5] = {999, 999, 999, 999, 999};
  size_t pa_sz[5] = {999, 999, 999, 999, 999};
  int pa_rc[5] = {};
  for (size_t i = 0; i < 5; ++i) {
    pa_rc[i] = static_cast<int>(cuKernelGetParamInfo(ka, i, &pa_off[i], &pa_sz[i]));
  }
  size_t pb_off[2] = {999, 999};
  size_t pb_sz[2] = {999, 999};
  int pb_rc[2] = {};
  for (size_t i = 0; i < 2; ++i) {
    pb_rc[i] = static_cast<int>(cuKernelGetParamInfo(kb, i, &pb_off[i], &pb_sz[i]));
  }

  int attr_maxthr = -1, attr_smem = -1, attr_carve = -1, attr_cset = -1, attr_smem_after = -1;
  int r_a0 = static_cast<int>(cuKernelGetAttribute(&attr_maxthr, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, ka, 0));
  int r_a1 = static_cast<int>(cuKernelGetAttribute(&attr_smem, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, ka, 0));
  int r_a2 = static_cast<int>(cuKernelGetAttribute(&attr_carve, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, ka, 0));
  int r_a3 = static_cast<int>(cuKernelGetAttribute(&attr_cset, CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET, ka, 0));
  int r_s64 = static_cast<int>(cuKernelSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536, ka, 0));
  int r_sover = static_cast<int>(cuKernelSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 200000, ka, 0));
  int r_cache = static_cast<int>(cuKernelSetCacheConfig(ka, CU_FUNC_CACHE_PREFER_SHARED, 0));
  int r_baddev = static_cast<int>(cuKernelGetAttribute(&attr_smem_after, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, ka, 9));
  (void)cuKernelGetAttribute(&attr_smem_after, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, ka, 0);

  CUdeviceptr lgptr = 0;
  size_t lgsz = 0;
  int r_lglob = static_cast<int>(cuLibraryGetGlobal(&lgptr, &lgsz, lib, "g_scalar"));
  uint64_t h_sc_init = 0;
  (void)cuMemcpyDtoH(&h_sc_init, lgptr, sizeof(h_sc_init));
  CUdeviceptr manp = 0;
  size_t mansz = 0;
  void* ufn = nullptr;
  int r_lman = static_cast<int>(cuLibraryGetManaged(&manp, &mansz, lib, "no_man"));
  int r_luni = static_cast<int>(cuLibraryGetUnifiedFunction(&ufn, lib, "no_uni"));

  /* 6. Runtime Library & Kernel APIs */
  cudaLibrary_t rlib = nullptr, rlib_f = nullptr;
  int r_rlib_data = static_cast<int>(cudaLibraryLoadData(&rlib, kTestPtx, nullptr, nullptr, 0, nullptr, nullptr, 0));
  int r_rlib_file = static_cast<int>(cudaLibraryLoadFromFile(&rlib_f, ptx_path, nullptr, nullptr, 0, nullptr, nullptr, 0));
  unsigned int rkcnt = 99;
  cudaKernel_t rks[4] = {};
  cudaKernel_t rka = nullptr;
  int r_rkcnt = static_cast<int>(cudaLibraryGetKernelCount(&rkcnt, rlib));
  int r_rkenum = static_cast<int>(cudaLibraryEnumerateKernels(rks, 2, rlib));
  int r_rka = static_cast<int>(cudaLibraryGetKernel(&rka, rlib, "k_alpha"));
  int r_rkmiss = static_cast<int>(cudaLibraryGetKernel(&rks[3], rlib, "no_such"));
  uint32_t* rg_magic = nullptr;
  size_t rg_sz = 0;
  int r_rglob = static_cast<int>(cudaLibraryGetGlobal(&rg_magic, &rg_sz, rlib, "g_magic"));
  void* rman = nullptr;
  void* runi = nullptr;
  size_t rmansz = 0;
  int r_rman = static_cast<int>(cudaLibraryGetManaged(&rman, &rmansz, rlib, "no_man"));
  int r_runi = static_cast<int>(cudaLibraryGetUnifiedFunction(&runi, rlib, "no_uni"));

  cudaKernel_t hk = nullptr;
  int r_gk_ok = static_cast<int>(cudaGetKernel(&hk, host_reg_kernel_p8));
  int r_gk_null = static_cast<int>(cudaGetKernel(&hk, static_cast<const void*>(nullptr)));
  int r_ks_ok = static_cast<int>(cudaKernelSetAttributeForDevice(hk, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536, 0));
  int r_ks_baddev = static_cast<int>(cudaKernelSetAttributeForDevice(hk, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536, 9));

  /* Callback checks */
  cudaStream_t s = nullptr;
  (void)cudaStreamCreate(&s);
  int cb_out[3] = {-1, -1, -1};
  (void)cudaLaunchHostFunc(s, cb_lib_parity, cb_out);
  (void)cudaStreamSynchronize(s);
  (void)cudaStreamDestroy(s);

  /* SHA-256 digest of initial global bytes + round-trip readback */
  char dig[65] = {0};
  Sha256 sha;
  sha.init();
  sha.update(h_init, sizeof(h_init));
  sha.update(h_read, sizeof(h_read));
  sha.update(&h_sc_init, sizeof(h_sc_init));
  sha.hex(dig);

  char initializer_digest[65] = {};
  size_t layout_offsets[7] = {}, layout_sizes[7] = {};
  if (!capture_initializers_and_layout(initializer_digest, layout_offsets, layout_sizes)) return 4;

  /* Unload all handles */
  int unloads[7] = {
      static_cast<int>(cudaLibraryUnload(rlib)),
      static_cast<int>(cudaLibraryUnload(rlib_f)),
      static_cast<int>(cuLibraryUnload(lib)),
      static_cast<int>(cuLibraryUnload(lib_f)),
      static_cast<int>(cuModuleUnload(mod)),
      static_cast<int>(cuModuleUnload(mod_f)),
      static_cast<int>(cuModuleUnload(mod_ex)),
  };
  remove(ptx_path);

  printf("{\n");
  printf("  \"digests\": {\n");
  printf("    \"global_init_and_roundtrip\": \"%s\",\n", dig);
  printf("    \"floating_initializers\": \"%s\"\n", initializer_digest);
  printf("  },\n");
  printf("  \"library_module\": {\n");
  printf("    \"preinit\": [%d,%d,%d],\n", preinit[0], preinit[1], preinit[2]);
  printf("    \"loading_mode\": [%d,%d],\n", lm_rc, static_cast<int>(lm));
  printf("    \"bad_loads\": [%d,%d,%d,%d,%d,%d,%d,%d],\n",
         bad_loads[0], bad_loads[1], bad_loads[2], bad_loads[3],
         bad_loads[4], bad_loads[5], bad_loads[6], bad_loads[7]);
  printf("    \"driver_module\": [%d,%d,%d,%d,%u,%d,%d,%d,%d,%d,%d,%zu,%d,%d,%d],\n",
         r_mod_data, r_mod_file, r_mod_ex, r_mod_fcnt, fcnt, r_mod_enum,
         fns[0] != nullptr ? 1 : 0, fns[1] != nullptr ? 1 : 0,
         r_mod_fn_ok, r_mod_fn_miss, r_mod_glob_ok, gsz, r_mod_glob_miss, r_tex_miss, r_surf_miss);
  printf("    \"driver_library\": [%d,%d,%d,%u,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%zu,%d,%d],\n",
         r_lib_data, r_lib_file, r_lib_kcnt, kcnt, r_lib_enum,
         r_lib_ka, r_lib_kb, r_lib_kmiss, r_kname_a, r_kname_b,
         (kname_a && strcmp(kname_a, "k_alpha") == 0) ? 1 : 0,
         (kname_b && strcmp(kname_b, "k_beta") == 0) ? 1 : 0,
         r_kgetlib, klib == lib ? 1 : 0, r_kgetfn, kfn != nullptr ? 1 : 0,
         r_lglob, lgsz, r_lman, r_luni);
  printf("    \"lib_get_mod\": [%d,%d],\n", r_libgetmod, lmod != nullptr ? 1 : 0);
  printf("    \"param_info_a\": [%d,%zu,%zu,%d,%zu,%zu,%d,%zu,%zu,%d,%zu,%zu,%d,%zu,%zu],\n",
         pa_rc[0], pa_off[0], pa_sz[0], pa_rc[1], pa_off[1], pa_sz[1],
         pa_rc[2], pa_off[2], pa_sz[2], pa_rc[3], pa_off[3], pa_sz[3],
         pa_rc[4], pa_off[4], pa_sz[4]);
  printf("    \"param_info_b\": [%d,%zu,%zu,%d,%zu,%zu],\n",
         pb_rc[0], pb_off[0], pb_sz[0], pb_rc[1], pb_off[1], pb_sz[1]);
  printf("    \"kernel_attrs\": [%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d],\n",
         r_a0, attr_maxthr, r_a1, attr_smem, r_a2, attr_carve, r_a3, attr_cset,
         r_s64, r_sover, r_cache, r_baddev, attr_smem_after);
  printf("    \"runtime_library\": [%d,%d,%d,%u,%d,%d,%d,%d,%zu,%d,%d,%d,%d,%d,%d],\n",
         r_rlib_data, r_rlib_file, r_rkcnt, rkcnt, r_rkenum, r_rka, r_rkmiss,
         r_rglob, rg_sz, r_rman, r_runi, r_gk_ok, r_gk_null, r_ks_ok, r_ks_baddev);
  printf("    \"callbacks\": [%d,%d,%d],\n", cb_out[0], cb_out[1], cb_out[2]);
  printf("    \"array_layout\": [");
  for (size_t i = 0; i < 7; ++i) {
    printf("%s%zu,%zu", i ? "," : "", layout_offsets[i], layout_sizes[i]);
  }
  printf("],\n");
  printf("    \"unloads\": [%d,%d,%d,%d,%d,%d,%d]\n",
         unloads[0], unloads[1], unloads[2], unloads[3], unloads[4], unloads[5], unloads[6]);
  printf("  }\n");
  printf("}\n");
  return 0;
}
