/* Unchanged CUDA host + kernel parity test for PR 9:
 * Driver JIT Linker (cuLink*), Driver Function Metadata (cuFunc*), Driver Occupancy (cuOccupancy*),
 * and Driver + Runtime Graph Kernel Nodes (cuGraph*KernelNode*, cudaGraph*KernelNode*).
 *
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

static const char* kPtx1 =
    ".version 8.5\n"
    ".target sm_90\n"
    ".address_size 64\n"
    ".visible .global .align 4 .u32 g_linked[4] = { 0x10203040, 0x50607080, 0x90A0B0C0, 0xD0E0F000 };\n"
    ".visible .entry k_occ(\n"
    "    .param .u64 p_out,\n"
    "    .param .u32 p_n\n"
    ")\n"
    "{\n"
    "    ret;\n"
    "}\n";

static const char* kPtx2 =
    ".version 8.5\n"
    ".target sm_90\n"
    ".address_size 64\n"
    ".visible .entry k_aux(\n"
    "    .param .f32 p_val\n"
    ")\n"
    "{\n"
    "    ret;\n"
    "}\n";

static size_t CUDA_CB b2d_zero(int) { return 0; }
static size_t CUDA_CB b2d_4k(int) { return 4096; }
}  // namespace

__global__ void empty_rt_kern_p9(int* out) {
  if (out) out[0] = 77;
}

int main() {
  /* 1. Pre-init checks */
  CUlinkState ls0 = nullptr;
  int nb0 = -1;
  int preinit[2] = {
      static_cast<int>(cuLinkCreate(0, nullptr, nullptr, &ls0)),
      static_cast<int>(cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb0, nullptr, 128, 0)),
  };

  (void)cuInit(0);
  (void)cudaSetDevice(0);
  (void)cudaFree(nullptr);

  /* Write second PTX unit to PID-scoped file for cuLinkAddFile */
  char ptx2_path[128];
  snprintf(ptx2_path, sizeof(ptx2_path), "/tmp/cuda_emu_parity_p9_%d.ptx", static_cast<int>(getpid()));
  FILE* fp = fopen(ptx2_path, "wb");
  if (!fp) return 2;
  fwrite(kPtx2, 1, strlen(kPtx2), fp);
  fclose(fp);

  /* 2. Driver JIT Linker */
  CUlinkState ls = nullptr;
  int r_lcr = static_cast<int>(cuLinkCreate(0, nullptr, nullptr, &ls));
  int r_ladd1 = static_cast<int>(cuLinkAddData(ls, CU_JIT_INPUT_PTX, const_cast<char*>(kPtx1), strlen(kPtx1) + 1, "u1.ptx", 0, nullptr, nullptr));
  int r_ladd2 = static_cast<int>(cuLinkAddFile(ls, CU_JIT_INPUT_PTX, ptx2_path, 0, nullptr, nullptr));
  void* cubin = nullptr;
  size_t cubin_sz = 0;
  int r_lcmp = static_cast<int>(cuLinkComplete(ls, &cubin, &cubin_sz));
  CUmodule mod = nullptr;
  int r_mload = static_cast<int>(cuModuleLoadData(&mod, cubin));
  int r_ldest = static_cast<int>(cuLinkDestroy(ls));
  remove(ptx2_path);

  /* Read .global from linked module & SHA-256 digest */
  CUdeviceptr gptr = 0;
  size_t gsz = 0;
  int r_mglob = static_cast<int>(cuModuleGetGlobal(&gptr, &gsz, mod, "g_linked"));
  uint32_t h_glob[4] = {};
  (void)cuMemcpyDtoH(h_glob, gptr, sizeof(h_glob));
  char dig[65] = {0};
  Sha256 sha;
  sha.init();
  sha.update(h_glob, sizeof(h_glob));
  sha.hex(dig);

  /* 3. Driver cuFunc* metadata */
  CUfunction fn = nullptr, fn_aux = nullptr;
  int r_gfn1 = static_cast<int>(cuModuleGetFunction(&fn, mod, "k_occ"));
  int r_gfn2 = static_cast<int>(cuModuleGetFunction(&fn_aux, mod, "k_aux"));
  CUmodule fmod = nullptr;
  const char* fname = nullptr;
  CUfunctionLoadingState fstate = CU_FUNCTION_LOADING_STATE_UNLOADED;
  int r_fmod = static_cast<int>(cuFuncGetModule(&fmod, fn));
  int r_fname = static_cast<int>(cuFuncGetName(&fname, fn));
  int r_fis = static_cast<int>(cuFuncIsLoaded(&fstate, fn));
  int r_fload = static_cast<int>(cuFuncLoad(fn));
  size_t off0 = 99, sz0 = 99, off1 = 99, sz1 = 99, off2 = 99, sz2 = 99;
  int r_p0 = static_cast<int>(cuFuncGetParamInfo(fn, 0, &off0, &sz0));
  int r_p1 = static_cast<int>(cuFuncGetParamInfo(fn, 1, &off1, &sz1));
  int r_p2 = static_cast<int>(cuFuncGetParamInfo(fn, 2, &off2, &sz2));
  int a_mt = -1, a_sm = -1, a_sm2 = -1;
  int r_amt = static_cast<int>(cuFuncGetAttribute(&a_mt, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn));
  int r_asm = static_cast<int>(cuFuncGetAttribute(&a_sm, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, fn));
  int r_ssm = static_cast<int>(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536));
  int r_ssm_over = static_cast<int>(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 200000));
  int r_cache = static_cast<int>(cuFuncSetCacheConfig(fn, CU_FUNC_CACHE_PREFER_SHARED));
  int r_smcfg = static_cast<int>(cuFuncSetSharedMemConfig(fn, CU_SHARED_MEM_CONFIG_FOUR_BYTE_BANK_SIZE));
  (void)cuFuncGetAttribute(&a_sm2, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, fn);

  /* 4. Driver cuOccupancy* (all 7!) */
  int nb128 = -1, nb256 = -1, nb1024 = -1, nb2048 = -1, nb_bad = -1;
  int r_o128 = static_cast<int>(cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb128, fn, 128, 0));
  int r_o256 = static_cast<int>(cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb256, fn, 256, 0));
  int r_o1024 = static_cast<int>(cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb1024, fn, 1024, 0));
  int r_o2048 = static_cast<int>(cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb2048, fn, 2048, 0));
  int r_oneg = static_cast<int>(cuOccupancyMaxActiveBlocksPerMultiprocessor(&nb_bad, fn, 0, 0));
  int nb_wf = -1, nb_wf_bad = -1;
  int r_owf = static_cast<int>(cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&nb_wf, fn, 256, 0, CU_OCCUPANCY_DISABLE_CACHING_OVERRIDE));
  int r_owf_bad = static_cast<int>(cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&nb_wf_bad, fn, 256, 0, 99u));
  int mg = -1, bs = -1, mg2 = -1, bs2 = -1;
  int r_pot1 = static_cast<int>(cuOccupancyMaxPotentialBlockSize(&mg, &bs, fn, b2d_zero, 0, 0));
  int r_pot2 = static_cast<int>(cuOccupancyMaxPotentialBlockSizeWithFlags(&mg2, &bs2, fn, b2d_4k, 0, 256, CU_OCCUPANCY_DEFAULT));
  size_t avail_sm = 999;
  int r_avail = static_cast<int>(cuOccupancyAvailableDynamicSMemPerBlock(&avail_sm, fn, 1, 256));
  CUlaunchConfig lcfg;
  memset(&lcfg, 0, sizeof(lcfg));
  lcfg.gridDimX = 8; lcfg.gridDimY = 1; lcfg.gridDimZ = 1;
  lcfg.blockDimX = 128; lcfg.blockDimY = 1; lcfg.blockDimZ = 1;
  int pot_cl = -1, act_cl = -1;
  int r_pcl = static_cast<int>(cuOccupancyMaxPotentialClusterSize(&pot_cl, fn, &lcfg));
  int r_acl = static_cast<int>(cuOccupancyMaxActiveClusters(&act_cl, fn, &lcfg));

  /* 5. Driver cuGraph*KernelNode* (7 APIs) */
  CUgraph dg = nullptr;
  (void)cuGraphCreate(&dg, 0);
  CUDA_KERNEL_NODE_PARAMS knp;
  memset(&knp, 0, sizeof(knp));
  knp.func = fn;
  knp.gridDimX = 1; knp.gridDimY = 1; knp.gridDimZ = 1;
  knp.blockDimX = 32; knp.blockDimY = 1; knp.blockDimZ = 1;
  CUdeviceptr d_tmp = 0;
  (void)cuMemAlloc(&d_tmp, 16);
  unsigned int n_arg = 1;
  void* kargs[2] = {&d_tmp, &n_arg};
  knp.kernelParams = kargs;
  CUgraphNode dn = nullptr, dn2 = nullptr;
  int r_dg_add = static_cast<int>(cuGraphAddKernelNode(&dn, dg, nullptr, 0, &knp));
  CUDA_KERNEL_NODE_PARAMS knp_out;
  memset(&knp_out, 0, sizeof(knp_out));
  int r_dg_get = static_cast<int>(cuGraphKernelNodeGetParams(dn, &knp_out));
  knp.blockDimX = 64;
  int r_dg_set = static_cast<int>(cuGraphKernelNodeSetParams(dn, &knp));
  CUkernelNodeAttrValue av, av_out;
  memset(&av, 0, sizeof(av));
  memset(&av_out, 0, sizeof(av_out));
  av.priority = 0;
  int r_dg_sa = static_cast<int>(cuGraphKernelNodeSetAttribute(dn, CU_LAUNCH_ATTRIBUTE_PRIORITY, &av));
  int r_dg_ga = static_cast<int>(cuGraphKernelNodeGetAttribute(dn, CU_LAUNCH_ATTRIBUTE_PRIORITY, &av_out));
  (void)cuGraphAddKernelNode(&dn2, dg, &dn, 1, &knp);
  int r_dg_ca = static_cast<int>(cuGraphKernelNodeCopyAttributes(dn2, dn));
  CUgraphExec dge = nullptr;
  (void)cuGraphInstantiate(&dge, dg, 0);
  knp.blockDimX = 128;
  int r_dg_es = static_cast<int>(cuGraphExecKernelNodeSetParams(dge, dn, &knp));
  (void)cuGraphExecDestroy(dge);
  (void)cuGraphDestroy(dg);
  (void)cuMemFree(d_tmp);

  /* 6. Runtime cudaGraph*KernelNode* (7 APIs) */
  cudaGraph_t rg = nullptr;
  (void)cudaGraphCreate(&rg, 0);
  cudaKernelNodeParams rknp;
  memset(&rknp, 0, sizeof(rknp));
  rknp.func = reinterpret_cast<void*>(empty_rt_kern_p9);
  rknp.gridDim = dim3(1, 1, 1);
  rknp.blockDim = dim3(32, 1, 1);
  int* r_d = nullptr;
  (void)cudaMalloc(&r_d, 16);
  void* rargs[1] = {&r_d};
  rknp.kernelParams = rargs;
  cudaGraphNode_t rn = nullptr, rn2 = nullptr;
  int r_rg_add = static_cast<int>(cudaGraphAddKernelNode(&rn, rg, nullptr, 0, &rknp));
  cudaKernelNodeParams rknp_out;
  memset(&rknp_out, 0, sizeof(rknp_out));
  int r_rg_get = static_cast<int>(cudaGraphKernelNodeGetParams(rn, &rknp_out));
  rknp.blockDim = dim3(64, 1, 1);
  int r_rg_set = static_cast<int>(cudaGraphKernelNodeSetParams(rn, &rknp));
  cudaKernelNodeParams rknp_after = {};
  if (cudaGraphKernelNodeGetParams(rn, &rknp_after) != cudaSuccess || rknp_after.blockDim.x != 64) return 4;
  CUkernelNodeAttrValue rav, rav_out;
  memset(&rav, 0, sizeof(rav));
  memset(&rav_out, 0, sizeof(rav_out));
  rav.priority = -1;
  int r_rg_sa = static_cast<int>(cuGraphKernelNodeSetAttribute(rn, CU_LAUNCH_ATTRIBUTE_PRIORITY, &rav));
  int r_rg_ga = static_cast<int>(cuGraphKernelNodeGetAttribute(rn, CU_LAUNCH_ATTRIBUTE_PRIORITY, &rav_out));
  (void)cudaGraphAddKernelNode(&rn2, rg, &rn, 1, &rknp);
  int r_rg_ca = static_cast<int>(cudaGraphKernelNodeCopyAttributes(rn2, rn));
  CUkernelNodeAttrValue copied = {};
  if (cuGraphKernelNodeGetAttribute(rn2, CU_LAUNCH_ATTRIBUTE_PRIORITY, &copied) != CUDA_SUCCESS ||
      copied.priority != -1) return 5;
  cudaGraphExec_t rge = nullptr;
  (void)cudaGraphInstantiate(&rge, rg, 0);
  rknp.blockDim = dim3(128, 1, 1);
  int r_rg_es = static_cast<int>(cudaGraphExecKernelNodeSetParams(rge, rn, &rknp));
  (void)cudaGraphExecDestroy(rge);
  (void)cudaGraphDestroy(rg);
  (void)cudaFree(r_d);

  (void)cuModuleUnload(mod);

  printf("{\n");
  printf("  \"digests\": {\n");
  printf("    \"linked_global\": \"%s\"\n", dig);
  printf("  },\n");
  printf("  \"func_link_occ\": {\n");
  printf("    \"preinit\": [%d,%d],\n", preinit[0], preinit[1]);
  printf("    \"linker\": [%d,%d,%d,%d,%d,%d,%d,%d,%zu,%d,%d],\n",
         r_lcr, r_ladd1, r_ladd2, r_lcmp, (cubin != nullptr && cubin_sz > 0) ? 1 : 0,
         r_mload, r_ldest, r_mglob, gsz, r_gfn1, r_gfn2);
  printf("    \"func_meta\": [%d,%d,%d,%d,%d,%d,%d,%d,%zu,%zu,%d,%zu,%zu,%d,%zu,%zu],\n",
         r_fmod, fmod == mod ? 1 : 0, r_fname, (fname && strcmp(fname, "k_occ") == 0) ? 1 : 0,
         r_fis, static_cast<int>(fstate), r_fload,
         r_p0, off0, sz0, r_p1, off1, sz1, r_p2, off2, sz2);
  printf("    \"func_attrs\": [%d,%d,%d,%d,%d,%d,%d,%d,%d],\n",
         r_amt, a_mt, r_asm, a_sm, r_ssm, r_ssm_over, r_cache, r_smcfg, a_sm2);
  printf("    \"occupancy\": [%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%zu,%d,%d,%d,%d],\n",
         r_o128, nb128, r_o256, nb256, r_o1024, nb1024, r_o2048, nb2048, r_oneg, nb_bad,
         r_owf, nb_wf, r_owf_bad, r_pot1, mg, bs, r_pot2, mg2, bs2, r_avail, avail_sm,
         r_pcl, pot_cl, r_acl, act_cl);
  printf("    \"drv_graph_kernel\": [%d,%d,%u,%u,%d,%d,%d,%d,%d,%d],\n",
         r_dg_add, r_dg_get, knp_out.gridDimX, knp_out.blockDimX, r_dg_set,
         r_dg_sa, r_dg_ga, av_out.priority, r_dg_ca, r_dg_es);
  printf("    \"rt_graph_kernel\": [%d,%d,%u,%u,%d,%d,%d,%d,%d,%d]\n",
         r_rg_add, r_rg_get, rknp_out.gridDim.x, rknp_out.blockDim.x, r_rg_set,
         r_rg_sa, r_rg_ga, rav_out.priority, r_rg_ca, r_rg_es);
  printf("  }\n");
  printf("}\n");
  return 0;
}
