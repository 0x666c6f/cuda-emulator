/* gb10_parity_ipc_green.cu — unchanged CUDA host+kernel program for PR 4 GB10 parity.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Compiles unchanged with both nvcc (-arch=sm_121a) on NVIDIA GB10 and the CPU emulator.
 * Exercises POSIX-FD shareable MemPool pointer aliasing, POSIX-FD Driver VMM physical-handle
 * aliasing, Green Contexts & SM partitioning (48 SMs), Execution Contexts, IPC handles,
 * External Memory/Semaphore error semantics, Graph Conditional Handles, CUDA Logs,
 * Driver Coredump attributes, and Async Notifications.
 */
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

/* ---- Minimal standalone SHA-256 (FIPS 180-4) ---------------------------------------------- */
struct Sha256 {
  uint32_t h[8];
  uint8_t buf[64];
  size_t len;
  uint64_t total;
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static void sha256_block(Sha256* c, const uint8_t b[64]) {
  static const uint32_t K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
  };
  uint32_t w[64];
  for (int i = 0; i < 16; ++i) {
    w[i] = (uint32_t(b[4 * i]) << 24) | (uint32_t(b[4 * i + 1]) << 16) |
           (uint32_t(b[4 * i + 2]) << 8) | uint32_t(b[4 * i + 3]);
  }
  for (int i = 16; i < 64; ++i) {
    uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = c->h[0], e = c->h[4], f = c->h[5], g = c->h[6], hh = c->h[7];
  uint32_t bb = c->h[1], cc = c->h[2], d = c->h[3];
  for (int i = 0; i < 64; ++i) {
    uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
    uint32_t ch = (e & f) ^ ((~e) & g);
    uint32_t t1 = hh + S1 + ch + K[i] + w[i];
    uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
    uint32_t maj = (a & bb) ^ (a & cc) ^ (bb & cc);
    uint32_t t2 = S0 + maj;
    hh = g; g = f; f = e; e = d + t1;
    d = cc; cc = bb; bb = a; a = t1 + t2;
  }
  c->h[0] += a; c->h[1] += bb; c->h[2] += cc; c->h[3] += d;
  c->h[4] += e; c->h[5] += f; c->h[6] += g; c->h[7] += hh;
}

static void sha256_bytes_hex(const void* data, size_t n, char out[65]) {
  Sha256 c;
  c.h[0] = 0x6a09e667u; c.h[1] = 0xbb67ae85u; c.h[2] = 0x3c6ef372u; c.h[3] = 0xa54ff53au;
  c.h[4] = 0x510e527fu; c.h[5] = 0x9b05688cu; c.h[6] = 0x1f83d9abu; c.h[7] = 0x5be0cd19u;
  c.len = 0; c.total = n;
  const uint8_t* p = static_cast<const uint8_t*>(data);
  while (n > 0) {
    size_t take = (64 - c.len < n) ? (64 - c.len) : n;
    memcpy(c.buf + c.len, p, take);
    c.len += take; p += take; n -= take;
    if (c.len == 64) { sha256_block(&c, c.buf); c.len = 0; }
  }
  uint64_t bits = c.total * 8ull;
  c.buf[c.len++] = 0x80u;
  if (c.len > 56) {
    while (c.len < 64) c.buf[c.len++] = 0;
    sha256_block(&c, c.buf);
    c.len = 0;
  }
  while (c.len < 56) c.buf[c.len++] = 0;
  for (int i = 7; i >= 0; --i) c.buf[56 + (7 - i)] = uint8_t((bits >> (i * 8)) & 0xffu);
  sha256_block(&c, c.buf);
  static const char hex[] = "0123456789abcdef";
  for (int i = 0; i < 8; ++i) {
    for (int j = 7; j >= 0; --j) out[i * 8 + (7 - j)] = hex[(c.h[i] >> (j * 4)) & 0xfu];
  }
  out[64] = '\0';
}

__global__ void p4_mix_kernel(uint32_t* out, const uint32_t* in, uint32_t salt, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    uint32_t x = in[i] ^ (salt + uint32_t(i) * 0x9e3779b9u);
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    out[i] = x;
  }
}

static void dummy_log_cb(void* data, CUlogLevel level, char* msg, size_t len) {
  (void)data; (void)level; (void)msg; (void)len;
}

static void dummy_async_cb(CUasyncNotificationInfo* info, void* ud, CUasyncCallbackHandle h) {
  (void)info; (void)ud; (void)h;
}

int main() {
  cudaFree(0);
  CUcontext pctx = nullptr;
  cuCtxGetCurrent(&pctx);

  const int N = 256;
  uint32_t h_in[N];
  for (int i = 0; i < N; ++i) h_in[i] = uint32_t(i * 131u + 17u);
  uint32_t* d_in = nullptr;
  cudaMalloc(&d_in, sizeof(h_in));
  cudaMemcpy(d_in, h_in, sizeof(h_in), cudaMemcpyHostToDevice);

  /* ---- 1. MemPool POSIX_FD Export/Import & Kernel Aliasing -------------------------------- */
  cudaMemPoolProps mpp{};
  mpp.allocType = cudaMemAllocationTypePinned;
  mpp.handleTypes = cudaMemHandleTypePosixFileDescriptor;
  mpp.location.type = cudaMemLocationTypeDevice;
  mpp.location.id = 0;
  cudaMemPool_t pool = nullptr;
  int r_mp_cr = (int)cudaMemPoolCreate(&pool, &mpp);
  int mp_fd = -1;
  int r_mp_exp = (int)cudaMemPoolExportToShareableHandle(&mp_fd, pool, cudaMemHandleTypePosixFileDescriptor, 0);
  int r_mp_exp_bf = (int)cudaMemPoolExportToShareableHandle(&mp_fd, pool, cudaMemHandleTypePosixFileDescriptor, 1);
  int r_mp_exp_bt = (int)cudaMemPoolExportToShareableHandle(&mp_fd, pool, cudaMemHandleTypeNone, 0);
  cudaMemPool_t imp_pool = nullptr;
  int r_mp_imp = (int)cudaMemPoolImportFromShareableHandle(&imp_pool, (void*)(uintptr_t)mp_fd,
                                                           cudaMemHandleTypePosixFileDescriptor, 0);
  cudaMemPool_t bad_imp = nullptr;
  int r_mp_imp_ptr = (int)cudaMemPoolImportFromShareableHandle(&bad_imp, &mp_fd,
                                                               cudaMemHandleTypePosixFileDescriptor, 0);
  void* d_pool_orig = nullptr;
  cudaMallocFromPoolAsync(&d_pool_orig, sizeof(h_in), pool, 0);
  cudaStreamSynchronize(0);

  cudaMemPoolPtrExportData ped{};
  int r_mp_ep = (int)cudaMemPoolExportPointer(&ped, d_pool_orig);
  void* d_pool_imp = nullptr;
  int r_mp_ip = (int)cudaMemPoolImportPointer(&d_pool_imp, imp_pool, &ped);
  void* bad_p = nullptr;
  int r_mp_alloc_imp = (int)cudaMallocFromPoolAsync(&bad_p, 256, imp_pool, 0);
  int r_mp_set_imp = (int)cudaDeviceSetMemPool(0, imp_pool);

  cudaLaunchConfig_t cfg = {dim3(4, 1, 1), dim3(64, 1, 1), 0, 0, nullptr, 0};
  cudaLaunchKernelEx(&cfg, p4_mix_kernel, static_cast<uint32_t*>(d_pool_orig), d_in, 0x11223344u, N);
  cudaStreamSynchronize(0);

  uint32_t h_pool_alias[N]{};
  cudaMemcpy(h_pool_alias, d_pool_imp, sizeof(h_pool_alias), cudaMemcpyDeviceToHost);
  char dig_pool[65]{};
  sha256_bytes_hex(h_pool_alias, sizeof(h_pool_alias), dig_pool);

  cudaFree(d_pool_imp);
  cudaFree(d_pool_orig);
  cudaMemPoolDestroy(imp_pool);
  close(mp_fd);
  cudaMemPoolDestroy(pool);

  /* ---- 2. Driver VMM POSIX_FD Export/Import & Kernel Aliasing ----------------------------- */
  CUmemAllocationProp vprop{};
  vprop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  vprop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  vprop.location.id = 0;
  vprop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  size_t gran = 0;
  cuMemGetAllocationGranularity(&gran, &vprop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
  CUmemGenericAllocationHandle vh1 = 0, vh2 = 0;
  int r_vmm_cr = (int)cuMemCreate(&vh1, gran, &vprop, 0);
  int vfd = -1;
  int r_vmm_exp = (int)cuMemExportToShareableHandle(&vfd, vh1, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
  int r_vmm_exp_bf = (int)cuMemExportToShareableHandle(&vfd, vh1, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 1);
  int r_vmm_exp_bt = (int)cuMemExportToShareableHandle(&vfd, vh1, CU_MEM_HANDLE_TYPE_NONE, 0);
  int r_vmm_imp = (int)cuMemImportFromShareableHandle(&vh2, (void*)(uintptr_t)vfd, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
  CUmemGenericAllocationHandle vh_bad = 0;
  int r_vmm_imp_ptr = (int)cuMemImportFromShareableHandle(&vh_bad, &vfd, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
  close(vfd);

  CUdeviceptr va1 = 0, va2 = 0;
  cuMemAddressReserve(&va1, gran, 0, 0, 0);
  cuMemAddressReserve(&va2, gran, 0, 0, 0);
  cuMemMap(va1, gran, 0, vh1, 0);
  cuMemMap(va2, gran, 0, vh2, 0);
  CUmemAccessDesc vad{};
  vad.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  vad.location.id = 0;
  vad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  cuMemSetAccess(va1, gran, &vad, 1);
  cuMemSetAccess(va2, gran, &vad, 1);
  int dmabuf_fd = -1;
  int r_dmabuf = (int)cuMemGetHandleForAddressRange(&dmabuf_fd, va1, gran, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);

  cudaLaunchKernelEx(&cfg, p4_mix_kernel, reinterpret_cast<uint32_t*>((uintptr_t)va1), d_in, 0x55667788u, N);
  cudaStreamSynchronize(0);
  uint32_t h_vmm_alias[N]{};
  cuMemcpyDtoH(h_vmm_alias, va2, sizeof(h_vmm_alias));
  char dig_vmm[65]{};
  sha256_bytes_hex(h_vmm_alias, sizeof(h_vmm_alias), dig_vmm);

  cuMemUnmap(va1, gran);
  cuMemUnmap(va2, gran);
  cuMemAddressFree(va1, gran);
  cuMemAddressFree(va2, gran);
  cuMemRelease(vh2);
  cuMemRelease(vh1);

  /* ---- 3. Green Contexts, SM Partitioning, Execution Contexts & Kernel Launch ------------- */
  CUdevResource devSm{}, devWq{};
  int r_dsm = (int)cuDeviceGetDevResource(0, &devSm, CU_DEV_RESOURCE_TYPE_SM);
  int r_dwq = (int)cuDeviceGetDevResource(0, &devWq, CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG);
  int r_dinv = (int)cuDeviceGetDevResource(0, &devWq, CU_DEV_RESOURCE_TYPE_INVALID);

  unsigned int sp_mc[9] = {1, 4, 8, 10, 16, 24, 32, 48, 49};
  int sp0_rc[9]{}, sp1_rc[9]{};
  unsigned int sp0_nb[9]{}, sp0_sm[9]{}, sp0_rem[9]{};
  unsigned int sp1_nb[9]{}, sp1_sm[9]{}, sp1_rem[9]{};
  for (int i = 0; i < 9; ++i) {
    unsigned int nb = 0;
    sp0_rc[i] = (int)cuDevSmResourceSplitByCount(nullptr, &nb, &devSm, nullptr, 0, sp_mc[i]);
    sp0_nb[i] = nb;
    if (sp0_rc[i] == 0 && nb > 0 && nb <= 48) {
      CUdevResource ps[48]{}, rem{};
      unsigned int n2 = nb;
      cuDevSmResourceSplitByCount(ps, &n2, &devSm, &rem, 0, sp_mc[i]);
      sp0_sm[i] = ps[0].sm.smCount;
      sp0_rem[i] = rem.sm.smCount;
    }
    nb = 0;
    sp1_rc[i] = (int)cuDevSmResourceSplitByCount(nullptr, &nb, &devSm, nullptr,
                                                 CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING, sp_mc[i]);
    sp1_nb[i] = nb;
    if (sp1_rc[i] == 0 && nb > 0 && nb <= 48) {
      CUdevResource ps[48]{}, rem{};
      unsigned int n2 = nb;
      cuDevSmResourceSplitByCount(ps, &n2, &devSm, &rem, CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING, sp_mc[i]);
      sp1_sm[i] = ps[0].sm.smCount;
      sp1_rem[i] = rem.sm.smCount;
    }
  }

  CUdevResource gparts[2]{}, grem{};
  unsigned int gnb = 2;
  cuDevSmResourceSplitByCount(gparts, &gnb, &devSm, &grem, 0, 16);
  CUdevResourceDesc gdesc = nullptr;
  int r_gd = (int)cuDevResourceGenerateDesc(&gdesc, &gparts[0], 1);
  CUgreenCtx gctx = nullptr;
  int r_gc = (int)cuGreenCtxCreate(&gctx, gdesc, 0, CU_GREEN_CTX_DEFAULT_STREAM);
  unsigned long long gid = 0;
  int r_gid = (int)cuGreenCtxGetId(gctx, &gid);
  CUdevResource gres{}, cres{};
  int r_gres = (int)cuGreenCtxGetDevResource(gctx, &gres, CU_DEV_RESOURCE_TYPE_SM);
  CUcontext cfromg = nullptr;
  int r_cfg = (int)cuCtxFromGreenCtx(&cfromg, gctx);
  int r_cres = (int)cuCtxGetDevResource(cfromg, &cres, CU_DEV_RESOURCE_TYPE_SM);
  CUstream gstream = nullptr;
  int r_gs = (int)cuGreenCtxStreamCreate(&gstream, gctx, CU_STREAM_NON_BLOCKING, 0);
  CUgreenCtx qg = nullptr;
  int r_sqg = (int)cuStreamGetGreenCtx(gstream, &qg);
  CUcontext sc1 = nullptr, sc2 = nullptr;
  CUgreenCtx sg2 = nullptr;
  int r_sc1 = (int)cuStreamGetCtx(gstream, &sc1);
  int r_sc2 = (int)cuStreamGetCtx_v2(gstream, &sc2, &sg2);
  CUevent gev = nullptr;
  cuEventCreate(&gev, CU_EVENT_DEFAULT);
  int r_gre = (int)cuGreenCtxRecordEvent(gctx, gev);
  int r_gwe = (int)cuGreenCtxWaitEvent(gctx, gev);
  cuEventDestroy(gev);

  uint32_t* d_green_out = nullptr;
  cudaMalloc(&d_green_out, sizeof(h_in));
  cudaLaunchConfig_t gcfg = cfg;
  gcfg.stream = gstream;
  cudaLaunchKernelEx(&gcfg, p4_mix_kernel, d_green_out, d_in, 0x99aabbccu, N);
  cudaStreamSynchronize(gstream);
  uint32_t h_green[N]{};
  cudaMemcpy(h_green, d_green_out, sizeof(h_green), cudaMemcpyDeviceToHost);
  char dig_green[65]{};
  sha256_bytes_hex(h_green, sizeof(h_green), dig_green);
  cudaFree(d_green_out);

  CUstream nstream = nullptr;
  cuStreamCreate(&nstream, 0);
  CUgreenCtx nqg = (CUgreenCtx)0x1;
  int r_nqg = (int)cuStreamGetGreenCtx(nstream, &nqg);
  CUcontext nsc = nullptr;
  CUgreenCtx nsg = (CUgreenCtx)0x1;
  int r_nsc2 = (int)cuStreamGetCtx_v2(nstream, &nsc, &nsg);
  cuStreamDestroy(nstream);
  cuStreamDestroy(gstream);
  cuGreenCtxDestroy(gctx);

  /* Runtime execution context primary flow */
  cudaExecutionContext_t pec = nullptr;
  int r_pec_get = (int)cudaDeviceGetExecutionCtx(&pec, 0);
  int pec_dev = -1;
  int r_pec_dev = (int)cudaExecutionCtxGetDevice(&pec_dev, pec);
  unsigned long long pec_id = 0;
  int r_pec_id = (int)cudaExecutionCtxGetId(pec, &pec_id);
  cudaDevResource pec_sm{};
  int r_pec_sm = (int)cudaExecutionCtxGetDevResource(pec, &pec_sm, cudaDevResourceTypeSm);
  int r_pec_sync = (int)cudaExecutionCtxSynchronize(pec);
  cudaEvent_t peev = nullptr;
  cudaEventCreate(&peev);
  int r_pec_rec = (int)cudaExecutionCtxRecordEvent(pec, peev);
  int r_pec_wait = (int)cudaExecutionCtxWaitEvent(pec, peev);
  cudaEventDestroy(peev);
  cudaStream_t pecs = nullptr;
  int r_pec_str = (int)cudaExecutionCtxStreamCreate(&pecs, pec, cudaStreamNonBlocking, 0);
  if (pecs) cudaStreamDestroy(pecs);
  int r_pec_des = (int)cudaExecutionCtxDestroy(pec);

  /* ---- 4. IPC, External Mem/Sem errors, Conditional Handle, Logs, Coredump, AsyncNotif ---- */
  cudaIpcMemHandle_t imh{};
  int r_ipc_gm = (int)cudaIpcGetMemHandle(&imh, d_in);
  void* d_ipc = nullptr;
  int r_ipc_om_same = (int)cudaIpcOpenMemHandle(&d_ipc, imh, cudaIpcMemLazyEnablePeerAccess);
  int r_ipc_om_f0 = (int)cudaIpcOpenMemHandle(&d_ipc, imh, 0);
  int r_ipc_cm_orig = (int)cudaIpcCloseMemHandle(d_in);
  int stack_v = 0;
  int r_ipc_gm_host = (int)cudaIpcGetMemHandle(&imh, &stack_v);

  cudaEvent_t ev_plain = nullptr, ev_ipc = nullptr, ev_open = nullptr;
  cudaEventCreate(&ev_plain);
  cudaEventCreateWithFlags(&ev_ipc, cudaEventInterprocess | cudaEventDisableTiming);
  cudaIpcEventHandle_t ieh{};
  int r_ipc_ge_plain = (int)cudaIpcGetEventHandle(&ieh, ev_plain);
  int r_ipc_ge_ipc = (int)cudaIpcGetEventHandle(&ieh, ev_ipc);
  int r_ipc_oe_same = (int)cudaIpcOpenEventHandle(&ev_open, ieh);
  cudaEventDestroy(ev_ipc);
  cudaEventDestroy(ev_plain);

  cudaExternalMemory_t em = nullptr;
  cudaExternalMemoryHandleDesc emd{};
  emd.type = cudaExternalMemoryHandleTypeOpaqueFd;
  emd.handle.fd = -1;
  emd.size = 4096;
  int r_em_badfd = (int)cudaImportExternalMemory(&em, &emd);
  emd.size = 0;
  int r_em_zsz = (int)cudaImportExternalMemory(&em, &emd);
  cudaExternalSemaphore_t es = nullptr;
  cudaExternalSemaphoreHandleDesc esd{};
  esd.type = cudaExternalSemaphoreHandleTypeOpaqueFd;
  esd.handle.fd = -1;
  int r_es_badfd = (int)cudaImportExternalSemaphore(&es, &esd);

  cudaGraph_t cg = nullptr;
  cudaGraphCreate(&cg, 0);
  cudaGraphConditionalHandle ch = 0;
  int r_ch_ok = (int)cudaGraphConditionalHandleCreate(&ch, cg, 5, cudaGraphCondAssignDefault);
  int r_ch_bf = (int)cudaGraphConditionalHandleCreate(&ch, cg, 5, 99);
  int r_ch_null = (int)cudaGraphConditionalHandleCreate(nullptr, cg, 0, 0);
  cudaGraphDestroy(cg);

  CUlogIterator lit = 0;
  int r_lc = (int)cuLogsCurrent(&lit, 0);
  char lbuf[512]{};
  size_t lsz_clean = sizeof(lbuf);
  int r_lm_clean = (int)cuLogsDumpToMemory(&lit, lbuf, &lsz_clean, 0);
  size_t lsz_null = 0;
  int r_lm_null = (int)cuLogsDumpToMemory(&lit, nullptr, &lsz_null, 0);
  size_t lsz_after = sizeof(lbuf);
  int r_lm_after = (int)cuLogsDumpToMemory(&lit, lbuf, &lsz_after, 0);
  int r_lf_bad = (int)cuLogsDumpToFile(&lit, "/nonexistent_dir_gb10_parity/log.txt", 0);
  CUlogsCallbackHandle lcb = nullptr;
  int r_lr = (int)cuLogsRegisterCallback(dummy_log_cb, nullptr, &lcb);
  int r_lu = (int)cuLogsUnregisterCallback(lcb);

  bool cd_b[4]{};
  int r_cd_b[4]{}, r_cd_b_bad[4]{};
  for (int a = 1; a <= 4; ++a) {
    size_t s1 = 1, s4 = 4;
    uint32_t tmp = 0;
    r_cd_b[a - 1] = (int)cuCoredumpGetAttributeGlobal((CUcoredumpSettings)a, &cd_b[a - 1], &s1);
    r_cd_b_bad[a - 1] = (int)cuCoredumpGetAttributeGlobal((CUcoredumpSettings)a, &tmp, &s4);
  }
  uint32_t cd_gf = 99;
  size_t sz4 = 4, sz1 = 1;
  uint8_t b1 = 0;
  int r_cd_gf = (int)cuCoredumpGetAttributeGlobal(CU_COREDUMP_GENERATION_FLAGS, &cd_gf, &sz4);
  int r_cd_gf_bad = (int)cuCoredumpGetAttributeGlobal(CU_COREDUMP_GENERATION_FLAGS, &b1, &sz1);
  bool en = true, en_out = false;
  size_t s_en = 1, s_out = 1;
  int r_cd_set = (int)cuCoredumpSetAttributeGlobal(CU_COREDUMP_ENABLE_ON_EXCEPTION, &en, &s_en);
  int r_cd_get = (int)cuCoredumpGetAttributeGlobal(CU_COREDUMP_ENABLE_ON_EXCEPTION, &en_out, &s_out);
  en = false; s_en = 1;
  cuCoredumpSetAttributeGlobal(CU_COREDUMP_ENABLE_ON_EXCEPTION, &en, &s_en);

  CUasyncCallbackHandle ah = nullptr;
  int r_ar = (int)cuDeviceRegisterAsyncNotification(0, dummy_async_cb, nullptr, &ah);
  int r_au = (int)cuDeviceUnregisterAsyncNotification(0, ah);

  cudaFree(d_in);

  printf("{\n");
  printf("  \"digests\": {\n");
  printf("    \"mempool_posix_fd_alias\": \"%s\",\n", dig_pool);
  printf("    \"vmm_posix_fd_alias\": \"%s\",\n", dig_vmm);
  printf("    \"green_ctx_stream_kernel\": \"%s\"\n", dig_green);
  printf("  },\n");
  printf("  \"shareable\": {\n");
  printf("    \"mempool\": [%d, %d, %d, %d, %d, %d, %d, %d, %d, %d],\n",
         r_mp_cr, r_mp_exp, r_mp_exp_bf, r_mp_exp_bt, r_mp_imp, r_mp_imp_ptr,
         r_mp_ep, r_mp_ip, r_mp_alloc_imp, r_mp_set_imp);
  printf("    \"vmm\": [%d, %d, %d, %d, %d, %d, %d]\n",
         r_vmm_cr, r_vmm_exp, r_vmm_exp_bf, r_vmm_exp_bt, r_vmm_imp, r_vmm_imp_ptr, r_dmabuf);
  printf("  },\n");
  printf("  \"green_ctx\": {\n");
  printf("    \"device_res\": [%d, %u, %u, %u, %d, %d],\n",
         r_dsm, devSm.sm.smCount, devSm.sm.minSmPartitionSize, devSm.sm.smCoscheduledAlignment, r_dwq, r_dinv);
  printf("    \"split_default\": [");
  for (int i = 0; i < 9; ++i) {
    printf("[%d, %u, %u, %u]%s", sp0_rc[i], sp0_nb[i], sp0_sm[i], sp0_rem[i], i + 1 < 9 ? ", " : "");
  }
  printf("],\n");
  printf("    \"split_ignore_cosched\": [");
  for (int i = 0; i < 9; ++i) {
    printf("[%d, %u, %u, %u]%s", sp1_rc[i], sp1_nb[i], sp1_sm[i], sp1_rem[i], i + 1 < 9 ? ", " : "");
  }
  printf("],\n");
  printf("    \"driver_flow\": [%d, %d, %d, %d, %u, %d, %d, %u, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d],\n",
         r_gd, r_gc, r_gid, r_gres, gres.sm.smCount, r_cfg, r_cres, cres.sm.smCount,
         r_gs, r_sqg, (int)(qg == gctx), r_sc1, (int)(sc1 == cfromg), r_sc2, (int)(sc2 == pctx), (int)(sg2 == gctx),
         r_gre, r_gwe, r_nqg, (int)(nqg == nullptr), r_nsc2, (int)(nsc == pctx), (int)(nsg == nullptr), (int)(gid >= 2));
  printf("    \"rt_primary_exec_ctx\": [%d, %d, %d, %d, %llu, %d, %u, %d, %d, %d, %d, %d]\n",
         r_pec_get, r_pec_dev, pec_dev, r_pec_id, pec_id, r_pec_sm, pec_sm.sm.smCount,
         r_pec_sync, r_pec_rec, r_pec_wait, r_pec_str, r_pec_des);
  printf("  },\n");
  printf("  \"ipc_ext_diag\": {\n");
  printf("    \"ipc\": [%d, %d, %d, %d, %d, %d, %d, %d],\n",
         r_ipc_gm, r_ipc_om_same, r_ipc_om_f0, r_ipc_cm_orig, r_ipc_gm_host,
         r_ipc_ge_plain, r_ipc_ge_ipc, r_ipc_oe_same);
  printf("    \"ext_and_cond\": [%d, %d, %d, %d, %d, %d, %d],\n",
         r_em_badfd, r_em_zsz, r_es_badfd, r_ch_ok, (int)(ch >= 1), r_ch_bf, r_ch_null);
  printf("    \"logs_and_async\": [%d, %d, %zu, %d, %d, %d, %d, %d, %d, %d, %d],\n",
         r_lc, r_lm_clean, lsz_clean, r_lm_null, r_lm_after, (int)(lsz_after > 0), r_lf_bad, r_lr, r_lu, r_ar, r_au);
  printf("    \"coredump\": [%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %u, %d, %d, %d, %d]\n",
         r_cd_b[0], (int)cd_b[0], r_cd_b_bad[0],
         r_cd_b[1], (int)cd_b[1], r_cd_b_bad[1],
         r_cd_b[2], (int)cd_b[2], r_cd_b_bad[2],
         r_cd_b[3], (int)cd_b[3], r_cd_b_bad[3],
         r_cd_gf, cd_gf, r_cd_gf_bad, r_cd_set, r_cd_get, (int)en_out);
  printf("  }\n");
  printf("}\n");
  return 0;
}
