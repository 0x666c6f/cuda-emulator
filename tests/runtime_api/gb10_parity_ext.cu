/* gb10_parity_ext.cu — unchanged CUDA host + kernel program exercising PR 2 Runtime & Driver API
 * extensions (MemPools, Driver VMM + kernel execution + aliasing, Managed range queries, Stream
 * MemOps, Stream attributes, Device symbols, Entry-point lookup, and Peer/P2P), compiled verbatim with:
 *   1) nvcc -std=c++17 -O2 -arch=sm_121a (NVIDIA GB10 hardware)
 *   2) g++ -x c++ -include launch_ex.h -include cuda_builtins.h (CPU emulator, libcuda_emulator_sim)
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cuda.h>
#include <cuda_runtime.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct Sha256 {
  uint32_t h[8];
  uint8_t buf[64];
  size_t buflen;
  uint64_t total;
};

static inline uint32_t rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

static void sha256_init(Sha256* s) {
  s->h[0] = 0x6a09e667u; s->h[1] = 0xbb67ae85u; s->h[2] = 0x3c6ef372u; s->h[3] = 0xa54ff53au;
  s->h[4] = 0x510e527fu; s->h[5] = 0x9b05688cu; s->h[6] = 0x1f83d9abu; s->h[7] = 0x5be0cd19u;
  s->buflen = 0; s->total = 0;
}

static void sha256_block(Sha256* s, const uint8_t blk[64]) {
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
    w[i] = (uint32_t(blk[4 * i]) << 24) | (uint32_t(blk[4 * i + 1]) << 16) |
           (uint32_t(blk[4 * i + 2]) << 8) | uint32_t(blk[4 * i + 3]);
  }
  for (int i = 16; i < 64; ++i) {
    const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3];
  uint32_t e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
  for (int i = 0; i < 64; ++i) {
    const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
    const uint32_t ch = (e & f) ^ ((~e) & g);
    const uint32_t t1 = h + S1 + ch + K[i] + w[i];
    const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
    const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t t2 = S0 + maj;
    h = g; g = f; f = e; e = d + t1;
    d = c; c = b; b = a; a = t1 + t2;
  }
  s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
  s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

static void sha256_update(Sha256* s, const void* data, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  s->total += n;
  while (n > 0) {
    const size_t take = (64u - s->buflen < n) ? (64u - s->buflen) : n;
    memcpy(s->buf + s->buflen, p, take);
    s->buflen += take; p += take; n -= take;
    if (s->buflen == 64u) { sha256_block(s, s->buf); s->buflen = 0; }
  }
}

static void hash_bytes(const void* data, size_t n, char out[65]) {
  Sha256 s;
  sha256_init(&s);
  sha256_update(&s, data, n);
  const uint64_t bits = s.total * 8ull;
  uint8_t pad = 0x80u, zero = 0u;
  sha256_update(&s, &pad, 1);
  while (s.buflen != 56u) sha256_update(&s, &zero, 1);
  uint8_t lenb[8];
  for (int i = 0; i < 8; ++i) lenb[i] = uint8_t((bits >> (56 - 8 * i)) & 0xffu);
  sha256_update(&s, lenb, 8);
  static const char hex[] = "0123456789abcdef";
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j)
      out[i * 8 + j] = hex[(s.h[i] >> (28 - 4 * j)) & 0xfu];
  out[64] = '\0';
}

__device__ uint32_t g_parity_sym[32];

__global__ void k_vmm_pool_sym(const uint32_t* pool_in, uint32_t* vmm_io, uint32_t n) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint32_t s = g_parity_sym[i & 31u];
  vmm_io[i] = (vmm_io[i] ^ (pool_in[i] * 2654435761u)) + s + i * 17u;
}

int main(void) {
  cuInit(0);
  CUdevice dev = 0;
  cuDeviceGet(&dev, 0);
  CUcontext pctx = nullptr;
  cuDevicePrimaryCtxRetain(&pctx, dev);
  cuCtxSetCurrent(pctx);

  /* 1. Device symbols + MemPool + Driver VMM aliased kernel execution */
  uint32_t h_sym[32], h_sym_back[32] = {};
  for (uint32_t i = 0; i < 32; ++i) h_sym[i] = 0x9e3779b9u ^ (i * 0x1020304u);
  void* sym_addr = nullptr;
  size_t sym_sz = 0;
  const int sa_rc = static_cast<int>(cudaGetSymbolAddress(&sym_addr, g_parity_sym));
  const int ss_rc = static_cast<int>(cudaGetSymbolSize(&sym_sz, g_parity_sym));
  const int s2d_rc = static_cast<int>(cudaMemcpyToSymbol(g_parity_sym, h_sym, sizeof(h_sym), 0, cudaMemcpyHostToDevice));
  const int d2s_rc = static_cast<int>(cudaMemcpyFromSymbol(h_sym_back, g_parity_sym, sizeof(h_sym_back), 0, cudaMemcpyDeviceToHost));

  cudaStream_t s1 = nullptr, s2 = nullptr;
  cudaStreamCreate(&s1);
  cudaStreamCreate(&s2);

  cudaMemLocation loc0 = {cudaMemLocationTypeDevice, {0}};
  cudaMemPool_t dpool = nullptr, cpool = nullptr, lpool = nullptr, npool = nullptr;
  const int dp_rc = static_cast<int>(cudaDeviceGetDefaultMemPool(&dpool, 0));
  const int dp_bad_rc = static_cast<int>(cudaDeviceGetDefaultMemPool(&dpool, 1));
  const int gp_rc = static_cast<int>(cudaDeviceGetMemPool(&cpool, 0));
  const int ldp_rc = static_cast<int>(cudaMemGetDefaultMemPool(&lpool, &loc0, cudaMemAllocationTypePinned));
  int r1 = -1, r2 = -1, r3 = -1;
  uint64_t thresh = 999u;
  cudaMemPoolGetAttribute(dpool, cudaMemPoolReuseFollowEventDependencies, &r1);
  cudaMemPoolGetAttribute(dpool, cudaMemPoolReuseAllowOpportunistic, &r2);
  cudaMemPoolGetAttribute(dpool, cudaMemPoolReuseAllowInternalDependencies, &r3);
  cudaMemPoolGetAttribute(dpool, cudaMemPoolAttrReleaseThreshold, &thresh);
  const int des_def_rc = static_cast<int>(cudaMemPoolDestroy(dpool));
  cudaMemAccessFlags acc0 = cudaMemAccessFlagsProtNone;
  const int gacc_rc = static_cast<int>(cudaMemPoolGetAccess(&acc0, dpool, &loc0));

  cudaMemPoolProps pprops{};
  pprops.allocType = cudaMemAllocationTypePinned;
  pprops.handleTypes = cudaMemHandleTypeNone;
  pprops.location = loc0;
  const int pcr_rc = static_cast<int>(cudaMemPoolCreate(&npool, &pprops));

  const uint32_t N = 256u;
  uint32_t h_in[N], h_vmm_init[N], h_vmm_out[N] = {};
  for (uint32_t i = 0; i < N; ++i) {
    h_in[i] = i * 31u + 7u;
    h_vmm_init[i] = 0xa5a50000u | i;
  }
  uint32_t* d_pool_in = nullptr;
  const int pmal_rc = static_cast<int>(cudaMallocFromPoolAsync(&d_pool_in, N * sizeof(uint32_t), npool, s1));
  uint64_t np_used = 0, nz = 16u, z0 = 0u;
  cudaMemPoolGetAttribute(npool, cudaMemPoolAttrUsedMemCurrent, &np_used);
  const int hi_nz_rc = static_cast<int>(cudaMemPoolSetAttribute(npool, cudaMemPoolAttrUsedMemHigh, &nz));
  const int hi_z_rc = static_cast<int>(cudaMemPoolSetAttribute(npool, cudaMemPoolAttrUsedMemHigh, &z0));
  cudaMemcpyAsync(d_pool_in, h_in, N * sizeof(uint32_t), cudaMemcpyHostToDevice, s1);

  /* Driver VMM: 2 MiB granularity, reserve 4 MiB, map SAME handle twice (ring-buffer alias!), run kernel on alias 0, read from alias 1! */
  CUmemAllocationProp vprop{};
  vprop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  vprop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  vprop.location.id = 0;
  size_t gmin = 0, grec = 0;
  const int gmin_rc = static_cast<int>(cuMemGetAllocationGranularity(&gmin, &vprop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  const int grec_rc = static_cast<int>(cuMemGetAllocationGranularity(&grec, &vprop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
  CUmemGenericAllocationHandle vh = 0, vh_ret = 0;
  const int vcr_bad_rc = static_cast<int>(cuMemCreate(&vh, 123, &vprop, 0));
  const int vcr_rc = static_cast<int>(cuMemCreate(&vh, gmin, &vprop, 0));
  CUdeviceptr va = 0;
  const int vres_rc = static_cast<int>(cuMemAddressReserve(&va, 2 * gmin, 0, 0, 0));
  const int vmap0_rc = static_cast<int>(cuMemMap(va, gmin, 0, vh, 0));
  const int vmap1_rc = static_cast<int>(cuMemMap(va + gmin, gmin, 0, vh, 0));
  CUmemAccessDesc vdesc{};
  vdesc.location = vprop.location;
  vdesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  unsigned long long fl0 = 99, fl1 = 99;
  cuMemGetAccess(&fl0, &vdesc.location, va);
  const int vsacc_rc = static_cast<int>(cuMemSetAccess(va, 2 * gmin, &vdesc, 1));
  cuMemGetAccess(&fl1, &vdesc.location, va);
  CUmemAllocationProp vprop_out{};
  cuMemGetAllocationPropertiesFromHandle(&vprop_out, vh);
  const int vret_rc = static_cast<int>(cuMemRetainAllocationHandle(&vh_ret, reinterpret_cast<void*>(static_cast<uintptr_t>(va))));
  if (vret_rc == 0) cuMemRelease(vh_ret);

  cuMemcpyHtoDAsync(va, h_vmm_init, N * sizeof(uint32_t), s1);
  const cudaLaunchConfig_t cfg{dim3(N / 32u, 1, 1), dim3(32, 1, 1), 0, s1, nullptr, 0};
  const int launch_rc = static_cast<int>(
      cudaLaunchKernelEx(&cfg, k_vmm_pool_sym, d_pool_in, reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(va)), N));
  /* Read back from the SECOND alias (va + gmin)! */
  cuMemcpyDtoHAsync(h_vmm_out, va + gmin, N * sizeof(uint32_t), s1);
  cudaStreamSynchronize(s1);

  char vmm_kernel_sha[65], sym_sha[65];
  hash_bytes(h_vmm_out, sizeof(h_vmm_out), vmm_kernel_sha);
  hash_bytes(h_sym_back, sizeof(h_sym_back), sym_sha);

  cudaFreeAsync(d_pool_in, s1);
  cudaStreamSynchronize(s1);
  const int trim_rc = static_cast<int>(cudaMemPoolTrimTo(npool, 0));
  const int pdes_rc = static_cast<int>(cudaMemPoolDestroy(npool));
  const int vunmap0_rc = static_cast<int>(cuMemUnmap(va, gmin));
  const int vunmap1_rc = static_cast<int>(cuMemUnmap(va + gmin, gmin));
  const int vrel_rc = static_cast<int>(cuMemRelease(vh));
  const int vfree_rc = static_cast<int>(cuMemAddressFree(va, 2 * gmin));

  /* 2. Managed range attributes + stream attach */
  void* um = nullptr;
  cudaMallocManaged(&um, 4096, cudaMemAttachGlobal);
  int rm0 = -1, pref0 = -99, acc_by0 = -99, lpf0 = -99;
  cudaMemRangeGetAttribute(&rm0, sizeof(rm0), cudaMemRangeAttributeReadMostly, um, 4096);
  cudaMemRangeGetAttribute(&pref0, sizeof(pref0), cudaMemRangeAttributePreferredLocation, um, 4096);
  cudaMemRangeGetAttribute(&acc_by0, sizeof(acc_by0), cudaMemRangeAttributeAccessedBy, um, 4096);
  cudaMemRangeGetAttribute(&lpf0, sizeof(lpf0), cudaMemRangeAttributeLastPrefetchLocation, um, 4096);
  cudaMemAdvise(um, 4096, cudaMemAdviseSetReadMostly, loc0);
  cudaMemAdvise(um, 4096, cudaMemAdviseSetPreferredLocation, loc0);
  cudaMemAdvise(um, 4096, cudaMemAdviseSetAccessedBy, loc0);
  int rm1 = -1, pref1 = -99, acc1 = -99;
  cudaMemRangeGetAttribute(&rm1, sizeof(rm1), cudaMemRangeAttributeReadMostly, um, 4096);
  cudaMemRangeGetAttribute(&pref1, sizeof(pref1), cudaMemRangeAttributePreferredLocation, um, 4096);
  cudaMemRangeGetAttribute(&acc1, sizeof(acc1), cudaMemRangeAttributeAccessedBy, um, 4096);
  const int att_rc = static_cast<int>(cudaStreamAttachMemAsync(nullptr, um, 0, cudaMemAttachGlobal));
  cudaFree(um);

  /* 3. Stream attributes + Stream MemOps + StreamGetDevice/Ctx_v2 */
  cudaStreamAttrValue av{}, av2{};
  const int sg_sp_rc = static_cast<int>(cudaStreamGetAttribute(s1, cudaStreamAttributeSynchronizationPolicy, &av));
  const int sp_def = static_cast<int>(av.syncPolicy);
  av.syncPolicy = cudaSyncPolicyYield;
  const int ss_sp_rc = static_cast<int>(cudaStreamSetAttribute(s1, cudaStreamAttributeSynchronizationPolicy, &av));
  const int sc_at_rc = static_cast<int>(cudaStreamCopyAttributes(s2, s1));
  cudaStreamGetAttribute(s2, cudaStreamAttributeSynchronizationPolicy, &av2);
  CUdevice sdev = -1;
  const int sdev_rc = static_cast<int>(cuStreamGetDevice(s1, &sdev));
  CUcontext sc2 = nullptr; CUgreenCtx sgc2 = nullptr;
  const int sctx2_rc = static_cast<int>(cuStreamGetCtx_v2(s1, &sc2, &sgc2));

  CUdeviceptr mop_buf = 0;
  cuMemAlloc(&mop_buf, 64);
  cuMemsetD32(mop_buf, 0, 16);
  const int wr32_rc = static_cast<int>(cuStreamWriteValue32(s1, mop_buf, 0x12345678u, CU_STREAM_WRITE_VALUE_DEFAULT));
  const int wt32_rc = static_cast<int>(cuStreamWaitValue32(s1, mop_buf, 0x12345678u, CU_STREAM_WAIT_VALUE_EQ));
  const int wr64_rc = static_cast<int>(cuStreamWriteValue64(s1, mop_buf + 8, 0x1122334455667788ull, CU_STREAM_WRITE_VALUE_DEFAULT));
  const int wt64_rc = static_cast<int>(cuStreamWaitValue64(s1, mop_buf + 8, 0x1122334455667700ull, CU_STREAM_WAIT_VALUE_GEQ));
  CUstreamBatchMemOpParams bops[2]{};
  bops[0].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
  bops[0].writeValue.address = mop_buf + 16;
  bops[0].writeValue.value = 0xCAFEBABEu;
  bops[1].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
  bops[1].waitValue.address = mop_buf + 16;
  bops[1].waitValue.value = 0xCAFEBABEu;
  bops[1].waitValue.flags = CU_STREAM_WAIT_VALUE_EQ;
  const int batch_rc = static_cast<int>(cuStreamBatchMemOp(s1, 2, bops, 0));
  cuStreamSynchronize(s1);
  uint32_t m_out[8] = {};
  cuMemcpyDtoH(m_out, mop_buf, sizeof(m_out));
  char memop_sha[65];
  hash_bytes(m_out, sizeof(m_out), memop_sha);
  cuMemFree(mop_buf);
  cudaStreamDestroy(s1);
  cudaStreamDestroy(s2);

  /* 4. Legacy device props, ctx id, L2, proc address, peer */
  int maj = -1, min = -1;
  const int cc_rc = static_cast<int>(cuDeviceComputeCapability(&maj, &min, dev));
  CUdevprop dprop{};
  const int dprop_rc = static_cast<int>(cuDeviceGetProperties(&dprop, dev));
  unsigned long long cid = 0, cid_null = 0;
  const int cid_rc = static_cast<int>(cuCtxGetId(pctx, &cid));
  const int cid_null_rc = static_cast<int>(cuCtxGetId(nullptr, &cid_null));
  const int l2_cu = static_cast<int>(cuCtxResetPersistingL2Cache());
  const int l2_rt = static_cast<int>(cudaCtxResetPersistingL2Cache());

  void *pfn1 = nullptr, *pfn2 = reinterpret_cast<void*>(1), *pfn3 = reinterpret_cast<void*>(1);
  CUdriverProcAddressQueryResult q1 = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND, q2 = CU_GET_PROC_ADDRESS_SUCCESS, q3 = CU_GET_PROC_ADDRESS_SUCCESS;
  const int gpa1 = static_cast<int>(cuGetProcAddress("cuMemAlloc", &pfn1, 12000, CU_GET_PROC_ADDRESS_DEFAULT, &q1));
  const int gpa2 = static_cast<int>(cuGetProcAddress("cuDoesNotExistXYZ", &pfn2, 12000, CU_GET_PROC_ADDRESS_DEFAULT, &q2));
  const int gpa3 = static_cast<int>(cuGetProcAddress("cuMemAllocAsync", &pfn3, 2000, CU_GET_PROC_ADDRESS_DEFAULT, &q3));

  void *rfn1 = nullptr, *rfn2 = reinterpret_cast<void*>(1);
  cudaDriverEntryPointQueryResult rq1 = cudaDriverEntryPointSymbolNotFound, rq2 = cudaDriverEntryPointSuccess;
  const int ep1 = static_cast<int>(cudaGetDriverEntryPointByVersion("cuMemAlloc", &rfn1, 12000, cudaEnableDefault, &rq1));
  const int ep2 = static_cast<int>(cudaGetDriverEntryPointByVersion("cuDoesNotExistXYZ", &rfn2, 12000, cudaEnableDefault, &rq2));

  int pv = -99;
  const int p2p_00 = static_cast<int>(cudaDeviceGetP2PAttribute(&pv, cudaDevP2PAttrAccessSupported, 0, 0));
  const int p2p_01 = static_cast<int>(cudaDeviceGetP2PAttribute(&pv, cudaDevP2PAttrAccessSupported, 0, 1));
  const int en0 = static_cast<int>(cudaDeviceEnablePeerAccess(0, 0));
  const int en1 = static_cast<int>(cudaDeviceEnablePeerAccess(1, 0));
  const int dis0 = static_cast<int>(cudaDeviceDisablePeerAccess(0));
  const int cu_en_self = static_cast<int>(cuCtxEnablePeerAccess(pctx, 0));
  const int cu_dis_self = static_cast<int>(cuCtxDisablePeerAccess(pctx));

  printf("{\n");
  printf("  \"digests\": {\n");
  printf("    \"vmm_aliased_pool_sym_kernel\": \"%s\",\n", vmm_kernel_sha);
  printf("    \"symbol_roundtrip\": \"%s\",\n", sym_sha);
  printf("    \"stream_memop_buffer\": \"%s\"\n", memop_sha);
  printf("  },\n");
  printf("  \"mempool_vmm\": {\n");
  printf("    \"dp\": %d, \"dp_bad\": %d, \"gp\": %d, \"same_def\": %d, \"ldp\": %d, \"ldp_same\": %d,\n",
         dp_rc, dp_bad_rc, gp_rc, dpool == cpool, ldp_rc, lpool == dpool);
  printf("    \"reuse\": [%d, %d, %d], \"thresh\": %llu, \"des_def\": %d, \"gacc\": %d, \"acc0\": %d,\n",
         r1, r2, r3, static_cast<unsigned long long>(thresh), des_def_rc, gacc_rc, static_cast<int>(acc0));
  printf("    \"pcr\": %d, \"pmal\": %d, \"np_used_ok\": %d, \"hi_nz\": %d, \"hi_z\": %d, \"trim\": %d, \"pdes\": %d,\n",
         pcr_rc, pmal_rc, np_used >= N * sizeof(uint32_t), hi_nz_rc, hi_z_rc, trim_rc, pdes_rc);
  printf("    \"gmin\": [%d, %zu], \"grec\": [%d, %zu], \"vcr_bad\": %d, \"vcr\": %d, \"vres\": %d,\n",
         gmin_rc, gmin, grec_rc, grec, vcr_bad_rc, vcr_rc, vres_rc);
  printf("    \"vmap\": [%d, %d], \"fl\": [%llu, %llu], \"vsacc\": %d, \"vprop\": [%d, %d],\n",
         vmap0_rc, vmap1_rc, fl0, fl1, vsacc_rc, static_cast<int>(vprop_out.type), vprop_out.location.id);
  printf("    \"vret\": [%d, %d], \"vunmap\": [%d, %d], \"vrel\": %d, \"vfree\": %d, \"launch\": %d\n",
         vret_rc, vh_ret == vh, vunmap0_rc, vunmap1_rc, vrel_rc, vfree_rc, launch_rc);
  printf("  },\n");
  printf("  \"ext_states\": {\n");
  printf("    \"sym\": [%d, %d, %zu, %d, %d, %d],\n", sa_rc, ss_rc, sym_sz, s2d_rc, d2s_rc, sym_addr != nullptr);
  printf("    \"range0\": [%d, %d, %d, %d], \"range1\": [%d, %d, %d], \"attach\": %d,\n",
         rm0, pref0, acc_by0, lpf0, rm1, pref1, acc1, att_rc);
  printf("    \"stream_attr\": [%d, %d, %d, %d, %d], \"sdev\": [%d, %d], \"sctx2\": [%d, %d, %d],\n",
         sg_sp_rc, sp_def, ss_sp_rc, sc_at_rc, static_cast<int>(av2.syncPolicy), sdev_rc, static_cast<int>(sdev), sctx2_rc, sc2 == pctx, sgc2 == nullptr);
  printf("    \"memops\": [%d, %d, %d, %d, %d],\n", wr32_rc, wt32_rc, wr64_rc, wt64_rc, batch_rc);
  printf("    \"ctx_dev\": [%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d],\n",
         cc_rc, maj, min, dprop_rc, dprop.maxThreadsPerBlock, dprop.SIMDWidth, dprop.clockRate,
         cid_rc, cid_null_rc, cid != 0 && cid == cid_null, l2_cu == 0 && l2_rt == 0);
  printf("    \"proc_addr\": [[%d,%d,%d],[%d,%d,%d],[%d,%d,%d],[%d,%d,%d],[%d,%d,%d]],\n",
         gpa1, static_cast<int>(q1), pfn1 != nullptr,
         gpa2, static_cast<int>(q2), pfn2 == nullptr,
         gpa3, static_cast<int>(q3), pfn3 == nullptr,
         ep1, static_cast<int>(rq1), rfn1 != nullptr,
         ep2, static_cast<int>(rq2), rfn2 == nullptr);
  printf("    \"peer\": [%d, %d, %d, %d, %d, %d, %d]\n",
         p2p_00, p2p_01, en0, en1, dis0, cu_en_self, cu_dis_self);
  printf("  }\n");
  printf("}\n");
  return 0;
}
