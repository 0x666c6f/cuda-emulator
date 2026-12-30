/* Unchanged CUDA host + kernel parity test for PR 7:
 * Complete Lane 6 cuda_runtime.h C++ typed/convenience overloads (cudaEventCreate 2-arg,
 * cudaMallocHost void** 3-arg & T** 3-arg, cudaHostGetDevicePointer<T>,
 * cudaStreamAttachMemAsync<T>, cudaMallocAsync void** 4-arg, cudaUserObjectCreate<T>,
 * cudaGraphInstantiate 5-arg, cudaGraphExecUpdate 4-arg, cudaMemcpyBatchAsync<T,U> 6/8-arg,
 * cudaMemPrefetchBatchAsync<T> 6/8-arg, cudaMemDiscardAndPrefetchBatchAsync<T> 6/8-arg)
 * plus cuLaunchHostFunc / cudaLaunchHostFunc_v2 callback semantics.
 *
 * Compiled unchanged with nvcc -arch=sm_121a on NVIDIA GB10 and with the CPU emulator.
 */
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

struct TrackedObj {
  int* acc;
  int delta;
  ~TrackedObj() { *acc += delta; }
};

struct CbOut {
  int drv_null;
  int drv_valid;
  int rt_v2_in_cb;
};

static void CUDART_CB dummy_fn(void*) {}

static void CUDART_CB cb_check_hostfunc(void* ud) {
  CbOut* o = static_cast<CbOut*>(ud);
  o->drv_null = static_cast<int>(cuLaunchHostFunc(nullptr, nullptr, nullptr));
  o->drv_valid = static_cast<int>(cuLaunchHostFunc(nullptr, dummy_fn, nullptr));
  o->rt_v2_in_cb = static_cast<int>(cudaLaunchHostFunc_v2(nullptr, dummy_fn, nullptr, cudaHostTaskBlocking));
}
}  // namespace

__global__ void cxx_wrapper_mix_kernel(const uint32_t* in_a, const uint32_t* in_b, uint32_t* out, int n) {
  int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) {
    out[i] = (in_a[i] * 1664525u + 1013904223u) ^ (in_b[i] + static_cast<uint32_t>(i * 7));
  }
}

int main() {
  (void)cuInit(0);
  (void)cudaSetDevice(0);
  (void)cudaFree(nullptr);

  cudaStream_t s = nullptr;
  (void)cudaStreamCreate(&s);

  /* 1. 2-arg cudaEventCreate */
  cudaEvent_t ev = nullptr;
  int ev_2arg = static_cast<int>(cudaEventCreate(&ev, cudaEventDisableTiming));
  int ev_rec = static_cast<int>(cudaEventRecord(ev, s));
  int ev_sync = static_cast<int>(cudaEventSynchronize(ev));
  (void)cudaEventDestroy(ev);

  /* 2. cudaMallocHost(void**, sz, flags), cudaHostGetDevicePointer<T>, cudaMallocHost(T**, sz, flags) */
  constexpr int N = 256;
  constexpr size_t BYTES = N * sizeof(uint32_t);
  void* vp_host = nullptr;
  int mh_void3 = static_cast<int>(cudaMallocHost(&vp_host, BYTES, cudaHostAllocMapped));
  uint32_t* dev_mapped = nullptr;
  int hgdp_t = static_cast<int>(cudaHostGetDevicePointer(&dev_mapped, vp_host, 0));
  int hgdp_nonnull = (dev_mapped != nullptr) ? 1 : 0;

  uint32_t* h_in_b = nullptr;
  int mh_t3 = static_cast<int>(cudaMallocHost(&h_in_b, BYTES, cudaHostAllocDefault));
  uint32_t* h_in_a = static_cast<uint32_t*>(vp_host);
  for (int i = 0; i < N; ++i) {
    h_in_a[i] = 0x13579BDFu ^ static_cast<uint32_t>(i * 31);
    h_in_b[i] = 0x2468ACE0u + static_cast<uint32_t>(i * 19);
  }

  /* 3. cudaMallocAsync(void**, sz, pool, s) + cudaMallocManaged<T> + cudaStreamAttachMemAsync<T> */
  cudaMemPool_t pool = nullptr;
  (void)cudaDeviceGetDefaultMemPool(&pool, 0);
  void* vp_pool = nullptr;
  int ma_void4 = static_cast<int>(cudaMallocAsync(&vp_pool, BYTES, pool, s));
  uint32_t* d_in_b = static_cast<uint32_t*>(vp_pool);

  uint32_t* d_out = nullptr;
  int mm_t = static_cast<int>(cudaMallocManaged(&d_out, BYTES, cudaMemAttachGlobal));
  int attach_t = static_cast<int>(cudaStreamAttachMemAsync(s, d_out, 0, cudaMemAttachGlobal));

  /* 4. Typed 6-arg & 8-arg cudaMemcpyBatchAsync<T,U>, cudaMemPrefetchBatchAsync<T>, cudaMemDiscardAndPrefetchBatchAsync<T> */
  uint32_t* d_in_a = nullptr;
  (void)cudaMalloc(&d_in_a, BYTES);
  cudaMemcpyAttributes attr;
  memset(&attr, 0, sizeof(attr));
  attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;

  uint32_t* dsts1[2] = {d_in_a, d_in_b};
  uint32_t* srcs1[2] = {h_in_a, h_in_b};
  size_t sizes2[2] = {BYTES, BYTES};
  int batch_6arg = static_cast<int>(cudaMemcpyBatchAsync(dsts1, srcs1, sizes2, 2, attr, s));

  cudaMemLocation loc;
  memset(&loc, 0, sizeof(loc));
  loc.type = cudaMemLocationTypeDevice;
  loc.id = 0;
  uint32_t* man_arr[1] = {d_out};
  size_t sz1[1] = {BYTES};
  size_t idx0[1] = {0};
  int pref_6arg = static_cast<int>(cudaMemPrefetchBatchAsync(man_arr, sz1, 1, loc, 0, s));
  int pref_8arg = static_cast<int>(cudaMemPrefetchBatchAsync(man_arr, sz1, 1, &loc, idx0, 1, 0, s));
  int dp_6arg = static_cast<int>(cudaMemDiscardAndPrefetchBatchAsync(man_arr, sz1, 1, loc, 0, s));
  int dp_8arg = static_cast<int>(cudaMemDiscardAndPrefetchBatchAsync(man_arr, sz1, 1, &loc, idx0, 1, 0, s));

  /* Launch real kernel via cudaLaunchKernelEx (unchanged on GB10 & CPU) */
  const cudaLaunchConfig_t cfg{dim3(4, 1, 1), dim3(64, 1, 1), 0, s, nullptr, 0};
  cudaLaunchKernelEx(&cfg, cxx_wrapper_mix_kernel, d_in_a, d_in_b, d_out, N);

  uint32_t h_out[N];
  memset(h_out, 0, sizeof(h_out));
  uint32_t* hdsts[1] = {h_out};
  uint32_t* dsrcs[1] = {d_out};
  int batch_8arg = static_cast<int>(cudaMemcpyBatchAsync(hdsts, dsrcs, sz1, 1, &attr, idx0, 1, s));
  (void)cudaStreamSynchronize(s);

  char dig[65] = {0};
  Sha256 sha;
  sha.init();
  sha.update(h_out, BYTES);
  sha.hex(dig);

  /* 5. cudaUserObjectCreate<T> (both unsigned int and cudaUserObjectFlags overloads) */
  int dtor_sum = 0;
  cudaUserObject_t uo1 = nullptr, uo2 = nullptr;
  int uo_uint = static_cast<int>(
      cudaUserObjectCreate(&uo1, new TrackedObj{&dtor_sum, 13}, 1, static_cast<unsigned int>(cudaUserObjectNoDestructorSync)));
  int uo_enum = static_cast<int>(
      cudaUserObjectCreate(&uo2, new TrackedObj{&dtor_sum, 29}, 1, cudaUserObjectNoDestructorSync));
  int dtor_before = dtor_sum;
  (void)cudaUserObjectRelease(uo1, 1);
  (void)cudaUserObjectRelease(uo2, 1);
  int dtor_after = dtor_sum;

  /* 6. 5-arg cudaGraphInstantiate & 4-arg cudaGraphExecUpdate */
  cudaGraph_t g1 = nullptr, g2 = nullptr;
  (void)cudaGraphCreate(&g1, 0);
  cudaGraphNode_t n1 = nullptr;
  (void)cudaGraphAddEmptyNode(&n1, g1, nullptr, 0);
  cudaGraphExec_t exec = nullptr;
  cudaGraphNode_t err_node = reinterpret_cast<cudaGraphNode_t>(0x1234);
  char logbuf[32] = "KEEP";
  int g_inst_5arg = static_cast<int>(cudaGraphInstantiate(&exec, g1, &err_node, logbuf, sizeof(logbuf)));
  int g_err_kept = (err_node == reinterpret_cast<cudaGraphNode_t>(0x1234)) ? 1 : 0;
  int g_log_kept = (strcmp(logbuf, "KEEP") == 0) ? 1 : 0;

  cudaGraphExecUpdateResult upd_res1 = cudaGraphExecUpdateError;
  cudaGraphNode_t upd_err1 = nullptr;
  int g_upd_ok = static_cast<int>(cudaGraphExecUpdate(exec, g1, &upd_err1, &upd_res1));

  (void)cudaGraphCreate(&g2, 0);
  cudaGraphNode_t n2a = nullptr, n2b = nullptr;
  (void)cudaGraphAddEmptyNode(&n2a, g2, nullptr, 0);
  (void)cudaGraphAddEmptyNode(&n2b, g2, &n2a, 1);
  cudaGraphExecUpdateResult upd_res2 = cudaGraphExecUpdateSuccess;
  cudaGraphNode_t upd_err2 = nullptr;
  int g_upd_topo = static_cast<int>(cudaGraphExecUpdate(exec, g2, &upd_err2, &upd_res2));

  (void)cudaGraphExecDestroy(exec);
  (void)cudaGraphDestroy(g1);
  (void)cudaGraphDestroy(g2);

  /* 7. Callback & enum checks */
  CbOut cb{-1, -1, -1};
  (void)cudaLaunchHostFunc(s, cb_check_hostfunc, &cb);
  (void)cudaStreamSynchronize(s);

  (void)cudaFreeAsync(vp_pool, s);
  (void)cudaStreamSynchronize(s);
  (void)cudaFree(d_in_a);
  (void)cudaFree(d_out);
  (void)cudaFreeHost(vp_host);
  (void)cudaFreeHost(h_in_b);
  (void)cudaStreamDestroy(s);

  printf("{\n");
  printf("  \"digests\": {\n");
  printf("    \"kernel_batch_out\": \"%s\"\n", dig);
  printf("  },\n");
  printf("  \"cxx_wrappers\": {\n");
  printf("    \"event_2arg\": [%d,%d,%d],\n", ev_2arg, ev_rec, ev_sync);
  printf("    \"host_alloc_and_pool\": [%d,%d,%d,%d,%d,%d,%d],\n",
         mh_void3, hgdp_t, hgdp_nonnull, mh_t3, ma_void4, mm_t, attach_t);
  printf("    \"batch_ops\": [%d,%d,%d,%d,%d,%d],\n",
         batch_6arg, batch_8arg, pref_6arg, pref_8arg, dp_6arg, dp_8arg);
  printf("    \"user_object_dtor\": [%d,%d,%d,%d],\n", uo_uint, uo_enum, dtor_before, dtor_after);
  printf("    \"graph_compat\": [%d,%d,%d,%d,%d,%d,%d],\n",
         g_inst_5arg, g_err_kept, g_log_kept, g_upd_ok, static_cast<int>(upd_res1), g_upd_topo, static_cast<int>(upd_res2));
  printf("    \"hostfunc_cb_and_enums\": [%d,%d,%d,%d,%d]\n",
         cb.drv_null, cb.drv_valid, cb.rt_v2_in_cb,
         static_cast<int>(CU_HOST_TASK_BLOCKING), static_cast<int>(CU_HOST_TASK_SPINWAIT));
  printf("  }\n");
  printf("}\n");
  return 0;
}
