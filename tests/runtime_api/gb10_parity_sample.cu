/* gb10_parity_sample.cu — unchanged CUDA host + kernel program compiled verbatim with both:
 *   1) nvcc -arch=sm_121a (NVIDIA GB10 hardware)
 *   2) g++ -x c++ -include launch_ex.h -include cuda_builtins.h (CPU emulator, libcuda_emulator_sim)
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Emits deterministic JSON containing SHA-256 digests of all kernel and memory-operation output
 * buffers, all GB10 CUdevice_attribute values, all Runtime/Driver error strings, and all probed
 * API return codes and error states.
 */
#include <cuda.h>
#include <cuda_runtime.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Minimal self-contained SHA-256 (FIPS 180-4) ------------------------------------------ */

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
  s->buflen = 0;
  s->total = 0;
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
    s->buflen += take;
    p += take;
    n -= take;
    if (s->buflen == 64u) {
      sha256_block(s, s->buf);
      s->buflen = 0;
    }
  }
}

static void sha256_update_str(Sha256* s, const char* str) {
  if (!str) {
    const uint8_t zero = 0xffu;
    sha256_update(s, &zero, 1);
    return;
  }
  sha256_update(s, str, strlen(str) + 1u);
}

static void sha256_update_i32(Sha256* s, int32_t v) {
  uint8_t b[4] = {uint8_t(v & 0xff), uint8_t((v >> 8) & 0xff), uint8_t((v >> 16) & 0xff), uint8_t((v >> 24) & 0xff)};
  sha256_update(s, b, 4);
}

static void sha256_hex(Sha256* s, char out[65]) {
  const uint64_t bits = s->total * 8ull;
  uint8_t pad = 0x80u;
  sha256_update(s, &pad, 1);
  uint8_t zero = 0u;
  while (s->buflen != 56u) sha256_update(s, &zero, 1);
  uint8_t lenb[8];
  for (int i = 0; i < 8; ++i) lenb[i] = uint8_t((bits >> (56 - 8 * i)) & 0xffu);
  sha256_update(s, lenb, 8);
  static const char hex[] = "0123456789abcdef";
  for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) {
      out[i * 8 + j] = hex[(s->h[i] >> (28 - 4 * j)) & 0xfu];
    }
  }
  out[64] = '\0';
}

static void hash_bytes(const void* data, size_t n, char out[65]) {
  Sha256 s;
  sha256_init(&s);
  sha256_update(&s, data, n);
  sha256_hex(&s, out);
}

/* ---- Unchanged CUDA Kernels --------------------------------------------------------------- */

__global__ void k_fma_mix(const uint32_t* ax, const uint32_t* bx, const uint32_t* cx, uint32_t* out, uint32_t n) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float a = __uint_as_float(ax[i]);
  const float b = __uint_as_float(bx[i]);
  const float c = __uint_as_float(cx[i]);
  const float r = __fmaf_rn(a, b, c);
  out[i] = __float_as_uint(r);
}

__global__ void k_pitched_xor(uint8_t* base, size_t pitch, uint32_t width, uint32_t height, uint8_t salt) {
  const uint32_t row = blockIdx.x;
  if (row >= height) return;
  uint8_t* p = base + size_t(row) * pitch;
  for (uint32_t col = threadIdx.x; col < width; col += blockDim.x) {
    p[col] = uint8_t((uint32_t(p[col]) ^ uint32_t(salt) ^ ((row * 31u + col * 17u) & 0xffu)) & 0xffu);
  }
}

__global__ void k_driver_managed_combine(const uint32_t* drv_in, uint32_t* managed_io, uint32_t n) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint32_t x = drv_in[i];
  const uint32_t y = managed_io[i];
  managed_io[i] = (x ^ (y * 2654435761u)) + (i * 0x9e3779b9u);
}

/* ---- Host Callbacks ----------------------------------------------------------------------- */

struct HostCbData {
  int calls;
  int reent_rt_devcnt;
  int reent_rt_sync;
  int reent_cu_devcnt;
  int stream_cb_status;
};

static void CUDART_CB host_fn_cb(void* userData) {
  HostCbData* d = static_cast<HostCbData*>(userData);
  d->calls++;
  int cnt = -1;
  d->reent_rt_devcnt = static_cast<int>(cudaGetDeviceCount(&cnt));
  d->reent_rt_sync = static_cast<int>(cudaDeviceSynchronize());
  d->reent_cu_devcnt = static_cast<int>(cuDeviceGetCount(&cnt));
}

static void CUDART_CB stream_cb(cudaStream_t, cudaError_t status, void* userData) {
  HostCbData* d = static_cast<HostCbData*>(userData);
  d->calls++;
  d->stream_cb_status = static_cast<int>(status);
}

/* ---- Tables of CUDA 13.5 Error Codes & Device Attributes ---------------------------------- */

static const int kRtErrorCodes[] = {
  0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
  31, 32, 34, 35, 36, 37, 43, 44, 45, 46, 49, 52, 53, 65, 66, 67, 68, 69, 98, 100, 101, 102, 103,
  127, 200, 201, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220,
  221, 222, 223, 224, 225, 226, 227, 301, 302, 303, 304, 400, 401, 402, 500, 600, 700, 701, 702,
  703, 704, 705, 708, 709, 710, 711, 712, 713, 714, 715, 716, 717, 718, 719, 720, 721, 800, 801,
  802, 803, 804, 805, 806, 807, 808, 809, 810, 811, 812, 900, 901, 902, 903, 904, 905, 906, 907,
  908, 909, 910, 911, 912, 913, 914, 915, 917, 918, 919, 999, 10000, 77777
};

static const int kCuErrorCodes[] = {
  0, 1, 2, 3, 4, 5, 6, 7, 8, 34, 36, 46, 47, 100, 101, 102, 200, 201, 202, 205, 206, 207, 208,
  209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227,
  300, 301, 302, 303, 304, 400, 401, 402, 500, 600, 700, 701, 702, 703, 704, 705, 708, 709, 710,
  711, 712, 713, 714, 715, 716, 717, 718, 719, 720, 721, 800, 801, 802, 803, 804, 805, 806, 807,
  808, 809, 810, 811, 812, 900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913,
  914, 915, 916, 917, 918, 919, 999, 77777
};

int main(void) {
  /* 1. Driver pre-init checks (MUST run before any runtime or cuInit call!) */
  int pre_cnt = -1;
  const int cu_before_init = static_cast<int>(cuDeviceGetCount(&pre_cnt));
  const int cu_init_1 = static_cast<int>(cuInit(1));
  const int cu_init_0 = static_cast<int>(cuInit(0));

  int drv_ver_cu = 0, drv_ver_rt = 0, rt_ver = 0;
  const int cu_drv_ver_rc = static_cast<int>(cuDriverGetVersion(&drv_ver_cu));
  const int rt_drv_ver_rc = static_cast<int>(cudaDriverGetVersion(&drv_ver_rt));
  const int rt_ver_rc = static_cast<int>(cudaRuntimeGetVersion(&rt_ver));

  int dev_cnt_cu = 0, dev_cnt_rt = 0, cur_dev = -1;
  CUdevice cu_dev = -1;
  const int cu_cnt_rc = static_cast<int>(cuDeviceGetCount(&dev_cnt_cu));
  const int cu_dev_rc = static_cast<int>(cuDeviceGet(&cu_dev, 0));
  const int cu_dev_bad = static_cast<int>(cuDeviceGet(&cu_dev, 1));
  const int rt_cnt_rc = static_cast<int>(cudaGetDeviceCount(&dev_cnt_rt));
  const int rt_set_0 = static_cast<int>(cudaSetDevice(0));
  const int rt_set_bad = static_cast<int>(cudaSetDevice(1));
  const int rt_get_dev = static_cast<int>(cudaGetDevice(&cur_dev));

  char dev_name[128] = {};
  size_t total_mem = 0;
  char pci_cu[64] = {}, pci_rt[64] = {};
  CUdevice pci_dev_cu = -1;
  int pci_dev_rt = -1;
  const int name_rc = static_cast<int>(cuDeviceGetName(dev_name, sizeof(dev_name), cu_dev));
  const int tmem_rc = static_cast<int>(cuDeviceTotalMem(&total_mem, cu_dev));
  const int pci_cu_rc = static_cast<int>(cuDeviceGetPCIBusId(pci_cu, sizeof(pci_cu), cu_dev));
  const int pci_rt_rc = static_cast<int>(cudaDeviceGetPCIBusId(pci_rt, sizeof(pci_rt), 0));
  const int by_pci_cu_rc = static_cast<int>(cuDeviceGetByPCIBusId(&pci_dev_cu, pci_cu));
  const int by_pci_rt_rc = static_cast<int>(cudaDeviceGetByPCIBusId(&pci_dev_rt, pci_rt));

  /* 2. Digest all CUdevice_attribute values (codes 0..162) */
  Sha256 attr_hash;
  sha256_init(&attr_hash);
  for (int code = 0; code <= 162; ++code) {
    int val = -777777;
    const CUresult rc = cuDeviceGetAttribute(&val, static_cast<CUdevice_attribute>(code), cu_dev);
    sha256_update_i32(&attr_hash, code);
    sha256_update_i32(&attr_hash, static_cast<int32_t>(rc));
    sha256_update_i32(&attr_hash, rc == CUDA_SUCCESS ? val : 0);
  }
  char attr_sha[65];
  sha256_hex(&attr_hash, attr_sha);

  /* 3. Digest all Runtime and Driver error names & descriptions */
  Sha256 rt_err_hash, cu_err_hash;
  sha256_init(&rt_err_hash);
  for (size_t i = 0; i < sizeof(kRtErrorCodes) / sizeof(kRtErrorCodes[0]); ++i) {
    const cudaError_t e = static_cast<cudaError_t>(kRtErrorCodes[i]);
    sha256_update_i32(&rt_err_hash, kRtErrorCodes[i]);
    sha256_update_str(&rt_err_hash, cudaGetErrorName(e));
    sha256_update_str(&rt_err_hash, cudaGetErrorString(e));
  }
  char rt_err_sha[65];
  sha256_hex(&rt_err_hash, rt_err_sha);

  sha256_init(&cu_err_hash);
  for (size_t i = 0; i < sizeof(kCuErrorCodes) / sizeof(kCuErrorCodes[0]); ++i) {
    const CUresult e = static_cast<CUresult>(kCuErrorCodes[i]);
    const char* n = nullptr;
    const char* s = nullptr;
    const CUresult rn = cuGetErrorName(e, &n);
    const CUresult rs = cuGetErrorString(e, &s);
    sha256_update_i32(&cu_err_hash, kCuErrorCodes[i]);
    sha256_update_i32(&cu_err_hash, static_cast<int32_t>(rn));
    sha256_update_str(&cu_err_hash, rn == CUDA_SUCCESS ? n : nullptr);
    sha256_update_i32(&cu_err_hash, static_cast<int32_t>(rs));
    sha256_update_str(&cu_err_hash, rs == CUDA_SUCCESS ? s : nullptr);
  }
  char cu_err_sha[65];
  sha256_hex(&cu_err_hash, cu_err_sha);

  /* 4. Runtime defaults, limits, flags, peer, versions */
  int least_prio = 99, greatest_prio = 99;
  unsigned int dev_flags = 999;
  enum cudaFuncCache cache_cfg = cudaFuncCachePreferEqual;
  enum cudaSharedMemConfig smem_cfg = cudaSharedMemBankSizeEightByte;
  int can_peer_00 = -1, can_peer_01_rc = -1;
  cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
  cudaGetDeviceFlags(&dev_flags);
  cudaDeviceGetCacheConfig(&cache_cfg);
  cudaDeviceGetSharedMemConfig(&smem_cfg);
  cudaDeviceCanAccessPeer(&can_peer_00, 0, 0);
  can_peer_01_rc = static_cast<int>(cudaDeviceCanAccessPeer(&can_peer_00, 0, 1));

  size_t lim_vals[7] = {};
  int lim_rcs[7] = {};
  for (int i = 0; i < 7; ++i) {
    lim_rcs[i] = static_cast<int>(cudaDeviceGetLimit(&lim_vals[i], static_cast<enum cudaLimit>(i)));
  }

  unsigned int pctx_flags = 999;
  int pctx_active = -1;
  cuDevicePrimaryCtxGetState(cu_dev, &pctx_flags, &pctx_active);

  CUcontext cur_ctx = nullptr;
  unsigned int ctx_api_ver = 0;
  cuCtxGetCurrent(&cur_ctx);
  cuCtxGetApiVersion(cur_ctx, &ctx_api_ver);

  /* 5. Kernel 1: FMA bit-exactness with special values (subnormals, signed zeros, +/-Inf, NaN, normal) */
  static const uint32_t kSpecial[16] = {
    0x00000000u, /* +0.0f */
    0x80000000u, /* -0.0f */
    0x00000001u, /* min +subnormal */
    0x80000001u, /* min -subnormal */
    0x007fffffu, /* max +subnormal */
    0x3f800000u, /* 1.0f */
    0xbf800000u, /* -1.0f */
    0x3f800001u, /* 1 + eps */
    0x3eaaaaabu, /* 1/3 */
    0x40490fdbu, /* pi */
    0x7f7fffffu, /* FLT_MAX */
    0xff7fffffu, /* -FLT_MAX */
    0x7f800000u, /* +Inf */
    0xff800000u, /* -Inf */
    0x7fc00000u, /* canonical qNaN */
    0xbf000000u  /* -0.5f */
  };
  const uint32_t N = 256u;
  uint32_t h_a[N], h_b[N], h_c[N], h_out[N];
  for (uint32_t i = 0; i < N; ++i) {
    h_a[i] = kSpecial[i & 15u];
    h_b[i] = kSpecial[(i >> 4) & 15u];
    h_c[i] = kSpecial[(i * 7u + 3u) & 15u];
    h_out[i] = 0xdeadbeefu;
  }

  uint32_t *d_a = nullptr, *d_b = nullptr, *d_c = nullptr, *d_out = nullptr;
  cudaMalloc(&d_a, N * sizeof(uint32_t));
  cudaMalloc(&d_b, N * sizeof(uint32_t));
  cudaMalloc(&d_c, N * sizeof(uint32_t));
  cudaMalloc(&d_out, N * sizeof(uint32_t));

  cudaStream_t s1 = nullptr, s2 = nullptr;
  cudaStreamCreateWithPriority(&s1, cudaStreamNonBlocking, -999);
  cudaStreamCreate(&s2);
  int s1_prio = 999, s1_dev = -1;
  unsigned int s1_flags = 999, s0_flags = 999;
  int s0_prio = 999;
  unsigned long long s1_id = 0, s2_id = 0, s0_id = 0;
  cudaStreamGetPriority(s1, &s1_prio);
  cudaStreamGetFlags(s1, &s1_flags);
  cudaStreamGetDevice(s1, &s1_dev);
  cudaStreamGetId(s1, &s1_id);
  cudaStreamGetId(s2, &s2_id);
  cudaStreamGetFlags(nullptr, &s0_flags);
  cudaStreamGetPriority(nullptr, &s0_prio);
  cudaStreamGetId(nullptr, &s0_id);

  cudaMemsetAsync(d_out, 0x1AB, N * sizeof(uint32_t), s1); /* byte truncation: 0xAB */
  cudaMemcpyAsync(d_a, h_a, N * sizeof(uint32_t), cudaMemcpyHostToDevice, s1);
  cudaMemcpyAsync(d_b, h_b, N * sizeof(uint32_t), cudaMemcpyHostToDevice, s1);
  cudaMemcpyAsync(d_c, h_c, N * sizeof(uint32_t), cudaMemcpyHostToDevice, s1);

  cudaEvent_t ev_start = nullptr, ev_end = nullptr, ev_notime = nullptr;
  cudaEventCreate(&ev_start);
  cudaEventCreate(&ev_end);
  cudaEventCreateWithFlags(&ev_notime, cudaEventDisableTiming);

  const int eq_unrec = static_cast<int>(cudaEventQuery(ev_start));
  const int es_unrec = static_cast<int>(cudaEventSynchronize(ev_start));
  float elapsed_tmp = -1.0f;
  const int el_unrec = static_cast<int>(cudaEventElapsedTime(&elapsed_tmp, ev_start, ev_end));

  cudaEventRecord(ev_start, s1);
  const cudaLaunchConfig_t cfg1{dim3(N / 32u, 1, 1), dim3(32, 1, 1), 0, s1, nullptr, 0};
  const int launch1_rc = static_cast<int>(cudaLaunchKernelEx(&cfg1, k_fma_mix, d_a, d_b, d_c, d_out, N));
  cudaEventRecord(ev_end, s1);
  cudaEventRecord(ev_notime, s1);

  const int swe_ok = static_cast<int>(cudaStreamWaitEvent(s2, ev_end, 0));
  cudaMemcpyAsync(h_out, d_out, N * sizeof(uint32_t), cudaMemcpyDeviceToHost, s2);
  cudaStreamSynchronize(s2);
  cudaEventSynchronize(ev_end);

  float ms_fwd = -1.0f, ms_rev = 1.0f, ms_same = -1.0f;
  const int el_fwd_rc = static_cast<int>(cudaEventElapsedTime(&ms_fwd, ev_start, ev_end));
  const int el_rev_rc = static_cast<int>(cudaEventElapsedTime(&ms_rev, ev_end, ev_start));
  const int el_same_rc = static_cast<int>(cudaEventElapsedTime(&ms_same, ev_start, ev_start));
  const int el_notime_rc = static_cast<int>(cudaEventElapsedTime(&elapsed_tmp, ev_notime, ev_end));
  const int el_null_ms_rc = static_cast<int>(cudaEventElapsedTime(nullptr, ev_start, ev_end));
  const int el_null_ev_rc = static_cast<int>(cudaEventElapsedTime(&elapsed_tmp, nullptr, ev_end));

  uint32_t ms_fwd_bits = 0, ms_rev_bits = 0, ms_same_bits = 0;
  float neg_fwd = -ms_fwd;
  uint32_t neg_fwd_bits = 0;
  memcpy(&ms_fwd_bits, &ms_fwd, 4);
  memcpy(&ms_rev_bits, &ms_rev, 4);
  memcpy(&neg_fwd_bits, &neg_fwd, 4);
  memcpy(&ms_same_bits, &ms_same, 4);

  char fma_sha[65];
  hash_bytes(h_out, sizeof(h_out), fma_sha);

  /* 6. Kernel 2: 2D pitched allocation + cudaMemcpy2D + cudaMemset2D + pinned host memory */
  const size_t W2 = 77u, H2 = 13u;
  uint8_t* d_2d = nullptr;
  size_t pitch2 = 0;
  cudaMallocPitch(&d_2d, &pitch2, W2, H2);
  uint8_t* h_pin_in = nullptr;
  uint8_t* h_pin_out = nullptr;
  cudaHostAlloc(&h_pin_in, W2 * H2, cudaHostAllocMapped | cudaHostAllocPortable);
  cudaMallocHost(&h_pin_out, W2 * H2);
  for (size_t r = 0; r < H2; ++r) {
    for (size_t c = 0; c < W2; ++c) {
      h_pin_in[r * W2 + c] = uint8_t((r * 19u + c * 7u + 5u) & 0xffu);
      h_pin_out[r * W2 + c] = 0u;
    }
  }
  cudaMemset2D(d_2d, pitch2, 0x55, W2, H2);
  cudaMemcpy2D(d_2d, pitch2, h_pin_in, W2, W2, H2, cudaMemcpyHostToDevice);
  const cudaLaunchConfig_t cfg2{dim3(static_cast<uint32_t>(H2), 1, 1), dim3(32, 1, 1), 0, s1, nullptr, 0};
  const int launch2_rc = static_cast<int>(cudaLaunchKernelEx(&cfg2, k_pitched_xor, d_2d, pitch2, static_cast<uint32_t>(W2), static_cast<uint32_t>(H2), uint8_t(0xa3u)));
  cudaMemcpy2DAsync(h_pin_out, W2, d_2d, pitch2, W2, H2, cudaMemcpyDeviceToHost, s1);
  cudaStreamSynchronize(s1);
  char pitched2d_sha[65];
  hash_bytes(h_pin_out, W2 * H2, pitched2d_sha);

  /* 7. 3D pitched allocation + cudaMemset3D + cudaMemcpy3D */
  const cudaExtent ext3 = make_cudaExtent(29u, 7u, 5u);
  cudaPitchedPtr d_3d = {};
  cudaMalloc3D(&d_3d, ext3);
  cudaMemset3D(d_3d, 0x3cu, ext3);
  uint8_t h_3d_src[29 * 7 * 5];
  uint8_t h_3d_dst[29 * 7 * 5];
  for (size_t i = 0; i < sizeof(h_3d_src); ++i) {
    h_3d_src[i] = uint8_t((i * 13u + 11u) & 0xffu);
    h_3d_dst[i] = 0xeeu;
  }
  cudaMemcpy3DParms p3_h2d = {};
  p3_h2d.srcPtr = make_cudaPitchedPtr(h_3d_src, 29u, 29u, 7u);
  p3_h2d.dstPtr = d_3d;
  p3_h2d.extent = make_cudaExtent(20u, 5u, 4u);
  p3_h2d.srcPos = make_cudaPos(3u, 1u, 1u);
  p3_h2d.dstPos = make_cudaPos(4u, 1u, 0u);
  p3_h2d.kind = cudaMemcpyHostToDevice;
  const int mc3d_h2d_rc = static_cast<int>(cudaMemcpy3D(&p3_h2d));

  cudaMemcpy3DParms p3_d2h = {};
  p3_d2h.srcPtr = d_3d;
  p3_d2h.dstPtr = make_cudaPitchedPtr(h_3d_dst, 29u, 29u, 7u);
  p3_d2h.extent = ext3;
  p3_d2h.kind = cudaMemcpyDeviceToHost;
  const int mc3d_d2h_rc = static_cast<int>(cudaMemcpy3D(&p3_d2h));
  char vol3d_sha[65];
  hash_bytes(h_3d_dst, sizeof(h_3d_dst), vol3d_sha);

  /* 8. Kernel 3: Driver API memory + Managed memory + cuMemsetD8/16/32 + cuMemcpy2D */
  const uint32_t M = 128u;
  CUdeviceptr cu_buf = 0;
  cuMemAlloc(&cu_buf, M * sizeof(uint32_t));
  cuMemsetD32(cu_buf, 0x11223344u, M);
  cuMemsetD16(cu_buf + 16u, 0x5566u, 8u);
  cuMemsetD8(cu_buf + 64u, 0x77u, 12u);

  uint32_t* um_buf = nullptr;
  cudaMallocManaged(&um_buf, M * sizeof(uint32_t), cudaMemAttachGlobal);
  for (uint32_t i = 0; i < M; ++i) um_buf[i] = i * 37u + 13u;

  const cudaLaunchConfig_t cfg3{dim3(M / 32u, 1, 1), dim3(32, 1, 1), 0, nullptr, nullptr, 0};
  const int launch3_rc = static_cast<int>(cudaLaunchKernelEx(
      &cfg3, k_driver_managed_combine, reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(cu_buf)), um_buf, M));
  cudaDeviceSynchronize();
  char drv_um_sha[65];
  hash_bytes(um_buf, M * sizeof(uint32_t), drv_um_sha);

  /* 9. Stream-ordered malloc/free + Driver 2D memset/copy */
  uint32_t* d_async = nullptr;
  const int ma_rc = static_cast<int>(cudaMallocAsync(&d_async, M * sizeof(uint32_t), s1));
  cudaMemcpyAsync(d_async, um_buf, M * sizeof(uint32_t), cudaMemcpyDeviceToDevice, s1);
  uint32_t h_async[M] = {};
  cudaMemcpyAsync(h_async, d_async, M * sizeof(uint32_t), cudaMemcpyDeviceToHost, s1);
  const int fa_rc = static_cast<int>(cudaFreeAsync(d_async, s1));
  cudaStreamSynchronize(s1);
  char async_sha[65];
  hash_bytes(h_async, sizeof(h_async), async_sha);

  /* 10. Pointer attribute queries (Runtime + Driver) */
  cudaPointerAttributes pa_dev{}, pa_off{}, pa_pin{}, pa_um{}, pa_unreg{}, pa_null{};
  const int pa_dev_rc = static_cast<int>(cudaPointerGetAttributes(&pa_dev, d_a));
  const int pa_off_rc = static_cast<int>(cudaPointerGetAttributes(&pa_off, reinterpret_cast<const uint8_t*>(d_a) + 12));
  const int pa_pin_rc = static_cast<int>(cudaPointerGetAttributes(&pa_pin, h_pin_in));
  const int pa_um_rc = static_cast<int>(cudaPointerGetAttributes(&pa_um, um_buf));
  int stack_var = 42;
  const int pa_unreg_rc = static_cast<int>(cudaPointerGetAttributes(&pa_unreg, &stack_var));
  const int pa_null_rc = static_cast<int>(cudaPointerGetAttributes(&pa_null, nullptr));

  unsigned int cu_mt = 99, cu_im = 99;
  int cu_do = -99;
  cuPointerGetAttribute(&cu_mt, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, cu_buf + 8u);
  cuPointerGetAttribute(&cu_do, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, cu_buf + 8u);
  cuPointerGetAttribute(&cu_im, CU_POINTER_ATTRIBUTE_IS_MANAGED, reinterpret_cast<CUdeviceptr>(um_buf));

  CUdeviceptr ar_base = 0;
  size_t ar_size = 0;
  const int ar_ok_rc = static_cast<int>(cuMemGetAddressRange(&ar_base, &ar_size, cu_buf + 20u));
  CUdeviceptr ar_bad_base = 12345u;
  size_t ar_bad_size = 12345u;
  const int ar_bad_rc = static_cast<int>(cuMemGetAddressRange(&ar_bad_base, &ar_bad_size, static_cast<CUdeviceptr>(0x1234u)));

  /* 11. Host callbacks & re-entrancy */
  HostCbData cb1 = {0, -1, -1, -1, -1};
  const int lhf_rc = static_cast<int>(cudaLaunchHostFunc(s1, host_fn_cb, &cb1));
  cudaStreamSynchronize(s1);
  HostCbData cb2 = {0, -1, -1, -1, -1};
  const int sac_bad_rc = static_cast<int>(cudaStreamAddCallback(s1, stream_cb, &cb2, 1));
  const int sac_ok_rc = static_cast<int>(cudaStreamAddCallback(s1, stream_cb, &cb2, 0));
  cudaStreamSynchronize(s1);

  /* 12. Error-code parity checks (allocation, pitch, register, stream/event destruction, driver) */
  void* p0 = reinterpret_cast<void*>(0x1);
  const int malloc0_rc = static_cast<int>(cudaMalloc(&p0, 0));
  const int malloc0_null = (p0 == nullptr);
  const int malloc_null_rc = static_cast<int>(cudaMalloc(nullptr, 16));
  const int free_null_rc = static_cast<int>(cudaFree(nullptr));
  const int free_stack_rc = static_cast<int>(cudaFree(&stack_var));
  const int free_off_rc = static_cast<int>(cudaFree(reinterpret_cast<uint8_t*>(d_a) + 4));
  const int free_host_dev_rc = static_cast<int>(cudaFreeHost(d_a));
  const int mc_bad_kind_rc = static_cast<int>(cudaMemcpy(h_out, d_out, 16, static_cast<enum cudaMemcpyKind>(99)));
  const int mc_2d_pitch_rc = static_cast<int>(cudaMemcpy2D(d_2d, 16, h_pin_in, 16, 32, 2, cudaMemcpyHostToDevice));
  const int ms_2d_pitch_rc = static_cast<int>(cudaMemset2D(d_2d, 16, 0, 32, 2));
  const int s0_destroy_rc = static_cast<int>(cudaStreamDestroy(nullptr));
  const int sleg_destroy_rc = static_cast<int>(cudaStreamDestroy(cudaStreamLegacy));
  const int spt_destroy_rc = static_cast<int>(cudaStreamDestroy(cudaStreamPerThread));
  const int ed_null_rc = static_cast<int>(cudaEventDestroy(nullptr));
  const int swe_null_rc = static_cast<int>(cudaStreamWaitEvent(s1, nullptr, 0));
  const int swe_badf_rc = static_cast<int>(cudaStreamWaitEvent(s1, ev_end, 99));

  alignas(4096) uint8_t reg_buf[4096] = {};
  const int hreg_rc = static_cast<int>(cudaHostRegister(reg_buf, sizeof(reg_buf), cudaHostRegisterDefault));
  const int hreg_dbl_rc = static_cast<int>(cudaHostRegister(reg_buf, sizeof(reg_buf), cudaHostRegisterDefault));
  const int hunreg_rc = static_cast<int>(cudaHostUnregister(reg_buf));
  const int hunreg_dbl_rc = static_cast<int>(cudaHostUnregister(reg_buf));

  CUdeviceptr cu_tmp = 0;
  size_t cu_pitch = 0, cu_pitch_bad = 999u;
  const int cu_alloc0_rc = static_cast<int>(cuMemAlloc(&cu_tmp, 0));
  const int cu_pitch_ok_rc = static_cast<int>(cuMemAllocPitch(&cu_tmp, &cu_pitch, 100u, 4u, 4u));
  if (cu_pitch_ok_rc == 0) cuMemFree(cu_tmp);
  const int cu_pitch_bad_elem_rc = static_cast<int>(cuMemAllocPitch(&cu_tmp, &cu_pitch_bad, 100u, 4u, 3u));
  const int cu_d16_unalign_rc = static_cast<int>(cuMemsetD16(cu_buf + 1u, 0x1234u, 1u));
  const int cu_d32_unalign_rc = static_cast<int>(cuMemsetD32(cu_buf + 2u, 0x12345678u, 1u));

  size_t mem_free = 0, mem_total = 0;
  const int meminfo_rc = static_cast<int>(cudaMemGetInfo(&mem_free, &mem_total));

  /* Clean up */
  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
  cudaFree(d_out);
  cudaFree(d_2d);
  cudaFree(d_3d.ptr);
  cudaFreeHost(h_pin_in);
  cudaFreeHost(h_pin_out);
  cudaFree(um_buf);
  cuMemFree(cu_buf);
  cudaEventDestroy(ev_start);
  cudaEventDestroy(ev_end);
  cudaEventDestroy(ev_notime);
  cudaStreamDestroy(s1);
  cudaStreamDestroy(s2);

  /* Emit deterministic JSON */
  printf("{\n");
  printf("  \"digests\": {\n");
  printf("    \"cu_device_attributes\": \"%s\",\n", attr_sha);
  printf("    \"rt_error_strings\": \"%s\",\n", rt_err_sha);
  printf("    \"cu_error_strings\": \"%s\",\n", cu_err_sha);
  printf("    \"kernel1_fma_mix\": \"%s\",\n", fma_sha);
  printf("    \"kernel2_pitched_2d\": \"%s\",\n", pitched2d_sha);
  printf("    \"vol3d_memcpy_memset\": \"%s\",\n", vol3d_sha);
  printf("    \"kernel3_driver_managed\": \"%s\",\n", drv_um_sha);
  printf("    \"stream_async_pipeline\": \"%s\"\n", async_sha);
  printf("  },\n");
  printf("  \"identity\": {\n");
  printf("    \"cu_before_init\": %d,\n", cu_before_init);
  printf("    \"cu_init_1\": %d,\n", cu_init_1);
  printf("    \"cu_init_0\": %d,\n", cu_init_0);
  printf("    \"cu_drv_ver_rc\": %d,\n", cu_drv_ver_rc);
  printf("    \"drv_ver_cu\": %d,\n", drv_ver_cu);
  printf("    \"rt_drv_ver_rc\": %d,\n", rt_drv_ver_rc);
  printf("    \"drv_ver_rt\": %d,\n", drv_ver_rt);
  printf("    \"rt_ver_rc\": %d,\n", rt_ver_rc);
  printf("    \"rt_ver\": %d,\n", rt_ver);
  printf("    \"cu_cnt_rc\": %d,\n", cu_cnt_rc);
  printf("    \"dev_cnt_cu\": %d,\n", dev_cnt_cu);
  printf("    \"cu_dev_rc\": %d,\n", cu_dev_rc);
  printf("    \"cu_dev_bad\": %d,\n", cu_dev_bad);
  printf("    \"rt_cnt_rc\": %d,\n", rt_cnt_rc);
  printf("    \"dev_cnt_rt\": %d,\n", dev_cnt_rt);
  printf("    \"rt_set_0\": %d,\n", rt_set_0);
  printf("    \"rt_set_bad\": %d,\n", rt_set_bad);
  printf("    \"rt_get_dev\": %d,\n", rt_get_dev);
  printf("    \"cur_dev\": %d,\n", cur_dev);
  printf("    \"name_rc\": %d,\n", name_rc);
  printf("    \"name\": \"%s\",\n", dev_name);
  printf("    \"tmem_rc\": %d,\n", tmem_rc);
  printf("    \"total_mem\": %zu,\n", total_mem);
  printf("    \"pci_cu_rc\": %d,\n", pci_cu_rc);
  printf("    \"pci_cu\": \"%s\",\n", pci_cu);
  printf("    \"pci_rt_rc\": %d,\n", pci_rt_rc);
  printf("    \"pci_rt\": \"%s\",\n", pci_rt);
  printf("    \"by_pci_cu_rc\": %d,\n", by_pci_cu_rc);
  printf("    \"pci_dev_cu\": %d,\n", static_cast<int>(pci_dev_cu));
  printf("    \"by_pci_rt_rc\": %d,\n", by_pci_rt_rc);
  printf("    \"pci_dev_rt\": %d,\n", pci_dev_rt);
  printf("    \"least_prio\": %d,\n", least_prio);
  printf("    \"greatest_prio\": %d,\n", greatest_prio);
  printf("    \"dev_flags\": %u,\n", dev_flags);
  printf("    \"cache_cfg\": %d,\n", static_cast<int>(cache_cfg));
  printf("    \"smem_cfg\": %d,\n", static_cast<int>(smem_cfg));
  printf("    \"can_peer_00\": %d,\n", can_peer_00);
  printf("    \"can_peer_01_rc\": %d,\n", can_peer_01_rc);
  printf("    \"limits\": [[%d,%zu],[%d,%zu],[%d,%zu],[%d,%zu],[%d,%zu],[%d,%zu],[%d,%zu]],\n",
         lim_rcs[0], lim_vals[0], lim_rcs[1], lim_vals[1], lim_rcs[2], lim_vals[2],
         lim_rcs[3], lim_vals[3], lim_rcs[4], lim_vals[4], lim_rcs[5], lim_vals[5],
         lim_rcs[6], lim_vals[6]);
  printf("    \"pctx_flags\": %u,\n", pctx_flags);
  printf("    \"pctx_active\": %d,\n", pctx_active);
  printf("    \"ctx_api_ver\": %u,\n", ctx_api_ver);
  printf("    \"meminfo_rc\": %d,\n", meminfo_rc);
  printf("    \"meminfo_total\": %zu,\n", mem_total);
  printf("    \"meminfo_free_valid\": %d\n", (mem_free > 0u && mem_free <= mem_total) ? 1 : 0);
  printf("  },\n");
  printf("  \"api_states\": {\n");
  printf("    \"launch1_rc\": %d,\n", launch1_rc);
  printf("    \"launch2_rc\": %d,\n", launch2_rc);
  printf("    \"launch3_rc\": %d,\n", launch3_rc);
  printf("    \"s1_prio\": %d,\n", s1_prio);
  printf("    \"s1_flags\": %u,\n", s1_flags);
  printf("    \"s1_dev\": %d,\n", s1_dev);
  printf("    \"s1_id_valid\": %d,\n", (s1_id != 0ull && s2_id != 0ull && s1_id != s2_id) ? 1 : 0);
  printf("    \"s0_flags\": %u,\n", s0_flags);
  printf("    \"s0_prio\": %d,\n", s0_prio);
  printf("    \"s0_id\": %llu,\n", s0_id);
  printf("    \"eq_unrec\": %d,\n", eq_unrec);
  printf("    \"es_unrec\": %d,\n", es_unrec);
  printf("    \"el_unrec\": %d,\n", el_unrec);
  printf("    \"swe_ok\": %d,\n", swe_ok);
  printf("    \"el_fwd_rc\": %d,\n", el_fwd_rc);
  printf("    \"el_rev_rc\": %d,\n", el_rev_rc);
  printf("    \"el_same_rc\": %d,\n", el_same_rc);
  printf("    \"el_fwd_nonneg\": %d,\n", (ms_fwd >= 0.0f) ? 1 : 0);
  printf("    \"el_rev_exact_neg\": %d,\n", (ms_rev_bits == neg_fwd_bits) ? 1 : 0);
  printf("    \"el_same_zero\": %d,\n", (ms_same_bits == 0u) ? 1 : 0);
  printf("    \"el_notime_rc\": %d,\n", el_notime_rc);
  printf("    \"el_null_ms_rc\": %d,\n", el_null_ms_rc);
  printf("    \"el_null_ev_rc\": %d,\n", el_null_ev_rc);
  printf("    \"pitch2\": %zu,\n", pitch2);
  printf("    \"d3d_pitch\": %zu,\n", d_3d.pitch);
  printf("    \"mc3d_h2d_rc\": %d,\n", mc3d_h2d_rc);
  printf("    \"mc3d_d2h_rc\": %d,\n", mc3d_d2h_rc);
  printf("    \"ma_rc\": %d,\n", ma_rc);
  printf("    \"fa_rc\": %d,\n", fa_rc);
  printf("    \"pa_dev\": [%d,%d,%d,%d,%d],\n", pa_dev_rc, static_cast<int>(pa_dev.type), pa_dev.device, pa_dev.devicePointer == d_a, pa_dev.hostPointer != nullptr);
  printf("    \"pa_off\": [%d,%d,%d,%d,%d],\n", pa_off_rc, static_cast<int>(pa_off.type), pa_off.device, pa_off.devicePointer == reinterpret_cast<const uint8_t*>(d_a) + 12, pa_off.hostPointer != nullptr);
  printf("    \"pa_pin\": [%d,%d,%d,%d,%d],\n", pa_pin_rc, static_cast<int>(pa_pin.type), pa_pin.device, pa_pin.devicePointer == h_pin_in, pa_pin.hostPointer == h_pin_in);
  printf("    \"pa_um\": [%d,%d,%d,%d,%d],\n", pa_um_rc, static_cast<int>(pa_um.type), pa_um.device, pa_um.devicePointer == um_buf, pa_um.hostPointer == um_buf);
  printf("    \"pa_unreg\": [%d,%d,%d,%d,%d],\n", pa_unreg_rc, static_cast<int>(pa_unreg.type), pa_unreg.device, pa_unreg.devicePointer == &stack_var, pa_unreg.hostPointer == &stack_var);
  printf("    \"pa_null\": [%d,%d,%d,%d,%d],\n", pa_null_rc, static_cast<int>(pa_null.type), pa_null.device, pa_null.devicePointer != nullptr, pa_null.hostPointer != nullptr);
  printf("    \"cu_ptr_attrs\": [%u,%d,%u],\n", cu_mt, cu_do, cu_im);
  printf("    \"ar_ok\": [%d,%d,%zu],\n", ar_ok_rc, (ar_base == cu_buf) ? 1 : 0, ar_size);
  printf("    \"ar_bad\": [%d,%d,%zu],\n", ar_bad_rc, (ar_bad_base == 0u) ? 1 : 0, ar_bad_size);
  printf("    \"cb1\": [%d,%d,%d,%d,%d],\n", lhf_rc, cb1.calls, cb1.reent_rt_devcnt, cb1.reent_rt_sync, cb1.reent_cu_devcnt);
  printf("    \"cb2\": [%d,%d,%d,%d],\n", sac_bad_rc, sac_ok_rc, cb2.calls, cb2.stream_cb_status);
  printf("    \"malloc0\": [%d,%d],\n", malloc0_rc, malloc0_null);
  printf("    \"malloc_null_rc\": %d,\n", malloc_null_rc);
  printf("    \"free_null_rc\": %d,\n", free_null_rc);
  printf("    \"free_stack_rc\": %d,\n", free_stack_rc);
  printf("    \"free_off_rc\": %d,\n", free_off_rc);
  printf("    \"free_host_dev_rc\": %d,\n", free_host_dev_rc);
  printf("    \"mc_bad_kind_rc\": %d,\n", mc_bad_kind_rc);
  printf("    \"mc_2d_pitch_rc\": %d,\n", mc_2d_pitch_rc);
  printf("    \"ms_2d_pitch_rc\": %d,\n", ms_2d_pitch_rc);
  printf("    \"s0_destroy_rc\": %d,\n", s0_destroy_rc);
  printf("    \"sleg_destroy_rc\": %d,\n", sleg_destroy_rc);
  printf("    \"spt_destroy_rc\": %d,\n", spt_destroy_rc);
  printf("    \"ed_null_rc\": %d,\n", ed_null_rc);
  printf("    \"swe_null_rc\": %d,\n", swe_null_rc);
  printf("    \"swe_badf_rc\": %d,\n", swe_badf_rc);
  printf("    \"hreg\": [%d,%d,%d,%d],\n", hreg_rc, hreg_dbl_rc, hunreg_rc, hunreg_dbl_rc);
  printf("    \"cu_alloc0_rc\": %d,\n", cu_alloc0_rc);
  printf("    \"cu_pitch_ok\": [%d,%zu],\n", cu_pitch_ok_rc, cu_pitch);
  printf("    \"cu_pitch_bad_elem\": [%d,%zu],\n", cu_pitch_bad_elem_rc, cu_pitch_bad);
  printf("    \"cu_d16_unalign_rc\": %d,\n", cu_d16_unalign_rc);
  printf("    \"cu_d32_unalign_rc\": %d\n", cu_d32_unalign_rc);
  printf("  }\n");
  printf("}\n");
  return 0;
}
