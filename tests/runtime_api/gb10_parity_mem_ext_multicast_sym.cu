#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static __device__ uint32_t g_async_sym[32];

namespace {
uint64_t fnv1a_64(const void* data, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < n; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ull;
  }
  return h;
}
}  // namespace

int main() {
  CUdevice dev = 0;
  CUcontext ctx = nullptr;
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&dev, 0) != CUDA_SUCCESS ||
      cuCtxCreate(&ctx, nullptr, 0, dev) != CUDA_SUCCESS) {
    return 1;
  }
  cudaStream_t rst = nullptr;
  if (cudaStreamCreate(&rst) != cudaSuccess) return 2;
  CUstream st = reinterpret_cast<CUstream>(rst);

  // 1. Runtime Async Symbol Copies (cudaMemcpyToSymbolAsync / cudaMemcpyFromSymbolAsync)
  uint32_t h_in[32], h_patch[8], h_out[32] = {};
  for (uint32_t i = 0; i < 32; ++i) h_in[i] = 0x517cc1b7u ^ (i * 0x04030201u);
  for (uint32_t i = 0; i < 8; ++i) h_patch[i] = 0xa5a50000u | (i + 1u);
  const int r_s2d = int(cudaMemcpyToSymbolAsync(g_async_sym, h_in, sizeof(h_in), 0, cudaMemcpyHostToDevice, rst));
  const int r_s2d_off = int(cudaMemcpyToSymbolAsync(g_async_sym, h_patch, sizeof(h_patch), 8 * sizeof(uint32_t),
                                                    cudaMemcpyHostToDevice, rst));
  const int r_d2s = int(cudaMemcpyFromSymbolAsync(h_out, g_async_sym, sizeof(h_out), 0, cudaMemcpyDeviceToHost, rst));
  (void)cudaStreamSynchronize(rst);
  const int r_s2d_oob = int(cudaMemcpyToSymbolAsync(g_async_sym, h_patch, sizeof(h_patch), 30 * sizeof(uint32_t),
                                                    cudaMemcpyHostToDevice, rst));
  const uint64_t hash_sym = fnv1a_64(h_out, sizeof(h_out));
  std::printf("sym_async r=%d,%d,%d oob=%d hash=%016llx\n",
              r_s2d, r_s2d_off, r_d2s, r_s2d_oob, static_cast<unsigned long long>(hash_sym));

  // 2. Driver External Memory & External Semaphores
  CUexternalMemory cu_em = nullptr;
  CUDA_EXTERNAL_MEMORY_HANDLE_DESC cu_emd{};
  cu_emd.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
  cu_emd.handle.fd = -1;
  cu_emd.size = 4096;
  const int r_cu_em_null = int(cuImportExternalMemory(nullptr, &cu_emd));
  const int r_cu_em_badfd = int(cuImportExternalMemory(&cu_em, &cu_emd));
  CUdeviceptr cu_em_ptr = 0;
  CUDA_EXTERNAL_MEMORY_BUFFER_DESC cu_emb{};
  cu_emb.offset = 0;
  cu_emb.size = 4096;
  const int r_cu_em_map = int(cuExternalMemoryGetMappedBuffer(&cu_em_ptr, nullptr, &cu_emb));
  const int r_cu_em_dest = int(cuDestroyExternalMemory(nullptr));

  CUexternalSemaphore cu_es = nullptr;
  CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC cu_esd{};
  cu_esd.type = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD;
  cu_esd.handle.fd = -1;
  const int r_cu_es_null = int(cuImportExternalSemaphore(nullptr, &cu_esd));
  const int r_cu_es_badfd = int(cuImportExternalSemaphore(&cu_es, &cu_esd));
  CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS cu_sp{};
  CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS cu_wp{};
  const int r_cu_es_sig0 = int(cuSignalExternalSemaphoresAsync(nullptr, nullptr, 0, st));
  const int r_cu_es_sig1 = int(cuSignalExternalSemaphoresAsync(nullptr, &cu_sp, 1, st));
  const int r_cu_es_wait0 = int(cuWaitExternalSemaphoresAsync(nullptr, nullptr, 0, st));
  const int r_cu_es_wait1 = int(cuWaitExternalSemaphoresAsync(nullptr, &cu_wp, 1, st));
  const int r_cu_es_dest = int(cuDestroyExternalSemaphore(nullptr));
  std::printf("ext_cu mem=%d,%d,%d,%d sem=%d,%d,%d,%d,%d,%d,%d\n",
              r_cu_em_null, r_cu_em_badfd, r_cu_em_map, r_cu_em_dest,
              r_cu_es_null, r_cu_es_badfd, r_cu_es_sig0, r_cu_es_sig1,
              r_cu_es_wait0, r_cu_es_wait1, r_cu_es_dest);

  // 3. Runtime External Memory & External Semaphores
  cudaExternalMemory_t rt_em = nullptr;
  cudaExternalMemoryHandleDesc rt_emd{};
  rt_emd.type = cudaExternalMemoryHandleTypeOpaqueFd;
  rt_emd.handle.fd = -1;
  rt_emd.size = 4096;
  const int r_rt_em_null = int(cudaImportExternalMemory(nullptr, &rt_emd));
  const int r_rt_em_badfd = int(cudaImportExternalMemory(&rt_em, &rt_emd));
  void* rt_em_ptr = nullptr;
  cudaExternalMemoryBufferDesc rt_emb{};
  rt_emb.offset = 0;
  rt_emb.size = 4096;
  const int r_rt_em_map = int(cudaExternalMemoryGetMappedBuffer(&rt_em_ptr, nullptr, &rt_emb));
  const int r_rt_em_dest = int(cudaDestroyExternalMemory(nullptr));

  cudaExternalSemaphore_t rt_es = nullptr;
  cudaExternalSemaphoreHandleDesc rt_esd{};
  rt_esd.type = cudaExternalSemaphoreHandleTypeOpaqueFd;
  rt_esd.handle.fd = -1;
  const int r_rt_es_null = int(cudaImportExternalSemaphore(nullptr, &rt_esd));
  const int r_rt_es_badfd = int(cudaImportExternalSemaphore(&rt_es, &rt_esd));
  cudaExternalSemaphoreSignalParams rt_sp{};
  cudaExternalSemaphoreWaitParams rt_wp{};
  const int r_rt_es_sig0 = int(cudaSignalExternalSemaphoresAsync(nullptr, nullptr, 0, rst));
  const int r_rt_es_sig1 = int(cudaSignalExternalSemaphoresAsync(nullptr, &rt_sp, 1, rst));
  const int r_rt_es_wait0 = int(cudaWaitExternalSemaphoresAsync(nullptr, nullptr, 0, rst));
  const int r_rt_es_wait1 = int(cudaWaitExternalSemaphoresAsync(nullptr, &rt_wp, 1, rst));
  const int r_rt_es_dest = int(cudaDestroyExternalSemaphore(nullptr));
  std::printf("ext_rt mem=%d,%d,%d,%d sem=%d,%d,%d,%d,%d,%d,%d\n",
              r_rt_em_null, r_rt_em_badfd, r_rt_em_map, r_rt_em_dest,
              r_rt_es_null, r_rt_es_badfd, r_rt_es_sig0, r_rt_es_sig1,
              r_rt_es_wait0, r_rt_es_wait1, r_rt_es_dest);

  // 4. Driver Multicast BindMem & TensorMap EncodeIm2colWide
  const int r_mc_bind = int(cuMulticastBindMem(0, 0, 0, 0, 0, 0));

  CUtensorMap tmap{};
  CUdeviceptr d_tma = 0;
  if (cuMemAlloc(&d_tma, 65536) != CUDA_SUCCESS) return 3;
  cuuint64_t gdim[3] = {64, 64, 1};
  cuuint64_t gstr[2] = {64 * 4, 64 * 64 * 4};
  cuuint32_t estr[3] = {1, 1, 1};
  const int r_tm_null = int(cuTensorMapEncodeIm2colWide(
      nullptr, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 3,
      reinterpret_cast<void*>(static_cast<uintptr_t>(d_tma)),
      gdim, gstr, 0, 0, 16, 16, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_IM2COL_WIDE_MODE_W,
      CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  const int r_tm_bad_rank = int(cuTensorMapEncodeIm2colWide(
      &tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2,
      reinterpret_cast<void*>(static_cast<uintptr_t>(d_tma)),
      gdim, gstr, 0, 0, 16, 16, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_IM2COL_WIDE_MODE_W,
      CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  const int r_tm_no_swiz = int(cuTensorMapEncodeIm2colWide(
      &tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 3,
      reinterpret_cast<void*>(static_cast<uintptr_t>(d_tma)),
      gdim, gstr, 0, 0, 16, 16, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_IM2COL_WIDE_MODE_W,
      CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  const int r_tm_ok = int(cuTensorMapEncodeIm2colWide(
      &tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 3,
      reinterpret_cast<void*>(static_cast<uintptr_t>(d_tma)),
      gdim, gstr, 0, 0, 16, 16, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_IM2COL_WIDE_MODE_W,
      CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));

  std::vector<char> log_buf(4096, 0);
  size_t log_sz = log_buf.size();
  const int r_logs_ok = int(cudaLogsDumpToMemory(nullptr, log_buf.data(), &log_sz, 0));
  const int r_logs_bad = int(cudaLogsDumpToMemory(nullptr, nullptr, nullptr, 0));
  std::printf("mc_tm mc_bind=%d tm_wide=%d,%d,%d,%d logs=%d,%d\n",
              r_mc_bind, r_tm_null, r_tm_bad_rank, r_tm_no_swiz, r_tm_ok, r_logs_ok, r_logs_bad);

  (void)cuMemFree(d_tma);
  (void)cudaStreamDestroy(rst);
  (void)cuCtxDestroy(ctx);
  return 0;
}
