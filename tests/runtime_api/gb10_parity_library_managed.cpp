#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdio>

namespace {
constexpr char kPtx[] =
    ".version 8.5\n"
    ".target sm_90\n"
    ".address_size 64\n"
    ".visible .global .attribute(.managed) .align 4 .u32 mdata = 12345;\n"
    ".visible .global .align 4 .u32 gdata = 42;\n"
    ".visible .entry entry() { ret; }\n";
}  // namespace

int main() {
  CUdevice dev = 0;
  CUlibrary lib = nullptr;
  CUcontext c1 = nullptr, c2 = nullptr;
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&dev, 0) != CUDA_SUCCESS ||
      cuLibraryLoadData(&lib, kPtx, nullptr, nullptr, 0, nullptr, nullptr, 0) != CUDA_SUCCESS) {
    return 1;
  }

  CUdeviceptr m_no_ctx = 0;
  size_t m_sz_no_ctx = 0;
  const int r_m_no_ctx = int(cuLibraryGetManaged(&m_no_ctx, &m_sz_no_ctx, lib, "mdata"));
  const int r_g_as_m = int(cuLibraryGetManaged(&m_no_ctx, &m_sz_no_ctx, lib, "gdata"));
  std::printf("no_ctx_managed %d %zu %d\n", r_m_no_ctx, m_sz_no_ctx, r_g_as_m);

  if (cuCtxCreate(&c1, nullptr, 0, dev) != CUDA_SUCCESS) return 2;
  CUdeviceptr m1 = 0, g_of_m = 0;
  size_t m1_sz = 0, g_of_m_sz = 0;
  const int r_m1 = int(cuLibraryGetManaged(&m1, &m1_sz, lib, "mdata"));
  const int r_g_of_m = int(cuLibraryGetGlobal(&g_of_m, &g_of_m_sz, lib, "mdata"));
  unsigned int v1_host = 0, v1_dtoh = 0;
  if (r_m1 == 0 && m1 != 0) {
    v1_host = *reinterpret_cast<unsigned int*>(static_cast<uintptr_t>(m1));
    (void)cuMemcpyDtoH(&v1_dtoh, m1, sizeof(v1_dtoh));
    *reinterpret_cast<unsigned int*>(static_cast<uintptr_t>(m1)) = 77777u;
  }
  unsigned int is_managed = 99, mem_type = 99;
  const int r_attr_m = int(cuPointerGetAttribute(&is_managed, CU_POINTER_ATTRIBUTE_IS_MANAGED, m1));
  const int r_attr_t = int(cuPointerGetAttribute(&mem_type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, m1));
  std::printf("ctx1_managed %d %zu %u %u g_of_m=%d same_g_m=%d attr=%d,%u,%d,%u\n",
              r_m1, m1_sz, v1_host, v1_dtoh, r_g_of_m, int(g_of_m == m1),
              r_attr_m, is_managed, r_attr_t, mem_type);

  if (cuCtxCreate(&c2, nullptr, 0, dev) != CUDA_SUCCESS) return 3;
  CUdeviceptr m2 = 0;
  size_t m2_sz = 0;
  const int r_m2 = int(cuLibraryGetManaged(&m2, &m2_sz, lib, "mdata"));
  const unsigned int v2_host =
      (r_m2 == 0 && m2) ? *reinterpret_cast<unsigned int*>(static_cast<uintptr_t>(m2)) : 0;
  std::printf("ctx2_managed %d %zu same_ptr=%d val=%u\n", r_m2, m2_sz, int(m1 == m2), v2_host);

  (void)cuCtxDestroy(c1);
  (void)cuCtxSetCurrent(c2);
  CUdeviceptr m2_after = 0;
  const int r_m2_after = int(cuLibraryGetManaged(&m2_after, nullptr, lib, "mdata"));
  const unsigned int v2_after =
      (r_m2_after == 0 && m2_after) ? *reinterpret_cast<unsigned int*>(static_cast<uintptr_t>(m2_after)) : 0;
  std::printf("after_destroy_c1 %d same_ptr=%d val=%u\n", r_m2_after, int(m2_after == m2), v2_after);

  void* rt_m = nullptr;
  size_t rt_sz = 0;
  const int r_rt = int(cudaLibraryGetManaged(&rt_m, &rt_sz, lib, "mdata"));
  const int r_rt_g = int(cudaLibraryGetManaged(&rt_m, &rt_sz, lib, "gdata"));
  std::printf("rt_managed %d %zu same_ptr=%d g_as_m=%d\n", r_rt, rt_sz,
              int(reinterpret_cast<CUdeviceptr>(rt_m) == m2), r_rt_g);

  (void)cuLibraryUnload(lib);
  (void)cuCtxDestroy(c2);
  return 0;
}
