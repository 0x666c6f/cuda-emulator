#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unistd.h>
#include <vector>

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

  // 1. VMM virtual address reservation / map / unmap / remap / access edge cases
  CUmemAllocationProp vmm_prop{};
  vmm_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  vmm_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  vmm_prop.location.id = 0;
  size_t gran = 0;
  const int r_gran = int(cuMemGetAllocationGranularity(&gran, &vmm_prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  CUdeviceptr va_bad = 0;
  const int r_res_bad = int(cuMemAddressReserve(&va_bad, gran + 4096, 0, 0, 0));

  CUdeviceptr va = 0;
  CUmemGenericAllocationHandle h1 = 0, h2 = 0;
  if (cuMemAddressReserve(&va, gran, 0, 0, 0) != CUDA_SUCCESS ||
      cuMemCreate(&h1, gran, &vmm_prop, 0) != CUDA_SUCCESS ||
      cuMemCreate(&h2, gran, &vmm_prop, 0) != CUDA_SUCCESS) {
    return 2;
  }
  const int r_map1 = int(cuMemMap(va, gran, 0, h1, 0));
  unsigned long long acc0 = 99, acc1 = 99, acc2 = 99;
  const int r_ga0 = int(cuMemGetAccess(&acc0, &vmm_prop.location, va));
  CUmemAccessDesc desc_rw{};
  desc_rw.location = vmm_prop.location;
  desc_rw.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  const int r_sa1 = int(cuMemSetAccess(va, gran, &desc_rw, 1));
  const int r_ga1 = int(cuMemGetAccess(&acc1, &vmm_prop.location, va));

  uint32_t w1 = 0x11223344u, w2 = 0xAABBCCDDu, rd1 = 0, rd2 = 0;
  (void)cuMemcpyHtoD(va, &w1, sizeof(w1));
  // Unmap h1, map h2 at same VA, write w2, then swap back to h1 and verify w1 survived
  const int r_unmap1 = int(cuMemUnmap(va, gran));
  const int r_map2 = int(cuMemMap(va, gran, 0, h2, 0));
  (void)cuMemSetAccess(va, gran, &desc_rw, 1);
  (void)cuMemcpyHtoD(va, &w2, sizeof(w2));
  (void)cuMemcpyDtoH(&rd2, va, sizeof(rd2));
  (void)cuMemUnmap(va, gran);
  (void)cuMemMap(va, gran, 0, h1, 0);
  (void)cuMemSetAccess(va, gran, &desc_rw, 1);
  (void)cuMemcpyDtoH(&rd1, va, sizeof(rd1));

  CUmemAccessDesc desc_none{};
  desc_none.location = vmm_prop.location;
  desc_none.flags = CU_MEM_ACCESS_FLAGS_PROT_NONE;
  const int r_sa2 = int(cuMemSetAccess(va, gran, &desc_none, 1));
  const int r_ga2 = int(cuMemGetAccess(&acc2, &vmm_prop.location, va));
  (void)cuMemUnmap(va, gran);
  const int r_vafree = int(cuMemAddressFree(va, gran));
  (void)cuMemRelease(h1);
  (void)cuMemRelease(h2);
  std::printf("vmm gran_r=%d gran_nz=%d res_bad=%d map=%d,%d,%d ga=%d,%llu,%d,%llu,%d,%llu sa=%d,%d swap=%x,%x free=%d\n",
              r_gran, int(gran > 0), r_res_bad, r_map1, r_unmap1, r_map2,
              r_ga0, acc0, r_ga1, acc1, r_ga2, acc2, r_sa1, r_sa2, rd1, rd2, r_vafree);

  // 2. MemPool location APIs (Driver + Runtime) + POSIX-FD Export/Import aliasing
  CUmemLocation loc_dev{};
  loc_dev.type = CU_MEM_LOCATION_TYPE_DEVICE;
  loc_dev.id = 0;
  CUmemoryPool def_dev = nullptr, def_loc = nullptr;
  (void)cuDeviceGetDefaultMemPool(&def_dev, dev);
  const int r_gdmp_loc = int(cuMemGetDefaultMemPool(&def_loc, &loc_dev, CU_MEM_ALLOCATION_TYPE_PINNED));

  CUmemPoolProps share_props{};
  share_props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
  share_props.handleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  share_props.location = loc_dev;
  CUmemoryPool share_pool = nullptr;
  const int r_sp_create = int(cuMemPoolCreate(&share_pool, &share_props));
  const int r_set_loc = int(cuMemSetMemPool(&loc_dev, CU_MEM_ALLOCATION_TYPE_PINNED, share_pool));
  CUmemoryPool got_loc = nullptr;
  const int r_get_loc = int(cuMemGetMemPool(&got_loc, &loc_dev, CU_MEM_ALLOCATION_TYPE_PINNED));

  cudaMemLocation rt_loc{};
  rt_loc.type = cudaMemLocationTypeDevice;
  rt_loc.id = 0;
  cudaMemPool_t rt_got = nullptr;
  const int r_rt_get = int(cudaMemGetMemPool(&rt_got, &rt_loc, cudaMemAllocationTypePinned));
  cudaMemAccessDesc rt_acc{};
  rt_acc.location = rt_loc;
  rt_acc.flags = cudaMemAccessFlagsProtReadWrite;
  const int r_rt_acc = int(cudaMemPoolSetAccess(share_pool, &rt_acc, 1));
  const int r_rt_set = int(cudaMemSetMemPool(&rt_loc, cudaMemAllocationTypePinned, def_dev));

  // Export non-shareable default pool -> expect error; export share_pool -> import & alias pointer
  int bad_fd = -1, pool_fd = -1;
  const int r_exp_def = int(cuMemPoolExportToShareableHandle(&bad_fd, def_dev, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
  const int r_exp_ok = int(cuMemPoolExportToShareableHandle(&pool_fd, share_pool, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
  CUmemoryPool imp_pool = nullptr;
  const int r_imp_pool = (r_exp_ok == 0)
      ? int(cuMemPoolImportFromShareableHandle(&imp_pool, reinterpret_cast<void*>(static_cast<intptr_t>(pool_fd)),
                                               CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0))
      : -1;
  CUdeviceptr sp_ptr = 0, imp_ptr = 0;
  CUmemPoolPtrExportData exp_data{};
  const int r_sp_alloc = int(cuMemAllocFromPoolAsync(&sp_ptr, 4096, share_pool, nullptr));
  (void)cuStreamSynchronize(nullptr);
  const int r_exp_ptr = int(cuMemPoolExportPointer(&exp_data, sp_ptr));
  const int r_imp_ptr = (r_imp_pool == 0 && r_exp_ptr == 0)
      ? int(cuMemPoolImportPointer(&imp_ptr, imp_pool, &exp_data))
      : -1;
  uint32_t alias_w = 0xCAFEBABEu, alias_r = 0;
  if (r_imp_ptr == 0) {
    (void)cuMemcpyHtoD(sp_ptr, &alias_w, sizeof(alias_w));
    (void)cuMemcpyDtoH(&alias_r, imp_ptr, sizeof(alias_r));
    (void)cuMemFree(imp_ptr);
  }
  (void)cuMemFreeAsync(sp_ptr, nullptr);
  (void)cuStreamSynchronize(nullptr);
  if (imp_pool) (void)cuMemPoolDestroy(imp_pool);
  if (pool_fd >= 0) close(pool_fd);
  (void)cuMemPoolDestroy(share_pool);
  std::printf("pool_loc gdmp=%d same_def=%d create=%d set=%d get=%d same_sp=%d rt=%d,%d,%d,%d exp_def=%d exp=%d imp=%d eptr=%d iptr=%d alias=%x\n",
              r_gdmp_loc, int(def_dev == def_loc), r_sp_create, r_set_loc, r_get_loc, int(got_loc == share_pool),
              r_rt_get, int(rt_got == share_pool), r_rt_acc, r_rt_set,
              r_exp_def, r_exp_ok, r_imp_pool, r_exp_ptr, r_imp_ptr, alias_r);

  // 3. Driver 1D/2D/3D Memset & Alignment Checks + 2D/3D Pitched Memcpy (Driver + Runtime)
  CUdeviceptr d_a = 0, d_b = 0;
  const size_t pitch = 64, height = 8, depth = 3;
  const size_t plane = pitch * height;
  const size_t vol = plane * depth;
  if (cuMemAlloc(&d_a, vol) != CUDA_SUCCESS || cuMemAlloc(&d_b, vol) != CUDA_SUCCESS) return 3;

  // Misalignment & OOB-pitch checks
  const int r_ms16_mis = int(cuMemsetD16Async(d_a + 1, 0x1234, 4, nullptr));
  const int r_ms32_mis = int(cuMemsetD32Async(d_a + 2, 0x12345678u, 4, nullptr));
  const int r_ms2d16_oob = int(cuMemsetD2D16(d_a, 8, 0x1234, 5, 2));  // 5*2=10 > 8
  const int r_ms2d32_odd = int(cuMemsetD2D32(d_a, 10, 0x12345678u, 2, 2));  // pitch not 4-byte aligned

  // Fill d_a with distinct patterns via D8Async / D16Async / D32Async / D2D8 / D2D16 / D2D32
  const int r_ms8 = int(cuMemsetD8Async(d_a, 0x11, vol, nullptr));
  const int r_ms16 = int(cuMemsetD16Async(d_a, 0x2233, 16, nullptr));
  const int r_ms32 = int(cuMemsetD32Async(d_a + 64, 0x44556677u, 8, nullptr));
  const int r_ms2d8 = int(cuMemsetD2D8(d_a + 128, pitch, 0x5Au, 12, 3));
  const int r_ms2d8a = int(cuMemsetD2D8Async(d_a + 128 + 16, pitch, 0xA5u, 8, 2, nullptr));
  const int r_ms2d16 = int(cuMemsetD2D16(d_a + plane, pitch, 0x1357u, 6, 4));
  const int r_ms2d16a = int(cuMemsetD2D16Async(d_a + plane + 20, pitch, 0x2468u, 4, 3, nullptr));
  const int r_ms2d32 = int(cuMemsetD2D32(d_a + 2 * plane, pitch, 0xDEADBEEFu, 4, 4));
  const int r_ms2d32a = int(cuMemsetD2D32Async(d_a + 2 * plane + 24, pitch, 0xCAFE1234u, 3, 3, nullptr));
  (void)cuStreamSynchronize(nullptr);

  std::vector<uint8_t> host_a(vol, 0), host_b(vol, 0xEE);
  (void)cuMemcpyDtoH(host_a.data(), d_a, vol);
  const uint64_t hash_a = fnv1a_64(host_a.data(), vol);

  // Copy via cuMemcpy, cuMemcpyAsync, cuMemcpyDtoD, cuMemcpyDtoDAsync, cuMemcpy2D, cuMemcpy2DUnaligned, cuMemcpy2DAsync
  const int r_m_sync = int(cuMemcpy(d_b, d_a, 128));
  const int r_m_async = int(cuMemcpyAsync(d_b + 128, d_a + 128, 128, nullptr));
  const int r_d2d = int(cuMemcpyDtoD(d_b + 256, d_a + 256, 128));
  const int r_d2da = int(cuMemcpyDtoDAsync(d_b + 384, d_a + 384, 128, nullptr));

  CUDA_MEMCPY2D cp2{};
  cp2.srcMemoryType = CU_MEMORYTYPE_DEVICE;
  cp2.srcDevice = d_a + plane;
  cp2.srcPitch = pitch;
  cp2.srcXInBytes = 3;
  cp2.srcY = 1;
  cp2.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  cp2.dstDevice = d_b + plane;
  cp2.dstPitch = pitch;
  cp2.dstXInBytes = 5;
  cp2.dstY = 2;
  cp2.WidthInBytes = 29;
  cp2.Height = 4;
  const int r_cp2 = int(cuMemcpy2D(&cp2));
  const int r_cp2u = int(cuMemcpy2DUnaligned(&cp2));
  cp2.dstY = 3;
  const int r_cp2a = int(cuMemcpy2DAsync(&cp2, nullptr));

  // Driver 3D memcpy (sync + async)
  CUDA_MEMCPY3D cp3{};
  cp3.srcMemoryType = CU_MEMORYTYPE_DEVICE;
  cp3.srcDevice = d_a;
  cp3.srcPitch = pitch;
  cp3.srcHeight = height;
  cp3.srcXInBytes = 4;
  cp3.srcY = 1;
  cp3.srcZ = 1;
  cp3.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  cp3.dstDevice = d_b;
  cp3.dstPitch = pitch;
  cp3.dstHeight = height;
  cp3.dstXInBytes = 8;
  cp3.dstY = 1;
  cp3.dstZ = 2;
  cp3.WidthInBytes = 32;
  cp3.Height = 3;
  cp3.Depth = 1;
  const int r_cp3 = int(cuMemcpy3D(&cp3));
  cp3.dstXInBytes = 12;
  const int r_cp3a = int(cuMemcpy3DAsync(&cp3, nullptr));
  (void)cuStreamSynchronize(nullptr);

  // Runtime cudaMemset, cudaMemset2DAsync, cudaMemset3DAsync, cudaMemcpy3DAsync
  void* rt_b = reinterpret_cast<void*>(static_cast<uintptr_t>(d_b));
  const int r_rt_ms1 = int(cudaMemset(rt_b, 0x77, 16));
  const int r_rt_ms2 = int(cudaMemset2DAsync(static_cast<uint8_t*>(rt_b) + 16, pitch, 0x88, 12, 2, nullptr));
  cudaPitchedPtr pp{rt_b, pitch, pitch, height};
  cudaExtent ext{16, 2, 2};
  const int r_rt_ms3 = int(cudaMemset3DAsync(pp, 0x99, ext, nullptr));
  cudaMemcpy3DParms rcp3{};
  rcp3.srcPtr = cudaPitchedPtr{reinterpret_cast<void*>(static_cast<uintptr_t>(d_a)), pitch, pitch, height};
  rcp3.dstPtr = pp;
  rcp3.srcPos = cudaPos{4, 2, 1};
  rcp3.dstPos = cudaPos{20, 4, 1};
  rcp3.extent = cudaExtent{20, 2, 1};
  rcp3.kind = cudaMemcpyDeviceToDevice;
  const int r_rt_cp3 = int(cudaMemcpy3DAsync(&rcp3, nullptr));
  (void)cudaStreamSynchronize(nullptr);

  (void)cuMemcpyDtoH(host_b.data(), d_b, vol);
  const uint64_t hash_b = fnv1a_64(host_b.data(), vol);

  std::printf("memset_err mis16=%d mis32=%d oob16=%d odd32=%d\n", r_ms16_mis, r_ms32_mis, r_ms2d16_oob, r_ms2d32_odd);
  std::printf("memset_ok %d %d %d %d %d %d %d %d %d hash_a=%016llx\n",
              r_ms8, r_ms16, r_ms32, r_ms2d8, r_ms2d8a, r_ms2d16, r_ms2d16a, r_ms2d32, r_ms2d32a,
              static_cast<unsigned long long>(hash_a));
  std::printf("memcpy_2d3d %d %d %d %d %d %d %d %d %d rt=%d,%d,%d,%d hash_b=%016llx\n",
              r_m_sync, r_m_async, r_d2d, r_d2da, r_cp2, r_cp2u, r_cp2a, r_cp3, r_cp3a,
              r_rt_ms1, r_rt_ms2, r_rt_ms3, r_rt_cp3, static_cast<unsigned long long>(hash_b));

  (void)cuMemFree(d_a);
  (void)cuMemFree(d_b);
  (void)cuCtxDestroy(ctx);
  return 0;
}
