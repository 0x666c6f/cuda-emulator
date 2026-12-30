#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

int main() {
  CUdevice dev = 0;
  CUcontext ctx = nullptr;
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&dev, 0) != CUDA_SUCCESS ||
      cuCtxCreate(&ctx, nullptr, 0, dev) != CUDA_SUCCESS) {
    return 1;
  }

  // 1. cuMemGetInfo_v2
  size_t free_b = 0, total_b = 0;
  const int r_info = int(cuMemGetInfo(&free_b, &total_b));
  const int r_info_null = int(cuMemGetInfo(nullptr, nullptr));
  std::printf("mem_info r=%d valid=%d r_null=%d\n", r_info, int(total_b > 0 && free_b <= total_b), r_info_null);

  // 2. Managed memory advice, prefetch, and range attributes (Driver + Runtime)
  CUdeviceptr managed = 0;
  const size_t managed_sz = 65536;
  if (cuMemAllocManaged(&managed, managed_sz, CU_MEM_ATTACH_GLOBAL) != CUDA_SUCCESS) return 2;

  int rm0 = -99, pref0 = -99, last0 = -99;
  const int r_rg_rm0 = int(cuMemRangeGetAttribute(&rm0, sizeof(rm0), CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY, managed, managed_sz));
  const int r_rg_pref0 = int(cuMemRangeGetAttribute(&pref0, sizeof(pref0), CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION, managed, managed_sz));
  const int r_rg_last0 = int(cuMemRangeGetAttribute(&last0, sizeof(last0), CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION, managed, managed_sz));

  CUmemLocation loc_dev{};
  loc_dev.type = CU_MEM_LOCATION_TYPE_DEVICE;
  loc_dev.id = 0;
  CUmemLocation loc_host{};
  loc_host.type = CU_MEM_LOCATION_TYPE_HOST;
  loc_host.id = 0;

  const int r_adv1 = int(cuMemAdvise_v2(managed, managed_sz, CU_MEM_ADVISE_SET_READ_MOSTLY, loc_dev));
  const int r_adv2 = int(cuMemAdvise_v2(managed, managed_sz, CU_MEM_ADVISE_SET_PREFERRED_LOCATION, loc_dev));
  const int r_adv3 = int(cuMemAdvise_v2(managed, managed_sz, CU_MEM_ADVISE_SET_ACCESSED_BY, loc_dev));
  const int r_pref_dev = int(cuMemPrefetchAsync_v2(managed, managed_sz, loc_dev, 0, nullptr));
  (void)cuStreamSynchronize(nullptr);

  int rm1 = -99, pref1 = -99, acc1 = -99, last1 = -99;
  void* data_ptrs[4] = {&rm1, &pref1, &acc1, &last1};
  size_t data_szs[4] = {sizeof(rm1), sizeof(pref1), sizeof(acc1), sizeof(last1)};
  CUmem_range_attribute attrs[4] = {
      CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY,
      CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION,
      CU_MEM_RANGE_ATTRIBUTE_ACCESSED_BY,
      CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION,
  };
  const int r_rgs1 = int(cuMemRangeGetAttributes(data_ptrs, data_szs, attrs, 4, managed, managed_sz));

  // Unset read-mostly & preferred location, prefetch to host via Runtime API, query via Runtime API
  const int r_unadv1 = int(cuMemAdvise_v2(managed, managed_sz, CU_MEM_ADVISE_UNSET_READ_MOSTLY, loc_dev));
  const int r_unadv2 = int(cuMemAdvise_v2(managed, managed_sz, CU_MEM_ADVISE_UNSET_PREFERRED_LOCATION, loc_dev));
  cudaMemLocation rt_host{};
  rt_host.type = cudaMemLocationTypeHost;
  rt_host.id = 0;
  const int r_rt_pref = int(cudaMemPrefetchAsync(reinterpret_cast<void*>(static_cast<uintptr_t>(managed)),
                                                 managed_sz, rt_host, 0, nullptr));
  (void)cudaStreamSynchronize(nullptr);
  int rt_rm = -99, rt_pref = -99, rt_last = -99;
  void* rt_ptrs[3] = {&rt_rm, &rt_pref, &rt_last};
  size_t rt_szs[3] = {sizeof(rt_rm), sizeof(rt_pref), sizeof(rt_last)};
  cudaMemRangeAttribute rt_attrs[3] = {
      cudaMemRangeAttributeReadMostly,
      cudaMemRangeAttributePreferredLocation,
      cudaMemRangeAttributeLastPrefetchLocation,
  };
  const int r_rt_rgs = int(cudaMemRangeGetAttributes(rt_ptrs, rt_szs, rt_attrs, 3,
                                                     reinterpret_cast<void*>(static_cast<uintptr_t>(managed)),
                                                     managed_sz));
  std::printf("managed_init r=%d,%d,%d vals=%d,%d,%d\n", r_rg_rm0, r_rg_pref0, r_rg_last0, rm0, pref0, last0);
  std::printf("managed_adv r=%d,%d,%d,%d rgs=%d vals=%d,%d,%d,%d\n",
              r_adv1, r_adv2, r_adv3, r_pref_dev, r_rgs1, rm1, pref1, acc1, last1);
  std::printf("managed_unset_rt r=%d,%d,%d rgs=%d vals=%d,%d,%d\n",
              r_unadv1, r_unadv2, r_rt_pref, r_rt_rgs, rt_rm, rt_pref, rt_last);

  // 3. Pinned & registered host memory + Driver pointer attributes
  void* alloc_host = nullptr;
  void* host_alloc = nullptr;
  const int r_ah = int(cuMemAllocHost(&alloc_host, 4096));
  const int r_ha = int(cuMemHostAlloc(&host_alloc, 4096, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE));
  CUdeviceptr ha_dev = 0;
  unsigned int ah_flags = 999, ha_flags = 999;
  const int r_hgdp = int(cuMemHostGetDevicePointer(&ha_dev, host_alloc, 0));
  const int r_ah_fl = int(cuMemHostGetFlags(&ah_flags, alloc_host));
  const int r_ha_fl = int(cuMemHostGetFlags(&ha_flags, host_alloc));

  void* reg_buf = std::malloc(4096);
  const int r_reg1 = int(cuMemHostRegister(reg_buf, 4096, CU_MEMHOSTREGISTER_DEVICEMAP));
  const int r_reg2 = int(cuMemHostRegister(reg_buf, 4096, CU_MEMHOSTREGISTER_DEVICEMAP));
  unsigned int reg_flags = 999;
  const int r_reg_fl = int(cuMemHostGetFlags(&reg_flags, reg_buf));
  const int r_unreg1 = int(cuMemHostUnregister(reg_buf));
  const int r_unreg2 = int(cuMemHostUnregister(reg_buf));
  std::printf("host_mem ah=%d ha=%d hgdp=%d dev_nz=%d fl=%d,%u,%d,%u reg=%d,%d,%d,%u unreg=%d,%d\n",
              r_ah, r_ha, r_hgdp, int(ha_dev != 0), r_ah_fl, ah_flags, r_ha_fl, ha_flags,
              r_reg1, r_reg2, r_reg_fl, reg_flags, r_unreg1, r_unreg2);

  // Pointer attributes batch + SYNC_MEMOPS on device pointer
  CUdeviceptr dptr = 0;
  if (cuMemAlloc(&dptr, 4096) != CUDA_SUCCESS) return 3;
  unsigned int sync_one = 1;
  const int r_pset = int(cuPointerSetAttribute(&sync_one, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, dptr));
  unsigned int mtype = 99, is_m = 99, sync_out = 99;
  int dev_ord = -99;
  CUpointer_attribute pattrs[4] = {
      CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
      CU_POINTER_ATTRIBUTE_IS_MANAGED,
      CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
      CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,
  };
  void* pvals[4] = {&mtype, &is_m, &dev_ord, &sync_out};
  const int r_pget_dev = int(cuPointerGetAttributes(4, pattrs, pvals, dptr));

  unsigned int hmtype = 99, his_m = 99;
  CUpointer_attribute hpattrs[2] = {CU_POINTER_ATTRIBUTE_MEMORY_TYPE, CU_POINTER_ATTRIBUTE_IS_MANAGED};
  void* hpvals[2] = {&hmtype, &his_m};
  const int r_pget_host = int(cuPointerGetAttributes(2, hpattrs, hpvals, reinterpret_cast<CUdeviceptr>(host_alloc)));

  unsigned int umtype = 99, uis_m = 99;
  void* upvals[2] = {&umtype, &uis_m};
  const int r_pget_unreg = int(cuPointerGetAttributes(2, hpattrs, upvals, reinterpret_cast<CUdeviceptr>(reg_buf)));
  std::printf("ptr_attrs pset=%d dev=%d,%u,%u,%d,%u host=%d,%u,%u unreg=%d,%u,%u\n",
              r_pset, r_pget_dev, mtype, is_m, dev_ord, sync_out,
              r_pget_host, hmtype, his_m, r_pget_unreg, umtype, uis_m);

  // 4. Driver MemPools: default pool, custom pool, attributes, access, alloc/free/trim
  CUmemoryPool def_pool = nullptr, cur_pool = nullptr, custom_pool = nullptr;
  const int r_gdp = int(cuDeviceGetDefaultMemPool(&def_pool, dev));
  const int r_gmp = int(cuDeviceGetMemPool(&cur_pool, dev));
  const int r_dest_def = int(cuMemPoolDestroy(def_pool));

  CUmemPoolProps props{};
  props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
  props.handleTypes = CU_MEM_HANDLE_TYPE_NONE;
  props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  props.location.id = 0;
  const int r_mp_create = int(cuMemPoolCreate(&custom_pool, &props));
  const int r_smp = int(cuDeviceSetMemPool(dev, custom_pool));
  CUmemoryPool cur_pool2 = nullptr;
  (void)cuDeviceGetMemPool(&cur_pool2, dev);

  cuuint64_t thresh_set = 1048576ull, thresh_get = 0;
  const int r_set_thr = int(cuMemPoolSetAttribute(custom_pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &thresh_set));
  const int r_get_thr = int(cuMemPoolGetAttribute(custom_pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &thresh_get));

  CUmemAccessDesc access_desc{};
  access_desc.location = loc_dev;
  access_desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  const int r_set_acc = int(cuMemPoolSetAccess(custom_pool, &access_desc, 1));
  CUmemAccess_flags acc_flags = CU_MEM_ACCESS_FLAGS_PROT_NONE;
  const int r_get_acc = int(cuMemPoolGetAccess(&acc_flags, custom_pool, &loc_dev));

  CUdeviceptr pmem = 0;
  const int r_palloc = int(cuMemAllocFromPoolAsync(&pmem, 8192, custom_pool, nullptr));
  cuuint64_t used_live = 0, used_after = 0;
  (void)cuMemPoolGetAttribute(custom_pool, CU_MEMPOOL_ATTR_USED_MEM_CURRENT, &used_live);
  const int r_pfree = int(cuMemFreeAsync(pmem, nullptr));
  (void)cuStreamSynchronize(nullptr);
  const int r_trim = int(cuMemPoolTrimTo(custom_pool, 0));
  (void)cuMemPoolGetAttribute(custom_pool, CU_MEMPOOL_ATTR_USED_MEM_CURRENT, &used_after);
  (void)cuDeviceSetMemPool(dev, def_pool);
  const int r_mp_dest = int(cuMemPoolDestroy(custom_pool));
  std::printf("mempool gdp=%d gmp=%d same_def=%d dest_def=%d create=%d smp=%d same_cust=%d thr=%d,%d,%llu acc=%d,%d,%d alloc=%d live=%d free=%d trim=%d after=%llu dest=%d\n",
              r_gdp, r_gmp, int(def_pool == cur_pool), r_dest_def, r_mp_create, r_smp, int(cur_pool2 == custom_pool),
              r_set_thr, r_get_thr, static_cast<unsigned long long>(thresh_get),
              r_set_acc, r_get_acc, int(acc_flags), r_palloc, int(used_live >= 8192), r_pfree, r_trim,
              static_cast<unsigned long long>(used_after), r_mp_dest);

  (void)cuMemFree(dptr);
  (void)cuMemFreeHost(alloc_host);
  (void)cuMemFreeHost(host_alloc);
  std::free(reg_buf);
  (void)cuMemFree(managed);
  (void)cuCtxDestroy(ctx);
  return 0;
}
