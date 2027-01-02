#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unistd.h>

namespace {
void CUDA_CB async_notif_cb(cudaAsyncNotificationInfo_t*, void*, cudaAsyncCallbackHandle_t) {}
}  // namespace

int main() {
  CUdevice dev = 0;
  CUcontext ctx = nullptr;
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&dev, 0) != CUDA_SUCCESS ||
      cuCtxCreate(&ctx, nullptr, 0, dev) != CUDA_SUCCESS) {
    return 1;
  }

  // 1. Device P2P, Atomic Capabilities, UUID_v2, InitDevice, CacheConfig, Limit, HostGetFlags
  int can_peer = -1, p2p_val = -1;
  unsigned int p2p_atom = 0, host_atom = 0;
  const CUatomicOperation atom_op = CU_ATOMIC_OPERATION_AND;
  const int r_can_peer = int(cuDeviceCanAccessPeer(&can_peer, dev, dev));
  const int r_can_peer_bad = int(cuDeviceCanAccessPeer(&can_peer, dev, 99));
  const int r_p2p_attr = int(cuDeviceGetP2PAttribute(&p2p_val, CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED, dev, dev));
  const int r_p2p_atom = int(cuDeviceGetP2PAtomicCapabilities(&p2p_atom, &atom_op, 1, dev, dev));
  const int r_host_atom = int(cuDeviceGetHostAtomicCapabilities(&host_atom, &atom_op, 1, dev));
  CUuuid uuid{};
  const int r_uuid = int(cuDeviceGetUuid_v2(&uuid, dev));
  int uuid_nz = 0;
  for (int i = 0; i < 16; ++i) if (uuid.bytes[i] != 0) uuid_nz = 1;

  const int r_init_dev = int(cudaInitDevice(0, 0, 0));
  const int r_init_dev_bad = int(cudaInitDevice(99, 0, 0));
  const int r_cache = int(cudaDeviceSetCacheConfig(cudaFuncCachePreferNone));
  const int r_limit = int(cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 1048576));
  void* h_pin = nullptr;
  unsigned int h_flags = 99;
  (void)cudaHostAlloc(&h_pin, 4096, cudaHostAllocDefault);
  const int r_hflags = int(cudaHostGetFlags(&h_flags, h_pin));
  (void)cudaFreeHost(h_pin);
  std::printf("dev p2p=%d,%d,%d,%d,%d atom=%d,%d uuid=%d,%d init=%d,%d cfg=%d,%d hf=%d,%u\n",
              r_can_peer, can_peer, r_can_peer_bad, r_p2p_attr, r_p2p_atom,
              r_host_atom, (host_atom <= 0x7FFFFFFFu ? 1 : 0), r_uuid, uuid_nz,
              r_init_dev, r_init_dev_bad, r_cache, r_limit, r_hflags, h_flags);

  // 3. Multicast (AddDevice, BindAddr, Unbind), Checkpoint (Lock, Checkpoint, Restore), Coredump (Get/SetAttribute)
  const int r_mc_add = int(cuMulticastAddDevice(0, dev));
  const int r_mc_baddr = int(cuMulticastBindAddr(0, 0, 0, 0, 0));
  const int r_mc_unb = int(cuMulticastUnbind(0, dev, 0, 0));

  CUcheckpointLockArgs ck_lock{};
  CUcheckpointCheckpointArgs ck_cp{};
  CUcheckpointRestoreArgs ck_res{};
  const int r_ck_lock = int(cuCheckpointProcessLock(-1, &ck_lock));
  const int r_ck_cp = int(cuCheckpointProcessCheckpoint(-1, &ck_cp));
  const int r_ck_res = int(cuCheckpointProcessRestore(-1, &ck_res));

  CUcoredumpSettings cd_val{};
  size_t cd_sz = sizeof(cd_val);
  const int r_cd_get = int(cuCoredumpGetAttribute(CU_COREDUMP_ENABLE_ON_EXCEPTION, &cd_val, &cd_sz));
  const int r_cd_set = int(cuCoredumpSetAttribute(CU_COREDUMP_ENABLE_ON_EXCEPTION, &cd_val, &cd_sz));
  std::printf("sys mc=%d,%d,%d ck=%d,%d,%d cd=%d,%d\n",
              r_mc_add, r_mc_baddr, r_mc_unb, r_ck_lock, r_ck_cp, r_ck_res, r_cd_get, r_cd_set);

  // 4. DevResource (GetDevResource, SmResourceSplitByCount, GenerateDesc), AsyncNotification, Logs (Current, DumpToFile)
  cudaDevResource sm_res{};
  const int r_get_res = int(cudaDeviceGetDevResource(0, &sm_res, cudaDevResourceTypeSm));
  cudaDevResource split_out[2]{};
  cudaDevResource rem_res{};
  unsigned int nb_groups = 2;
  const int r_split_cnt = int(cudaDevSmResourceSplitByCount(split_out, &nb_groups, &sm_res, &rem_res, 0, 2));
  cudaDevResourceDesc_t rdesc = nullptr;
  const int r_gen_desc = (r_split_cnt == 0 && nb_groups > 0)
      ? int(cudaDevResourceGenerateDesc(&rdesc, &split_out[0], 1))
      : -1;

  cudaAsyncCallbackHandle_t notif_h = nullptr;
  const int r_notif_reg = int(cudaDeviceRegisterAsyncNotification(0, async_notif_cb, nullptr, &notif_h));
  const int r_notif_unreg = (r_notif_reg == 0) ? int(cudaDeviceUnregisterAsyncNotification(0, notif_h)) : -1;

  cudaLogIterator log_it = 0;
  const int r_log_cur = int(cudaLogsCurrent(&log_it, 0));
  const char* log_path = "/tmp/gb10_parity_errors_other_logs.txt";
  const int r_log_file = int(cudaLogsDumpToFile(&log_it, log_path, 0));
  (void)unlink(log_path);
  std::printf("res get=%d split=%d,%u desc=%d notif=%d,%d logs=%d,%d\n",
              r_get_res, r_split_cnt, nb_groups, r_gen_desc, r_notif_reg, r_notif_unreg, r_log_cur, r_log_file);

  (void)cuCtxDestroy(ctx);
  return 0;
}
