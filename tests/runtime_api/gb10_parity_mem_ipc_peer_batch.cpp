#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

  CUstream st = nullptr;
  if (cuStreamCreate(&st, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) return 10;
  cudaStream_t rst = reinterpret_cast<cudaStream_t>(st);

  // 1. Driver IPC Memory Handles: device vs managed vs host + close on non-IPC pointer
  CUdeviceptr d_ipc = 0, d_managed = 0;
  void* h_pin = nullptr;
  if (cuMemAlloc(&d_ipc, 4096) != CUDA_SUCCESS ||
      cuMemAllocManaged(&d_managed, 4096, CU_MEM_ATTACH_GLOBAL) != CUDA_SUCCESS ||
      cuMemHostAlloc(&h_pin, 4096, CU_MEMHOSTALLOC_DEVICEMAP) != CUDA_SUCCESS) {
    return 2;
  }
  CUipcMemHandle ipc_h{};
  const int r_ipc_dev = int(cuIpcGetMemHandle(&ipc_h, d_ipc));
  const int r_ipc_man = int(cuIpcGetMemHandle(&ipc_h, d_managed));
  const int r_ipc_host = int(cuIpcGetMemHandle(&ipc_h, reinterpret_cast<CUdeviceptr>(h_pin)));
  CUdeviceptr opened = 0;
  const int r_ipc_open_same = (r_ipc_dev == 0)
      ? int(cuIpcOpenMemHandle(&opened, ipc_h, CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS))
      : -1;
  const int r_ipc_close_bad = int(cuIpcCloseMemHandle(d_ipc));
  std::printf("ipc dev=%d man=%d host=%d open_same=%d close_bad=%d\n",
              r_ipc_dev, r_ipc_man, r_ipc_host, r_ipc_open_same, r_ipc_close_bad);

  // 2. Driver & Runtime Peer + 3D Peer + generic cuMemcpy/DtoD copies
  CUdeviceptr d_src = 0, d_dst = 0;
  const size_t pitch = 64, height = 4, depth = 2;
  const size_t vol = pitch * height * depth;
  if (cuMemAlloc(&d_src, vol) != CUDA_SUCCESS || cuMemAlloc(&d_dst, vol) != CUDA_SUCCESS) return 3;
  std::vector<uint8_t> init_src(vol), init_dst(vol, 0);
  for (size_t i = 0; i < vol; ++i) init_src[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
  (void)cuMemcpyHtoD(d_src, init_src.data(), vol);
  (void)cuMemcpyHtoD(d_dst, init_dst.data(), vol);

  const int r_cu_mc = int(cuMemcpy(d_dst, d_src, 32));
  const int r_cu_mca = int(cuMemcpyAsync(d_dst + 32, d_src + 32, 32, st));
  const int r_cu_d2d = int(cuMemcpyDtoD(d_dst + 64, d_src + 64, 32));
  const int r_cu_d2da = int(cuMemcpyDtoDAsync(d_dst + 96, d_src + 96, 32, st));
  (void)cuStreamSynchronize(st);
  const int r_cu_peer = int(cuMemcpyPeer(d_dst, ctx, d_src, ctx, 64));
  const int r_cu_peera = int(cuMemcpyPeerAsync(d_dst + 64, ctx, d_src + 64, ctx, 64, st));
  (void)cuStreamSynchronize(st);

  CUDA_MEMCPY3D_PEER cp3p{};
  cp3p.srcMemoryType = CU_MEMORYTYPE_DEVICE;
  cp3p.srcDevice = d_src;
  cp3p.srcContext = ctx;
  cp3p.srcPitch = pitch;
  cp3p.srcHeight = height;
  cp3p.srcXInBytes = 8;
  cp3p.srcY = 1;
  cp3p.srcZ = 0;
  cp3p.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  cp3p.dstDevice = d_dst;
  cp3p.dstContext = ctx;
  cp3p.dstPitch = pitch;
  cp3p.dstHeight = height;
  cp3p.dstXInBytes = 12;
  cp3p.dstY = 2;
  cp3p.dstZ = 0;
  cp3p.WidthInBytes = 24;
  cp3p.Height = 2;
  cp3p.Depth = 1;
  const int r_cu_3dp = int(cuMemcpy3DPeer(&cp3p));
  cp3p.srcZ = 1;
  cp3p.dstZ = 1;
  const int r_cu_3dpa = int(cuMemcpy3DPeerAsync(&cp3p, st));
  (void)cuStreamSynchronize(st);

  void* rt_src = reinterpret_cast<void*>(static_cast<uintptr_t>(d_src));
  void* rt_dst = reinterpret_cast<void*>(static_cast<uintptr_t>(d_dst));
  const int r_rt_peer = int(cudaMemcpyPeer(static_cast<uint8_t*>(rt_dst) + 128, 0,
                                           static_cast<uint8_t*>(rt_src) + 128, 0, 32));
  const int r_rt_peera = int(cudaMemcpyPeerAsync(static_cast<uint8_t*>(rt_dst) + 160, 0,
                                                 static_cast<uint8_t*>(rt_src) + 160, 0, 32, rst));
  (void)cudaStreamSynchronize(rst);
  const int r_rt_peer_bad = int(cudaMemcpyPeer(rt_dst, 1, rt_src, 0, 32));

  cudaMemcpy3DPeerParms rcp3p{};
  rcp3p.srcPtr = cudaPitchedPtr{rt_src, pitch, pitch, height};
  rcp3p.srcDevice = 0;
  rcp3p.srcPos = cudaPos{4, 0, 1};
  rcp3p.dstPtr = cudaPitchedPtr{rt_dst, pitch, pitch, height};
  rcp3p.dstDevice = 0;
  rcp3p.dstPos = cudaPos{16, 0, 1};
  rcp3p.extent = cudaExtent{20, 2, 1};
  const int r_rt_3dp = int(cudaMemcpy3DPeer(&rcp3p));
  rcp3p.dstPos = cudaPos{20, 1, 1};
  const int r_rt_3dpa = int(cudaMemcpy3DPeerAsync(&rcp3p, rst));
  rcp3p.dstDevice = 1;
  const int r_rt_3dp_bad = int(cudaMemcpy3DPeer(&rcp3p));
  (void)cudaStreamSynchronize(rst);

  std::vector<uint8_t> out_peer(vol, 0);
  (void)cuMemcpyDtoH(out_peer.data(), d_dst, vol);
  const uint64_t hash_peer = fnv1a_64(out_peer.data(), vol);
  std::printf("peer d2d=%d,%d,%d,%d cu=%d,%d,%d,%d rt=%d,%d,%d,%d,%d,%d hash=%016llx\n",
              r_cu_mc, r_cu_mca, r_cu_d2d, r_cu_d2da,
              r_cu_peer, r_cu_peera, r_cu_3dp, r_cu_3dpa,
              r_rt_peer, r_rt_peera, r_rt_peer_bad, r_rt_3dp, r_rt_3dpa, r_rt_3dp_bad,
              static_cast<unsigned long long>(hash_peer));

  // 3. Batch & With-Attributes Memcpy: legacy/null vs per-thread vs created stream
  CUdeviceptr d_b1 = 0, d_b2 = 0;
  if (cuMemAlloc(&d_b1, vol) != CUDA_SUCCESS || cuMemAlloc(&d_b2, vol) != CUDA_SUCCESS) return 4;
  (void)cuMemcpyHtoD(d_b1, init_src.data(), vol);
  (void)cuMemsetD8(d_b2, 0x33, vol);

  CUdeviceptr b_dsts[2] = {d_b2, d_b2 + 128};
  CUdeviceptr b_srcs[2] = {d_b1 + 16, d_b1 + 144};
  size_t b_sizes[2] = {48, 48};
  CUmemcpyAttributes b_attr{};
  b_attr.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
  b_attr.srcLocHint.type = CU_MEM_LOCATION_TYPE_DEVICE;
  b_attr.srcLocHint.id = 0;
  b_attr.dstLocHint.type = CU_MEM_LOCATION_TYPE_DEVICE;
  b_attr.dstLocHint.id = 0;
  size_t b_idx[1] = {0};

  const int r_cub_null = int(cuMemcpyBatchAsync(b_dsts, b_srcs, b_sizes, 2, &b_attr, b_idx, 1, nullptr));
  const int r_cub_leg = int(cuMemcpyBatchAsync(b_dsts, b_srcs, b_sizes, 2, &b_attr, b_idx, 1, CU_STREAM_LEGACY));
  const int r_cub_pt = int(cuMemcpyBatchAsync(b_dsts, b_srcs, b_sizes, 2, &b_attr, b_idx, 1, CU_STREAM_PER_THREAD));
  const int r_cub_st = int(cuMemcpyBatchAsync(b_dsts, b_srcs, b_sizes, 2, &b_attr, b_idx, 1, st));

  CUDA_MEMCPY3D_BATCH_OP op3{};
  op3.src.type = CU_MEMCPY_OPERAND_TYPE_POINTER;
  op3.src.op.ptr.ptr = d_b1;
  op3.src.op.ptr.rowLength = pitch;
  op3.src.op.ptr.layerHeight = height;
  op3.src.op.ptr.locHint.type = CU_MEM_LOCATION_TYPE_DEVICE;
  op3.src.op.ptr.locHint.id = 0;
  op3.dst.type = CU_MEMCPY_OPERAND_TYPE_POINTER;
  op3.dst.op.ptr.ptr = d_b2 + 192;
  op3.dst.op.ptr.rowLength = pitch;
  op3.dst.op.ptr.layerHeight = height;
  op3.dst.op.ptr.locHint.type = CU_MEM_LOCATION_TYPE_DEVICE;
  op3.dst.op.ptr.locHint.id = 0;
  op3.extent.width = 24;
  op3.extent.height = 2;
  op3.extent.depth = 1;
  op3.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;

  const int r_cu3b_null = int(cuMemcpy3DBatchAsync(1, &op3, 0, nullptr));
  const int r_cu3b_pt = int(cuMemcpy3DBatchAsync(1, &op3, 0, CU_STREAM_PER_THREAD));
  const int r_cu3b_st = int(cuMemcpy3DBatchAsync(1, &op3, 0, st));

  void* rb_dsts[1] = {reinterpret_cast<void*>(static_cast<uintptr_t>(d_b2 + 96))};
  void* rb_srcs[1] = {reinterpret_cast<void*>(static_cast<uintptr_t>(d_b1 + 96))};
  size_t rb_sizes[1] = {24};
  cudaMemcpyAttributes rb_attr{};
  rb_attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  rb_attr.srcLocHint.type = cudaMemLocationTypeDevice;
  rb_attr.srcLocHint.id = 0;
  rb_attr.dstLocHint.type = cudaMemLocationTypeDevice;
  rb_attr.dstLocHint.id = 0;
  const int r_rtb_null = int(cudaMemcpyBatchAsync(rb_dsts, rb_srcs, rb_sizes, 1, &rb_attr, b_idx, 1, nullptr));
  const int r_rtb_st = int(cudaMemcpyBatchAsync(rb_dsts, rb_srcs, rb_sizes, 1, &rb_attr, b_idx, 1, rst));

  cudaMemcpy3DBatchOp rop3{};
  rop3.src.type = cudaMemcpyOperandTypePointer;
  rop3.src.op.ptr.ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(d_b1 + 256));
  rop3.src.op.ptr.rowLength = pitch;
  rop3.src.op.ptr.layerHeight = height;
  rop3.src.op.ptr.locHint.type = cudaMemLocationTypeDevice;
  rop3.src.op.ptr.locHint.id = 0;
  rop3.dst.type = cudaMemcpyOperandTypePointer;
  rop3.dst.op.ptr.ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(d_b2 + 256));
  rop3.dst.op.ptr.rowLength = pitch;
  rop3.dst.op.ptr.layerHeight = height;
  rop3.dst.op.ptr.locHint.type = cudaMemLocationTypeDevice;
  rop3.dst.op.ptr.locHint.id = 0;
  rop3.extent.width = 24;
  rop3.extent.height = 2;
  rop3.extent.depth = 1;
  rop3.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  const int r_rt3b_null = int(cudaMemcpy3DBatchAsync(1, &rop3, 0, nullptr));
  const int r_rt3b_st = int(cudaMemcpy3DBatchAsync(1, &rop3, 0, rst));
  (void)cuStreamSynchronize(st);

  std::vector<uint8_t> out_batch(vol, 0);
  (void)cuMemcpyDtoH(out_batch.data(), d_b2, vol);
  const uint64_t hash_batch = fnv1a_64(out_batch.data(), vol);

  std::printf("batch_cu 1d=%d,%d,%d,%d 3d=%d,%d,%d\n",
              r_cub_null, r_cub_leg, r_cub_pt, r_cub_st,
              r_cu3b_null, r_cu3b_pt, r_cu3b_st);
  std::printf("batch_rt 1d=%d,%d 3d=%d,%d hash=%016llx\n",
              r_rtb_null, r_rtb_st, r_rt3b_null, r_rt3b_st,
              static_cast<unsigned long long>(hash_batch));

  // 4. Batch Prefetch & Discard (Driver + Runtime): null/legacy/pt/created stream + device vs managed ptr
  CUdeviceptr m_ptrs[1] = {d_managed};
  CUdeviceptr dev_ptrs[1] = {d_ipc};
  size_t m_szs[1] = {4096};
  CUmemLocation m_loc{};
  m_loc.type = CU_MEM_LOCATION_TYPE_DEVICE;
  m_loc.id = 0;
  size_t m_idx[1] = {0};
  const int r_mpref_null = int(cuMemPrefetchBatchAsync(m_ptrs, m_szs, 1, &m_loc, m_idx, 1, 0, nullptr));
  const int r_mpref_pt = int(cuMemPrefetchBatchAsync(m_ptrs, m_szs, 1, &m_loc, m_idx, 1, 0, CU_STREAM_PER_THREAD));
  const int r_mpref_st = int(cuMemPrefetchBatchAsync(m_ptrs, m_szs, 1, &m_loc, m_idx, 1, 0, st));
  const int r_mpref_dev = int(cuMemPrefetchBatchAsync(dev_ptrs, m_szs, 1, &m_loc, m_idx, 1, 0, st));

  const int r_mdisc_null = int(cuMemDiscardBatchAsync(m_ptrs, m_szs, 1, 0, nullptr));
  const int r_mdisc_pt = int(cuMemDiscardBatchAsync(m_ptrs, m_szs, 1, 0, CU_STREAM_PER_THREAD));
  const int r_mdisc_st = int(cuMemDiscardBatchAsync(m_ptrs, m_szs, 1, 0, st));
  const int r_mdisc_dev = int(cuMemDiscardBatchAsync(dev_ptrs, m_szs, 1, 0, st));

  const int r_mdpref_null = int(cuMemDiscardAndPrefetchBatchAsync(m_ptrs, m_szs, 1, &m_loc, m_idx, 1, 0, nullptr));
  const int r_mdpref_st = int(cuMemDiscardAndPrefetchBatchAsync(m_ptrs, m_szs, 1, &m_loc, m_idx, 1, 0, st));

  void* rm_ptrs[1] = {reinterpret_cast<void*>(static_cast<uintptr_t>(d_managed))};
  cudaMemLocation rm_loc{};
  rm_loc.type = cudaMemLocationTypeDevice;
  rm_loc.id = 0;
  const int r_rmpref_null = int(cudaMemPrefetchBatchAsync(rm_ptrs, m_szs, 1, &rm_loc, m_idx, 1, 0, nullptr));
  const int r_rmpref_st = int(cudaMemPrefetchBatchAsync(rm_ptrs, m_szs, 1, &rm_loc, m_idx, 1, 0, rst));
  const int r_rmdisc_null = int(cudaMemDiscardBatchAsync(rm_ptrs, m_szs, 1, 0, nullptr));
  const int r_rmdisc_st = int(cudaMemDiscardBatchAsync(rm_ptrs, m_szs, 1, 0, rst));
  const int r_rmdpref_null = int(cudaMemDiscardAndPrefetchBatchAsync(rm_ptrs, m_szs, 1, &rm_loc, m_idx, 1, 0, nullptr));
  const int r_rmdpref_st = int(cudaMemDiscardAndPrefetchBatchAsync(rm_ptrs, m_szs, 1, &rm_loc, m_idx, 1, 0, rst));
  (void)cuStreamSynchronize(st);

  std::printf("mops_cu pref=%d,%d,%d,%d disc=%d,%d,%d,%d dpref=%d,%d\n",
              r_mpref_null, r_mpref_pt, r_mpref_st, r_mpref_dev,
              r_mdisc_null, r_mdisc_pt, r_mdisc_st, r_mdisc_dev,
              r_mdpref_null, r_mdpref_st);
  std::printf("mops_rt pref=%d,%d disc=%d,%d dpref=%d,%d\n",
              r_rmpref_null, r_rmpref_st, r_rmdisc_null, r_rmdisc_st, r_rmdpref_null, r_rmdpref_st);

  (void)cuStreamDestroy(st);
  (void)cuMemFree(d_b1);
  (void)cuMemFree(d_b2);
  (void)cuMemFree(d_src);
  (void)cuMemFree(d_dst);
  (void)cuMemFree(d_ipc);
  (void)cuMemFree(d_managed);
  (void)cuMemFreeHost(h_pin);
  (void)cuCtxDestroy(ctx);
  return 0;
}
