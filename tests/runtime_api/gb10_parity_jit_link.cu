#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unistd.h>

#include "own_folder.h"

static __device__ uint32_t g_gparam_sym[16];

namespace {
struct Acc {
  uint32_t v;
};

void CUDA_CB cb_add1(void* p) { static_cast<Acc*>(p)->v += 1u; }
void CUDA_CB cb_add10(void* p) { static_cast<Acc*>(p)->v += 10u; }
void CUDA_CB cb_add100(void* p) { static_cast<Acc*>(p)->v += 100u; }

void write_text_file(const char* path, const char* text) {
  if (FILE* f = std::fopen(path, "wb")) {
    std::fwrite(text, 1, std::strlen(text), f);
    std::fclose(f);
  }
}
}  // namespace

int main(int argc, char** argv) {
  const OwnFolder folder(argc, argv);
  CUdevice dev = 0;
  CUcontext ctx = nullptr;
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&dev, 0) != CUDA_SUCCESS ||
      cuCtxCreate(&ctx, nullptr, 0, dev) != CUDA_SUCCESS) {
    return 1;
  }
  CUstream st = nullptr;
  if (cuStreamCreate(&st, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) return 2;
  cudaStream_t rst = reinterpret_cast<cudaStream_t>(st);

  // 1. JIT Linker cuLinkAddFile_v2 (valid PTX file, missing file 301, invalid PTX) + cuFuncSetSharedSize
  const char* ptx_ok =
      ".version 8.5\n"
      ".target sm_90\n"
      ".address_size 64\n"
      ".visible .entry noop_k(.param .u32 a) {\n"
      "  ret;\n"
      "}\n";
  const std::string ok_file = folder.file("ok.ptx"), bad_file = folder.file("bad.ptx"), miss_file = folder.file("does_not_exist.ptx");
  const char* f_ok = ok_file.c_str();
  const char* f_bad = bad_file.c_str();
  const char* f_miss = miss_file.c_str();
  write_text_file(f_ok, ptx_ok);
  write_text_file(f_bad, "not valid ptx @@@");
  folder.written();

  CUlinkState ls = nullptr;
  (void)cuLinkCreate(0, nullptr, nullptr, &ls);
  const int r_link_miss = int(cuLinkAddFile(ls, CU_JIT_INPUT_PTX, f_miss, 0, nullptr, nullptr));
  const int r_link_bad = int(cuLinkAddFile(ls, CU_JIT_INPUT_PTX, f_bad, 0, nullptr, nullptr));
  const int r_link_ok = int(cuLinkAddFile(ls, CU_JIT_INPUT_PTX, f_ok, 0, nullptr, nullptr));
  void* cubin = nullptr;
  size_t cubin_sz = 0;
  const int r_link_comp = int(cuLinkComplete(ls, &cubin, &cubin_sz));
  CUmodule mod = nullptr;
  CUfunction fn = nullptr;
  const int r_mod_load = (r_link_comp == 0 && cubin) ? int(cuModuleLoadData(&mod, cubin)) : -1;
  const int r_get_fn = (r_mod_load == 0) ? int(cuModuleGetFunction(&fn, mod, "noop_k")) : -1;
  const int r_set_shm_ok = (r_get_fn == 0) ? int(cuFuncSetSharedSize(fn, 1024)) : -1;
  const int r_set_shm_big = (r_get_fn == 0) ? int(cuFuncSetSharedSize(fn, 200000)) : -1;
  const int r_set_shm_null = int(cuFuncSetSharedSize(nullptr, 1024));
  const int r_link_after = int(cuLinkAddFile(ls, CU_JIT_INPUT_PTX, f_ok, 0, nullptr, nullptr));
  if (mod) (void)cuModuleUnload(mod);
  (void)cuLinkDestroy(ls);
  (void)unlink(f_ok);
  (void)unlink(f_bad);
  std::printf("jit link=%d,%d,%d,%d,%d mod=%d,%d shm=%d,%d,%d\n",
              r_link_miss, r_link_bad, r_link_ok, r_link_comp, r_link_after,
              r_mod_load, r_get_fn, r_set_shm_ok, r_set_shm_big, r_set_shm_null);

  // 2. Driver Graph Node Params (Host, Memcpy, Memset, MemAlloc/Free, BatchMemOp, Generic NodeSetParams, ExtSem, InstantiateWithParams)
  CUdeviceptr d_a = 0, d_b = 0, d_c = 0;
  if (cuMemAlloc(&d_a, 64) != CUDA_SUCCESS || cuMemAlloc(&d_b, 64) != CUDA_SUCCESS ||
      cuMemAlloc(&d_c, 64) != CUDA_SUCCESS) {
    return 3;
  }
  (void)cuMemsetD32(d_a, 0x11111111u, 16);
  (void)cuMemsetD32(d_b, 0x22222222u, 16);
  (void)cuMemsetD32(d_c, 0x00000000u, 16);

  CUgraph g = nullptr;
  (void)cuGraphCreate(&g, 0);
  Acc acc{0u};
  CUDA_HOST_NODE_PARAMS hp{cb_add1, &acc};
  CUgraphNode n_host = nullptr;
  (void)cuGraphAddHostNode(&n_host, g, nullptr, 0, &hp);
  CUDA_HOST_NODE_PARAMS hp_got{};
  const int r_cu_hg = int(cuGraphHostNodeGetParams(n_host, &hp_got));

  CUDA_MEMCPY3D mcp{};
  mcp.srcMemoryType = CU_MEMORYTYPE_DEVICE;
  mcp.srcDevice = d_a;
  mcp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  mcp.dstDevice = d_c;
  mcp.WidthInBytes = 16;
  mcp.Height = 1;
  mcp.Depth = 1;
  CUgraphNode n_mc = nullptr;
  (void)cuGraphAddMemcpyNode(&n_mc, g, &n_host, 1, &mcp, ctx);
  CUDA_MEMCPY3D mcp_got{};
  const int r_cu_mcg = int(cuGraphMemcpyNodeGetParams(n_mc, &mcp_got));
  mcp.srcDevice = d_b;
  const int r_cu_mcs = int(cuGraphMemcpyNodeSetParams(n_mc, &mcp));

  CUDA_MEMSET_NODE_PARAMS msp{};
  msp.dst = d_c + 16;
  msp.value = 0x33333333u;
  msp.elementSize = 4;
  msp.width = 4;
  msp.height = 1;
  CUgraphNode n_ms = nullptr;
  (void)cuGraphAddMemsetNode(&n_ms, g, &n_mc, 1, &msp, ctx);
  CUDA_MEMSET_NODE_PARAMS msp_got{};
  const int r_cu_msg = int(cuGraphMemsetNodeGetParams(n_ms, &msp_got));
  msp.value = 0x44444444u;
  const int r_cu_mss = int(cuGraphMemsetNodeSetParams(n_ms, &msp));

  CUDA_MEM_ALLOC_NODE_PARAMS map{};
  map.poolProps.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
  map.poolProps.handleTypes = CU_MEM_HANDLE_TYPE_NONE;
  map.poolProps.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  map.poolProps.location.id = 0;
  map.bytesize = 4096;
  CUgraphNode n_ma = nullptr, n_mf = nullptr;
  (void)cuGraphAddMemAllocNode(&n_ma, g, &n_ms, 1, &map);
  (void)cuGraphAddMemFreeNode(&n_mf, g, &n_ma, 1, map.dptr);
  CUDA_MEM_ALLOC_NODE_PARAMS map_got{};
  CUdeviceptr mf_got = 0;
  const int r_cu_mag = int(cuGraphMemAllocNodeGetParams(n_ma, &map_got));
  const int r_cu_mfg = int(cuGraphMemFreeNodeGetParams(n_mf, &mf_got));

  CUgraphNode n_gen = nullptr;
  CUgraphNodeParams gnp{};
  gnp.type = CU_GRAPH_NODE_TYPE_HOST;
  gnp.host.fn = cb_add1;
  gnp.host.userData = &acc;
  (void)cuGraphAddNode(&n_gen, g, &n_mf, nullptr, 1, &gnp);
  gnp.host.fn = cb_add10;
  const int r_cu_nsp = int(cuGraphNodeSetParams(n_gen, &gnp));

  CUDA_GRAPH_INSTANTIATE_PARAMS ip{};
  CUgraphExec exec = nullptr;
  const int r_inst_p = int(cuGraphInstantiateWithParams(&exec, g, &ip));
  (void)cuGraphLaunch(exec, st);
  (void)cuStreamSynchronize(st);
  const uint32_t acc1 = acc.v;
  uint32_t w0 = 0, w4 = 0;
  (void)cuMemcpyDtoH(&w0, d_c, 4);
  (void)cuMemcpyDtoH(&w4, d_c + 16, 4);

  // ExecSetParams on Host, Memcpy, Memset, Generic Node
  CUDA_HOST_NODE_PARAMS hp2{cb_add100, &acc};
  const int r_cu_ehs = int(cuGraphExecHostNodeSetParams(exec, n_host, &hp2));
  mcp.srcDevice = d_a;
  const int r_cu_emcs = int(cuGraphExecMemcpyNodeSetParams(exec, n_mc, &mcp, ctx));
  msp.value = 0x55555555u;
  const int r_cu_emss = int(cuGraphExecMemsetNodeSetParams(exec, n_ms, &msp, ctx));
  gnp.host.fn = cb_add100;
  const int r_cu_ensp = int(cuGraphExecNodeSetParams(exec, n_gen, &gnp));
  (void)cuGraphLaunch(exec, st);
  (void)cuStreamSynchronize(st);
  const uint32_t acc2 = acc.v;
  uint32_t w0_2 = 0, w4_2 = 0;
  (void)cuMemcpyDtoH(&w0_2, d_c, 4);
  (void)cuMemcpyDtoH(&w4_2, d_c + 16, 4);

  // Adversarial type-mismatch checks on GetParams / SetParams / ExecNodeSetParams
  CUDA_HOST_NODE_PARAMS hp_wrong{};
  const int r_cu_hg_wrong = int(cuGraphHostNodeGetParams(n_mc, &hp_wrong));
  CUgraphNodeParams gnp_wrong{};
  gnp_wrong.type = CU_GRAPH_NODE_TYPE_EMPTY;
  const int r_cu_nsp_wrong = int(cuGraphNodeSetParams(n_gen, &gnp_wrong));
  const int r_cu_ensp_wrong = int(cuGraphExecNodeSetParams(exec, n_gen, &gnp_wrong));

  // BatchMemOp + ExternalSemaphore null/invalid-node Get/Set/ExecSet
  CUDA_BATCH_MEM_OP_NODE_PARAMS bmop{};
  CUDA_EXT_SEM_SIGNAL_NODE_PARAMS ess{};
  CUDA_EXT_SEM_WAIT_NODE_PARAMS esw{};
  const int r_cu_bmg = int(cuGraphBatchMemOpNodeGetParams(nullptr, &bmop));
  const int r_cu_bms = int(cuGraphBatchMemOpNodeSetParams(nullptr, &bmop));
  const int r_cu_ebms = int(cuGraphExecBatchMemOpNodeSetParams(exec, nullptr, &bmop));
  const int r_cu_esg = int(cuGraphExternalSemaphoresSignalNodeGetParams(nullptr, &ess));
  const int r_cu_ess = int(cuGraphExternalSemaphoresSignalNodeSetParams(nullptr, &ess));
  const int r_cu_eess = int(cuGraphExecExternalSemaphoresSignalNodeSetParams(exec, nullptr, &ess));
  const int r_cu_ewg = int(cuGraphExternalSemaphoresWaitNodeGetParams(nullptr, &esw));
  const int r_cu_ews = int(cuGraphExternalSemaphoresWaitNodeSetParams(nullptr, &esw));
  const int r_cu_eews = int(cuGraphExecExternalSemaphoresWaitNodeSetParams(exec, nullptr, &esw));
  std::printf("cu_gp g=%d,%d,%d,%d,%d,%d s=%d,%d,%d inst=%d ex=%d,%d,%d,%d v=%u,%u,%08x,%08x,%08x,%08x mis=%d,%d,%d err=%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
              r_cu_hg, r_cu_mcg, r_cu_msg, r_cu_mag, r_cu_mfg, (mf_got == map.dptr ? 1 : 0),
              r_cu_mcs, r_cu_mss, r_cu_nsp, r_inst_p,
              r_cu_ehs, r_cu_emcs, r_cu_emss, r_cu_ensp,
              acc1, acc2, w0, w4, w0_2, w4_2,
              r_cu_hg_wrong, r_cu_nsp_wrong, r_cu_ensp_wrong,
              r_cu_bmg, r_cu_bms, r_cu_ebms, r_cu_esg, r_cu_ess, r_cu_eess, r_cu_ewg, r_cu_ews, r_cu_eews);

  // 3. Runtime Graph Node Params (Host, Memcpy/1D/Symbol, Memset, MemAlloc/Free, ChildGraph, Generic NodeSetParams, ExtSem)
  cudaGraph_t rg = nullptr, rchild1 = nullptr, rchild2 = nullptr;
  (void)cudaGraphCreate(&rg, 0);
  (void)cudaGraphCreate(&rchild1, 0);
  (void)cudaGraphCreate(&rchild2, 0);
  Acc racc{0u};
  cudaHostNodeParams rhp1{cb_add1, &racc}, rhp2{cb_add10, &racc}, rhp3{cb_add100, &racc};
  cudaGraphNode_t rn_ch1 = nullptr, rn_ch2 = nullptr;
  (void)cudaGraphAddHostNode(&rn_ch1, rchild1, nullptr, 0, &rhp1);
  (void)cudaGraphAddHostNode(&rn_ch2, rchild2, nullptr, 0, &rhp3);

  cudaGraphNode_t rn_h = nullptr, rn_mc = nullptr, rn_mc1d = nullptr, rn_sym_to = nullptr, rn_sym_from = nullptr;
  cudaGraphNode_t rn_ms = nullptr, rn_ma = nullptr, rn_mf = nullptr, rn_child = nullptr, rn_gen = nullptr;
  (void)cudaGraphAddHostNode(&rn_h, rg, nullptr, 0, &rhp1);
  cudaHostNodeParams rhp_got{};
  const int r_rt_hg = int(cudaGraphHostNodeGetParams(rn_h, &rhp_got));
  const int r_rt_hs = int(cudaGraphHostNodeSetParams(rn_h, &rhp2));

  void* ra = reinterpret_cast<void*>(static_cast<uintptr_t>(d_a));
  void* rb = reinterpret_cast<void*>(static_cast<uintptr_t>(d_b));
  void* rc = reinterpret_cast<void*>(static_cast<uintptr_t>(d_c));
  cudaMemcpy3DParms rmcp{};
  rmcp.srcPtr = make_cudaPitchedPtr(ra, 16, 16, 1);
  rmcp.dstPtr = make_cudaPitchedPtr(rc, 16, 16, 1);
  rmcp.extent = make_cudaExtent(16, 1, 1);
  rmcp.kind = cudaMemcpyDeviceToDevice;
  (void)cudaGraphAddMemcpyNode(&rn_mc, rg, &rn_h, 1, &rmcp);
  cudaMemcpy3DParms rmcp_got{};
  const int r_rt_mcg = int(cudaGraphMemcpyNodeGetParams(rn_mc, &rmcp_got));
  rmcp.srcPtr = make_cudaPitchedPtr(rb, 16, 16, 1);
  const int r_rt_mcs = int(cudaGraphMemcpyNodeSetParams(rn_mc, &rmcp));

  (void)cudaGraphAddMemcpyNode1D(&rn_mc1d, rg, &rn_mc, 1, rc, ra, 16, cudaMemcpyDeviceToDevice);
  const int r_rt_mc1ds = int(cudaGraphMemcpyNodeSetParams1D(rn_mc1d, rc, rb, 16, cudaMemcpyDeviceToDevice));

  uint32_t h_sym_in[4] = {0xaaaa0001u, 0xaaaa0002u, 0xaaaa0003u, 0xaaaa0004u};
  uint32_t h_sym_in2[4] = {0xbbbb0001u, 0xbbbb0002u, 0xbbbb0003u, 0xbbbb0004u};
  uint32_t h_sym_out[4] = {}, h_sym_out2[4] = {};
  (void)cudaGraphAddMemcpyNodeToSymbol(&rn_sym_to, rg, &rn_mc1d, 1, g_gparam_sym, h_sym_in, 16, 0, cudaMemcpyHostToDevice);
  const int r_rt_sto = int(cudaGraphMemcpyNodeSetParamsToSymbol(rn_sym_to, g_gparam_sym, h_sym_in, 16, 0, cudaMemcpyHostToDevice));
  (void)cudaGraphAddMemcpyNodeFromSymbol(&rn_sym_from, rg, &rn_sym_to, 1, h_sym_out, g_gparam_sym, 16, 0, cudaMemcpyDeviceToHost);
  const int r_rt_sfr = int(cudaGraphMemcpyNodeSetParamsFromSymbol(rn_sym_from, h_sym_out, g_gparam_sym, 16, 0, cudaMemcpyDeviceToHost));

  cudaMemsetParams rmsp{};
  rmsp.dst = static_cast<uint8_t*>(rc) + 32;
  rmsp.value = 0x66666666u;
  rmsp.elementSize = 4;
  rmsp.width = 4;
  rmsp.height = 1;
  (void)cudaGraphAddMemsetNode(&rn_ms, rg, &rn_sym_from, 1, &rmsp);
  cudaMemsetParams rmsp_got{};
  const int r_rt_msg = int(cudaGraphMemsetNodeGetParams(rn_ms, &rmsp_got));

  cudaMemAllocNodeParams rmap{};
  rmap.poolProps.allocType = cudaMemAllocationTypePinned;
  rmap.poolProps.handleTypes = cudaMemHandleTypeNone;
  rmap.poolProps.location.type = cudaMemLocationTypeDevice;
  rmap.poolProps.location.id = 0;
  rmap.bytesize = 4096;
  (void)cudaGraphAddMemAllocNode(&rn_ma, rg, &rn_ms, 1, &rmap);
  (void)cudaGraphAddMemFreeNode(&rn_mf, rg, &rn_ma, 1, rmap.dptr);
  cudaMemAllocNodeParams rmap_got{};
  void* rmf_got = nullptr;
  const int r_rt_mag = int(cudaGraphMemAllocNodeGetParams(rn_ma, &rmap_got));
  const int r_rt_mfg = int(cudaGraphMemFreeNodeGetParams(rn_mf, &rmf_got));

  (void)cudaGraphAddChildGraphNode(&rn_child, rg, &rn_mf, 1, rchild1);
  cudaGraphNodeParams rgnp{};
  rgnp.type = cudaGraphNodeTypeHost;
  rgnp.host.fn = cb_add1;
  rgnp.host.userData = &racc;
  (void)cudaGraphAddNode(&rn_gen, rg, &rn_child, nullptr, 1, &rgnp);
  rgnp.host.fn = cb_add10;
  const int r_rt_nsp = int(cudaGraphNodeSetParams(rn_gen, &rgnp));

  cudaGraphExec_t rexec = nullptr;
  (void)cudaGraphInstantiate(&rexec, rg, 0);
  (void)cudaGraphLaunch(rexec, rst);
  (void)cudaStreamSynchronize(rst);
  const uint32_t racc1 = racc.v;
  const uint32_t sym_w1 = h_sym_out[0];

  const int r_rt_ehs = int(cudaGraphExecHostNodeSetParams(rexec, rn_h, &rhp3));
  rmcp.srcPtr = make_cudaPitchedPtr(ra, 16, 16, 1);
  const int r_rt_emcs = int(cudaGraphExecMemcpyNodeSetParams(rexec, rn_mc, &rmcp));
  const int r_rt_emc1ds = int(cudaGraphExecMemcpyNodeSetParams1D(rexec, rn_mc1d, rc, ra, 16, cudaMemcpyDeviceToDevice));
  const int r_rt_esto = int(cudaGraphExecMemcpyNodeSetParamsToSymbol(rexec, rn_sym_to, g_gparam_sym, h_sym_in2, 16, 0, cudaMemcpyHostToDevice));
  const int r_rt_esfr = int(cudaGraphExecMemcpyNodeSetParamsFromSymbol(rexec, rn_sym_from, h_sym_out2, g_gparam_sym, 16, 0, cudaMemcpyDeviceToHost));
  const int r_rt_ech = int(cudaGraphExecChildGraphNodeSetParams(rexec, rn_child, rchild2));
  rgnp.host.fn = cb_add100;
  const int r_rt_ensp = int(cudaGraphExecNodeSetParams(rexec, rn_gen, &rgnp));
  (void)cudaGraphLaunch(rexec, rst);
  (void)cudaStreamSynchronize(rst);
  const uint32_t racc2 = racc.v;
  const uint32_t sym_w2 = h_sym_out2[0];

  cudaExternalSemaphoreSignalNodeParams ress{};
  cudaExternalSemaphoreWaitNodeParams resw{};
  const int r_rt_esg = int(cudaGraphExternalSemaphoresSignalNodeGetParams(nullptr, &ress));
  const int r_rt_ess = int(cudaGraphExternalSemaphoresSignalNodeSetParams(nullptr, &ress));
  const int r_rt_eess = int(cudaGraphExecExternalSemaphoresSignalNodeSetParams(rexec, nullptr, &ress));
  const int r_rt_ewg = int(cudaGraphExternalSemaphoresWaitNodeGetParams(nullptr, &resw));
  const int r_rt_ews = int(cudaGraphExternalSemaphoresWaitNodeSetParams(nullptr, &resw));
  const int r_rt_eews = int(cudaGraphExecExternalSemaphoresWaitNodeSetParams(rexec, nullptr, &resw));
  std::printf("rt_gp g=%d,%d,%d,%d,%d,%d s=%d,%d,%d,%d,%d,%d ex=%d,%d,%d,%d,%d,%d,%d v=%u,%u,%08x,%08x err=%d,%d,%d,%d,%d,%d\n",
              r_rt_hg, r_rt_mcg, r_rt_msg, r_rt_mag, r_rt_mfg, (rmf_got == rmap.dptr ? 1 : 0),
              r_rt_hs, r_rt_mcs, r_rt_mc1ds, r_rt_sto, r_rt_sfr, r_rt_nsp,
              r_rt_ehs, r_rt_emcs, r_rt_emc1ds, r_rt_esto, r_rt_esfr, r_rt_ech, r_rt_ensp,
              racc1, racc2, sym_w1, sym_w2,
              r_rt_esg, r_rt_ess, r_rt_eess, r_rt_ewg, r_rt_ews, r_rt_eews);

  (void)cudaGraphExecDestroy(rexec);
  (void)cudaGraphDestroy(rchild2);
  (void)cudaGraphDestroy(rchild1);
  (void)cudaGraphDestroy(rg);
  (void)cuGraphExecDestroy(exec);
  (void)cuGraphDestroy(g);
  (void)cuMemFree(d_a);
  (void)cuMemFree(d_b);
  (void)cuMemFree(d_c);
  (void)cuStreamDestroy(st);
  (void)cuCtxDestroy(ctx);
  return 0;
}
