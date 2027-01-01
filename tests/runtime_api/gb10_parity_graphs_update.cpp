#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unistd.h>
#include <vector>

#include "own_folder.h"

namespace {
struct HostAcc {
  uint32_t sum;
  uint32_t calls;
};

void CUDA_CB host_add(void* userData) {
  auto* acc = static_cast<HostAcc*>(userData);
  acc->sum += 10u;
  acc->calls += 1u;
}

void CUDA_CB host_add_100(void* userData) {
  auto* acc = static_cast<HostAcc*>(userData);
  acc->sum += 100u;
  acc->calls += 1u;
}

struct ObjState {
  int destroyed;
};

void CUDA_CB obj_destroy(void* ptr) {
  static_cast<ObjState*>(ptr)->destroyed += 1;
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

  // 1. Driver Graph topology, introspection, edge mutation, cycle rejection, DestroyNode
  CUgraph g = nullptr;
  if (cuGraphCreate(&g, 0) != CUDA_SUCCESS) return 3;
  CUgraphNode n_empty = nullptr, n_host = nullptr, n_gen = nullptr, n_temp = nullptr;
  const int r_add_empty = int(cuGraphAddEmptyNode(&n_empty, g, nullptr, 0));

  HostAcc acc1{0u, 0u};
  CUDA_HOST_NODE_PARAMS hp1{};
  hp1.fn = host_add;
  hp1.userData = &acc1;
  const int r_add_host = int(cuGraphAddHostNode(&n_host, g, &n_empty, 1, &hp1));

  CUgraphNodeParams np{};
  np.type = CU_GRAPH_NODE_TYPE_EMPTY;
  const int r_add_node = int(cuGraphAddNode(&n_gen, g, &n_host, nullptr, 1, &np));
  (void)cuGraphAddEmptyNode(&n_temp, g, &n_gen, 1);

  // Cycle semantics: adding n_gen -> n_empty creates a cycle; instantiate rejects it; removing restores DAG
  const int r_dep_cycle = int(cuGraphAddDependencies(g, &n_gen, &n_empty, nullptr, 1));
  CUgraphExec exec_cyc = nullptr;
  const int r_inst_cycle = int(cuGraphInstantiate(&exec_cyc, g, 0));
  if (exec_cyc) (void)cuGraphExecDestroy(exec_cyc);
  const int r_dep_rm_cyc = int(cuGraphRemoveDependencies(g, &n_gen, &n_empty, nullptr, 1));
  // Valid extra dependency: n_empty -> n_gen, then remove it, then remove again (missing)
  const int r_dep_add = int(cuGraphAddDependencies(g, &n_empty, &n_gen, nullptr, 1));
  const int r_dep_rm = int(cuGraphRemoveDependencies(g, &n_empty, &n_gen, nullptr, 1));
  const int r_dep_rm_missing = int(cuGraphRemoveDependencies(g, &n_empty, &n_gen, nullptr, 1));

  // Destroy n_temp and inspect counts
  const int r_destroy_node = int(cuGraphDestroyNode(n_temp));
  size_t num_nodes = 0, num_roots = 0, num_edges = 0, num_deps = 0, num_depnts = 0;
  const int r_get_nodes = int(cuGraphGetNodes(g, nullptr, &num_nodes));
  const int r_get_roots = int(cuGraphGetRootNodes(g, nullptr, &num_roots));
  const int r_get_edges = int(cuGraphGetEdges(g, nullptr, nullptr, nullptr, &num_edges));
  const int r_n_deps = int(cuGraphNodeGetDependencies(n_host, nullptr, nullptr, &num_deps));
  const int r_n_depnts = int(cuGraphNodeGetDependentNodes(n_host, nullptr, nullptr, &num_depnts));
  CUgraphNodeType n_type = CU_GRAPH_NODE_TYPE_EMPTY;
  const int r_n_type = int(cuGraphNodeGetType(n_host, &n_type));
  std::printf("topo add=%d,%d,%d cyc=%d,%d,%d dep=%d,%d,%d dest=%d cnt=%zu,%zu,%zu,%zu,%zu type=%d,%d\n",
              r_add_empty, r_add_host, r_add_node, r_dep_cycle, r_inst_cycle, r_dep_rm_cyc,
              r_dep_add, r_dep_rm, r_dep_rm_missing,
              r_destroy_node, num_nodes, num_roots, num_edges, num_deps, num_depnts, r_n_type, int(n_type));

  // 2. Child graph, clone isolation, NodeFindInClone, NodeSetEnabled skip-on-replay, ExecUpdate, Upload
  CUgraph child = nullptr;
  (void)cuGraphCreate(&child, 0);
  HostAcc child_acc{0u, 0u};
  CUDA_HOST_NODE_PARAMS chp{};
  chp.fn = host_add;
  chp.userData = &child_acc;
  CUgraphNode n_child_inner = nullptr;
  (void)cuGraphAddHostNode(&n_child_inner, child, nullptr, 0, &chp);

  CUgraphNode n_child = nullptr;
  const int r_add_child = int(cuGraphAddChildGraphNode(&n_child, g, &n_gen, 1, child));
  CUgraph embedded_child = nullptr;
  const int r_get_child = int(cuGraphChildGraphNodeGetGraph(n_child, &embedded_child));
  const int child_cloned_distinct = (embedded_child != nullptr && embedded_child != child) ? 1 : 0;

  // Add a Memset node so we can test NodeSetEnabled/GetEnabled on BOTH host node (invalid=1) and memset node (valid=0 + skip-on-replay)
  CUdeviceptr d_ms = 0;
  if (cuMemAlloc(&d_ms, 16) != CUDA_SUCCESS) return 31;
  (void)cuMemsetD32(d_ms, 0x11111111u, 4);
  CUDA_MEMSET_NODE_PARAMS msp{};
  msp.dst = d_ms;
  msp.value = 0x22222222u;
  msp.elementSize = 4;
  msp.width = 4;
  msp.height = 1;
  CUgraphNode n_memset = nullptr;
  (void)cuGraphAddMemsetNode(&n_memset, g, &n_child, 1, &msp, ctx);

  // Clone g and find n_host in clone
  CUgraph g_clone = nullptr;
  const int r_clone = int(cuGraphClone(&g_clone, g));
  CUgraphNode n_host_clone = nullptr;
  const int r_find_clone = int(cuGraphNodeFindInClone(&n_host_clone, n_host, g_clone));
  const int clone_distinct = (n_host_clone != nullptr && n_host_clone != n_host) ? 1 : 0;

  // Instantiate g, query flags, upload, launch, then test disable/enable skip-on-replay
  CUgraphExec exec = nullptr;
  if (cuGraphInstantiate(&exec, g, 0) != CUDA_SUCCESS) return 4;
  cuuint64_t exec_flags = 999;
  const int r_exec_flags = int(cuGraphExecGetFlags(exec, &exec_flags));
  const int r_upload = int(cuGraphUpload(exec, st));
  (void)cuGraphLaunch(exec, st);
  (void)cuStreamSynchronize(st);
  const uint32_t sum_run1 = acc1.sum + child_acc.sum;
  uint32_t ms_val1 = 0, ms_val_dis = 0, ms_val_re = 0;
  (void)cuMemcpyDtoH(&ms_val1, d_ms, 4);

  // Host node cannot be disabled (1); Memset node CAN be disabled (0) and skips execution on replay
  unsigned int en_host = 99, en_before = 99, en_after = 99;
  const int r_en_host = int(cuGraphNodeSetEnabled(exec, n_host, 0));
  const int r_en_get_host = int(cuGraphNodeGetEnabled(exec, n_host, &en_host));
  const int r_en_get1 = int(cuGraphNodeGetEnabled(exec, n_memset, &en_before));
  const int r_en_dis = int(cuGraphNodeSetEnabled(exec, n_memset, 0));
  const int r_en_get2 = int(cuGraphNodeGetEnabled(exec, n_memset, &en_after));
  (void)cuMemsetD32(d_ms, 0x33333333u, 4);
  (void)cuGraphLaunch(exec, st);
  (void)cuStreamSynchronize(st);
  const uint32_t sum_disabled = acc1.sum + child_acc.sum;
  (void)cuMemcpyDtoH(&ms_val_dis, d_ms, 4);
  const int r_en_re = int(cuGraphNodeSetEnabled(exec, n_memset, 1));
  (void)cuGraphLaunch(exec, st);
  (void)cuStreamSynchronize(st);
  (void)cuMemcpyDtoH(&ms_val_re, d_ms, 4);

  // Update child graph node params via cuGraphExecChildGraphNodeSetParams (swap child fn to +100)
  CUgraph child2 = nullptr;
  (void)cuGraphCreate(&child2, 0);
  CUDA_HOST_NODE_PARAMS chp2{};
  chp2.fn = host_add_100;
  chp2.userData = &child_acc;
  CUgraphNode n_child2_inner = nullptr;
  (void)cuGraphAddHostNode(&n_child2_inner, child2, nullptr, 0, &chp2);
  const int r_child_set = int(cuGraphExecChildGraphNodeSetParams(exec, n_child, child2));
  (void)cuGraphLaunch(exec, st);
  (void)cuStreamSynchronize(st);
  const uint32_t sum_after_child_set = acc1.sum + child_acc.sum;

  // cuGraphExecUpdate_v2: (a) valid param update on clone, (b) topology change (extra node)
  CUDA_HOST_NODE_PARAMS hp_clone_new{};
  hp_clone_new.fn = host_add_100;
  hp_clone_new.userData = &acc1;
  (void)cuGraphHostNodeSetParams(n_host_clone, &hp_clone_new);
  CUgraphExecUpdateResultInfo upd_ok{};
  const int r_upd_ok = int(cuGraphExecUpdate(exec, g_clone, &upd_ok));
  (void)cuGraphLaunch(exec, st);
  (void)cuStreamSynchronize(st);
  const uint32_t sum_after_upd = acc1.sum + child_acc.sum;

  CUgraphNode n_extra = nullptr;
  (void)cuGraphAddEmptyNode(&n_extra, g_clone, nullptr, 0);
  CUgraphExecUpdateResultInfo upd_topo{};
  const int r_upd_topo = int(cuGraphExecUpdate(exec, g_clone, &upd_topo));

  std::printf("child_upd child=%d,%d,%d clone=%d,%d,%d fl=%d,%llu up=%d enh=%d,%d en=%d,%u,%d,%d,%u,%d ms=%08x,%08x,%08x cset=%d upd=%d,%d,%d,%d sums=%u,%u,%u,%u\n",
              r_add_child, r_get_child, child_cloned_distinct, r_clone, r_find_clone, clone_distinct,
              r_exec_flags, static_cast<unsigned long long>(exec_flags), r_upload,
              r_en_host, r_en_get_host, r_en_get1, en_before, r_en_dis, r_en_get2, en_after, r_en_re,
              ms_val1, ms_val_dis, ms_val_re,
              r_child_set, r_upd_ok, int(upd_ok.result), r_upd_topo, int(upd_topo.result),
              sum_run1, sum_disabled, sum_after_child_set, sum_after_upd);

  // 3. MemAlloc / MemFree graph nodes + Device Graph Mem Attributes + Trim
  CUgraph gm = nullptr;
  (void)cuGraphCreate(&gm, 0);
  CUDA_MEM_ALLOC_NODE_PARAMS map{};
  map.poolProps.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
  map.poolProps.handleTypes = CU_MEM_HANDLE_TYPE_NONE;
  map.poolProps.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  map.poolProps.location.id = 0;
  map.bytesize = 4096;
  CUgraphNode n_alloc = nullptr, n_free = nullptr;
  const int r_add_alloc = int(cuGraphAddMemAllocNode(&n_alloc, gm, nullptr, 0, &map));
  const int alloc_ptr_nz = (map.dptr != 0) ? 1 : 0;
  const int r_add_free = int(cuGraphAddMemFreeNode(&n_free, gm, &n_alloc, 1, map.dptr));
  CUgraphExec exec_m = nullptr;
  const int r_inst_m = int(cuGraphInstantiate(&exec_m, gm, 0));
  const int r_launch_m = (r_inst_m == 0) ? int(cuGraphLaunch(exec_m, st)) : -1;
  (void)cuStreamSynchronize(st);
  cuuint64_t mem_used = 999, mem_high = 999, zero = 0;
  const int r_gm_get1 = int(cuDeviceGetGraphMemAttribute(dev, CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT, &mem_used));
  const int r_gm_set = int(cuDeviceSetGraphMemAttribute(dev, CU_GRAPH_MEM_ATTR_USED_MEM_HIGH, &zero));
  const int r_gm_get2 = int(cuDeviceGetGraphMemAttribute(dev, CU_GRAPH_MEM_ATTR_USED_MEM_HIGH, &mem_high));
  const int r_gm_trim = int(cuDeviceGraphMemTrim(dev));
  std::printf("gmem alloc=%d,%d free=%d inst=%d launch=%d attr=%d,%d,%d trim=%d\n",
              r_add_alloc, alloc_ptr_nz, r_add_free, r_inst_m, r_launch_m,
              r_gm_get1, r_gm_set, r_gm_get2, r_gm_trim);

  // 4. DebugDotPrint, ConditionalHandleCreate, UserObjects, ExternalSemaphore graph nodes
  const std::string dot_file = folder.file("graph.dot");
  const char* dot_path = dot_file.c_str();
  const int r_dot = int(cuGraphDebugDotPrint(g, dot_path, 0));
  folder.written();
  int dot_nonempty = 0;
  if (FILE* f = std::fopen(dot_path, "rb")) {
    std::fseek(f, 0, SEEK_END);
    dot_nonempty = (std::ftell(f) > 0) ? 1 : 0;
    std::fclose(f);
  }
  (void)unlink(dot_path);

  CUgraphConditionalHandle cond_h = 0;
  const int r_cond = int(cuGraphConditionalHandleCreate(&cond_h, g, ctx, 0, CU_GRAPH_COND_ASSIGN_DEFAULT));

  ObjState ost{0};
  CUuserObject uo = nullptr;
  const int r_uo_badflag = int(cuUserObjectCreate(&uo, &ost, obj_destroy, 1, 0));
  const int r_uo_cr = int(cuUserObjectCreate(&uo, &ost, obj_destroy, 1, CU_USER_OBJECT_NO_DESTRUCTOR_SYNC));
  const int r_uo_ret = int(cuUserObjectRetain(uo, 1));
  const int r_g_uo_ret = int(cuGraphRetainUserObject(g, uo, 1, 0));
  const int r_g_uo_rel = int(cuGraphReleaseUserObject(g, uo, 1));
  const int r_uo_rel1 = int(cuUserObjectRelease(uo, 1));
  const int dest_mid = ost.destroyed;
  const int r_uo_rel2 = int(cuUserObjectRelease(uo, 1));
  const int dest_end = ost.destroyed;

  CUgraphNode n_es = nullptr;
  const int r_cu_es_sig = int(cuGraphAddExternalSemaphoresSignalNode(&n_es, g, nullptr, 0, nullptr));
  const int r_cu_es_wait = int(cuGraphAddExternalSemaphoresWaitNode(&n_es, g, nullptr, 0, nullptr));
  std::printf("misc dot=%d,%d cond=%d uo=%d,%d,%d,%d,%d,%d,%d dest=%d,%d es=%d,%d\n",
              r_dot, dot_nonempty, r_cond,
              r_uo_badflag, r_uo_cr, r_uo_ret, r_g_uo_ret, r_g_uo_rel, r_uo_rel1, r_uo_rel2,
              dest_mid, dest_end, r_cu_es_sig, r_cu_es_wait);

  // 5. Runtime Graph counterparts missing GB10 evidence
  cudaGraph_t rg = nullptr;
  (void)cudaGraphCreate(&rg, 0);
  cudaGraphNode_t rn1 = nullptr, rn2 = nullptr, rn3 = nullptr;
  cudaGraphNodeParams rnp{};
  rnp.type = cudaGraphNodeTypeEmpty;
  const int r_rt_addnode = int(cudaGraphAddNode(&rn1, rg, nullptr, nullptr, 0, &rnp));

  void* d_rt1 = nullptr;
  void* d_rt2 = nullptr;
  (void)cudaMalloc(&d_rt1, 64);
  (void)cudaMalloc(&d_rt2, 64);
  cudaMemcpy3DParms mcp{};
  mcp.srcPtr = cudaPitchedPtr{d_rt1, 64, 64, 1};
  mcp.dstPtr = cudaPitchedPtr{d_rt2, 64, 64, 1};
  mcp.extent = cudaExtent{64, 1, 1};
  mcp.kind = cudaMemcpyDeviceToDevice;
  const int r_rt_addmc = int(cudaGraphAddMemcpyNode(&rn2, rg, &rn1, 1, &mcp));

  size_t rt_roots = 0, rt_deps = 0, rt_depnts = 0;
  const int r_rt_roots = int(cudaGraphGetRootNodes(rg, nullptr, &rt_roots));
  const int r_rt_deps = int(cudaGraphNodeGetDependencies(rn2, nullptr, nullptr, &rt_deps));
  const int r_rt_depnts = int(cudaGraphNodeGetDependentNodes(rn1, nullptr, nullptr, &rt_depnts));
  cudaGraphNodeType rt_nt = cudaGraphNodeTypeEmpty;
  const int r_rt_ntype = int(cudaGraphNodeGetType(rn2, &rt_nt));
  cudaGraphExec_t rexec = nullptr;
  const int r_rt_inst = int(cudaGraphInstantiateWithFlags(&rexec, rg, 0));

  ObjState rost{0};
  cudaUserObject_t ruo = nullptr;
  (void)cudaUserObjectCreate(&ruo, &rost, obj_destroy, 1, cudaUserObjectNoDestructorSync);
  const int r_rt_uo_ret = int(cudaUserObjectRetain(ruo, 1));
  (void)cudaGraphRetainUserObject(rg, ruo, 1, 0);
  const int r_rt_g_uo_rel = int(cudaGraphReleaseUserObject(rg, ruo, 1));
  (void)cudaUserObjectRelease(ruo, 2);
  const int rt_dest = rost.destroyed;

  const int r_rt_es_sig = int(cudaGraphAddExternalSemaphoresSignalNode(&rn3, rg, nullptr, 0, nullptr));
  const int r_rt_es_wait = int(cudaGraphAddExternalSemaphoresWaitNode(&rn3, rg, nullptr, 0, nullptr));
  std::printf("rt add=%d,%d cnt=%d,%zu,%d,%zu,%d,%zu type=%d,%d inst=%d uo=%d,%d,%d es=%d,%d\n",
              r_rt_addnode, r_rt_addmc, r_rt_roots, rt_roots, r_rt_deps, rt_deps,
              r_rt_depnts, rt_depnts, r_rt_ntype, int(rt_nt), r_rt_inst,
              r_rt_uo_ret, r_rt_g_uo_rel, rt_dest, r_rt_es_sig, r_rt_es_wait);

  (void)cudaGraphExecDestroy(rexec);
  (void)cudaGraphDestroy(rg);
  (void)cudaFree(d_rt1);
  (void)cudaFree(d_rt2);
  if (exec_m) (void)cuGraphExecDestroy(exec_m);
  (void)cuGraphDestroy(gm);
  (void)cuGraphExecDestroy(exec);
  (void)cuGraphDestroy(g_clone);
  (void)cuGraphDestroy(child2);
  (void)cuGraphDestroy(child);
  (void)cuGraphDestroy(g);
  (void)cuMemFree(d_ms);
  (void)cuStreamDestroy(st);
  (void)cuCtxDestroy(ctx);
  return 0;
}
