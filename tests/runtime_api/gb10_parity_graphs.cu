/* Unchanged CUDA host + kernel parity test for PR 3:
 * CUDA Graphs (explicit DAG, child graph cloning, enable/disable, ExecUpdate,
 * MemAlloc/MemFree, UserObject, DebugDotPrint), multi-stream fork/join Stream Capture,
 * Driver Graphs + BatchMemOp nodes, Batch Memcpy, Atomic Capabilities, and Context Affinity.
 *
 * Compiled unchanged with nvcc -arch=sm_121a on NVIDIA GB10 and with the CPU emulator.
 */
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Minimal self-contained SHA-256 (FIPS 180-4) for bit-exact digest comparison. */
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
}  // namespace

__device__ uint32_t g_graph_sym[16];

__global__ void graph_mix_kernel(const uint32_t* a, const uint32_t* b, uint32_t* out, int n) {
  int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) {
    out[i] = (a[i] ^ (b[i] * 2654435761u)) + g_graph_sym[i & 15];
  }
}

struct HostSumCtx {
  int* acc;
  int delta;
};

static void CUDART_CB host_sum_fn(void* data) {
  HostSumCtx* c = static_cast<HostSumCtx*>(data);
  *c->acc += c->delta;
}

static int g_uo_counter = 0;
static void CUDART_CB uo_destroy_fn(void* data) {
  int* v = static_cast<int*>(data);
  g_uo_counter += *v;
}

int main() {
  CUresult cr = cuInit(0);
  cudaError_t er = cudaSetDevice(0);
  cudaFree(0);  // activate primary context

  char dig_explicit[65] = {0};
  char dig_capture[65] = {0};
  char dig_driver[65] = {0};

  // 1. Explicit CUDA Graph DAG + ChildGraph + Symbol + MemAlloc/Free + Enable/Disable + Update + UserObject + DOT
  int exp_cycle_add = -1, exp_cycle_inst = -1, exp_self = -1, exp_dup = -1, exp_rem_miss = -1, exp_cross = -1;
  int exp_clone = -1, exp_fic = -1, exp_clone_cont = -1, exp_clone_alloc = -1;
  int exp_inst = -1, exp_inst_res = -1, exp_up = -1, exp_launch = -1;
  unsigned long long exp_eflags = 999;
  int exp_child_ne = 0;
  int exp_ge_ms[2] = {-1, -1}, exp_ge_mc[2] = {-1, -1}, exp_ge_empty = -1, exp_ge_host = -1, exp_ge_child = -1, exp_ge_evr = -1, exp_ge_alloc = -1;
  int exp_se_ms = -1, exp_se_mc = -1, exp_se_empty = -1, exp_se_host = -1, exp_se_child = -1, exp_se_evr = -1, exp_se_alloc = -1;
  int exp_upd_ok[2] = {-1, -1}, exp_upd_topo[2] = {-1, -1}, exp_upd_type[2] = {-1, -1}, exp_exec_ms = -1;
  int exp_dot_ok = -1, exp_dot_bad = -1;
  int exp_uo_cr = -1, exp_uo_ret = -1, exp_uo_before = -1, exp_uo_after = -1;
  int exp_gm_get = -1, exp_gm_set_nz = -1, exp_gm_set_z = -1, exp_gm_trim = -1, exp_gm_hi_gt0 = 0;
  int exp_hsum = 0;

  {
    cudaGraph_t g = nullptr, child = nullptr, gclone = nullptr;
    cudaGraphCreate(&g, 0);
    cudaGraphCreate(&child, 0);

    uint32_t* dbuf = nullptr;
    uint32_t hbuf[32];
    uint32_t hsym_in[16], hsym_out[16];
    memset(hbuf, 0, sizeof(hbuf));
    memset(hsym_out, 0, sizeof(hsym_out));
    for (int i = 0; i < 16; ++i) hsym_in[i] = 0x1000u + static_cast<uint32_t>(i * 17);
    cudaMalloc(&dbuf, sizeof(hbuf));

    cudaGraphNode_t n_empty = nullptr, n_ms = nullptr, n_mc = nullptr, n_host = nullptr;
    cudaGraphNode_t n_child = nullptr, n_evr = nullptr, n_evw = nullptr;
    cudaGraphNode_t n_tosym = nullptr, n_fromsym = nullptr, n_alloc = nullptr, n_free = nullptr;

    cudaGraphAddEmptyNode(&n_empty, g, nullptr, 0);
    cudaMemsetParams msp;
    memset(&msp, 0, sizeof(msp));
    msp.dst = dbuf; msp.pitch = sizeof(hbuf); msp.value = 0x11223344u; msp.elementSize = 4; msp.width = 32; msp.height = 1;
    cudaGraphAddMemsetNode(&n_ms, g, &n_empty, 1, &msp);
    cudaGraphAddMemcpyNode1D(&n_mc, g, &n_ms, 1, hbuf, dbuf, sizeof(hbuf), cudaMemcpyDeviceToHost);

    HostSumCtx hc{&exp_hsum, 5};
    cudaHostNodeParams hnp{host_sum_fn, &hc};
    cudaGraphAddHostNode(&n_host, g, &n_mc, 1, &hnp);

    // Cycle check: add cycle -> instantiate fails -> remove cycle!
    exp_cycle_add = static_cast<int>(cudaGraphAddDependencies(g, &n_host, &n_empty, nullptr, 1));
    cudaGraphExec_t bad_exec = nullptr;
    exp_cycle_inst = static_cast<int>(cudaGraphInstantiate(&bad_exec, g, 0));
    cudaGraphRemoveDependencies(g, &n_host, &n_empty, nullptr, 1);

    exp_self = static_cast<int>(cudaGraphAddDependencies(g, &n_empty, &n_empty, nullptr, 1));
    exp_dup = static_cast<int>(cudaGraphAddDependencies(g, &n_empty, &n_ms, nullptr, 1));
    exp_rem_miss = static_cast<int>(cudaGraphRemoveDependencies(g, &n_empty, &n_host, nullptr, 1));

    cudaGraph_t g_other = nullptr;
    cudaGraphCreate(&g_other, 0);
    cudaGraphNode_t n_other = nullptr;
    cudaGraphAddEmptyNode(&n_other, g_other, nullptr, 0);
    exp_cross = static_cast<int>(cudaGraphAddDependencies(g, &n_empty, &n_other, nullptr, 1));
    cudaGraphDestroy(g_other);

    // Child graph
    HostSumCtx cc{&exp_hsum, 100};
    cudaHostNodeParams chnp{host_sum_fn, &cc};
    cudaGraphNode_t cn = nullptr;
    cudaGraphAddHostNode(&cn, child, nullptr, 0, &chnp);
    cudaGraphAddChildGraphNode(&n_child, g, &n_host, 1, child);
    cudaGraph_t got_child = nullptr;
    cudaGraphChildGraphNodeGetGraph(n_child, &got_child);
    exp_child_ne = (got_child != nullptr && got_child != child) ? 1 : 0;

    // Event record + wait
    cudaEvent_t ev = nullptr;
    cudaEventCreate(&ev);
    cudaGraphAddEventRecordNode(&n_evr, g, &n_child, 1, ev);
    cudaGraphAddEventWaitNode(&n_evw, g, &n_evr, 1, ev);

    // Symbol copies
    cudaGraphAddMemcpyNodeToSymbol(&n_tosym, g, &n_evw, 1, g_graph_sym, hsym_in, sizeof(hsym_in), 0, cudaMemcpyHostToDevice);
    cudaGraphAddMemcpyNodeFromSymbol(&n_fromsym, g, &n_tosym, 1, hsym_out, g_graph_sym, sizeof(hsym_out), 0, cudaMemcpyDeviceToHost);

    // Clone & FindInClone BEFORE adding MemAlloc/MemFree (cloning graphs with MemAlloc returns 801 on GB10!)
    exp_clone = static_cast<int>(cudaGraphClone(&gclone, g));
    cudaGraphNode_t cloned_host = nullptr;
    exp_fic = static_cast<int>(cudaGraphNodeFindInClone(&cloned_host, n_host, gclone));
    exp_clone_cont = (cloned_host != nullptr && cloned_host != n_host) ? 1 : 0;

    // MemAlloc + MemFree
    cudaMemAllocNodeParams ap;
    memset(&ap, 0, sizeof(ap));
    ap.poolProps.allocType = cudaMemAllocationTypePinned;
    ap.poolProps.location.type = cudaMemLocationTypeDevice;
    ap.poolProps.location.id = 0;
    ap.bytesize = 4096;
    cudaGraphAddMemAllocNode(&n_alloc, g, &n_fromsym, 1, &ap);
    cudaGraphAddMemFreeNode(&n_free, g, &n_alloc, 1, ap.dptr);

    cudaGraph_t bad_clone = nullptr;
    exp_clone_alloc = static_cast<int>(cudaGraphClone(&bad_clone, g));

    // InstantiateWithParams
    cudaGraphInstantiateParams ip;
    memset(&ip, 0, sizeof(ip));
    ip.flags = cudaGraphInstantiateFlagAutoFreeOnLaunch;
    cudaGraphExec_t gexec = nullptr;
    exp_inst = static_cast<int>(cudaGraphInstantiateWithParams(&gexec, g, &ip));
    exp_inst_res = static_cast<int>(ip.result_out);
    cudaGraphExecGetFlags(gexec, &exp_eflags);

    // Enable/disable checks
    unsigned int en_ms = 9, en_mc = 9, en_tmp = 9;
    exp_ge_ms[0] = static_cast<int>(cudaGraphNodeGetEnabled(gexec, n_ms, &en_ms)); exp_ge_ms[1] = static_cast<int>(en_ms);
    exp_ge_mc[0] = static_cast<int>(cudaGraphNodeGetEnabled(gexec, n_mc, &en_mc)); exp_ge_mc[1] = static_cast<int>(en_mc);
    exp_ge_empty = static_cast<int>(cudaGraphNodeGetEnabled(gexec, n_empty, &en_tmp));
    exp_ge_host = static_cast<int>(cudaGraphNodeGetEnabled(gexec, n_host, &en_tmp));
    exp_ge_child = static_cast<int>(cudaGraphNodeGetEnabled(gexec, n_child, &en_tmp));
    exp_ge_evr = static_cast<int>(cudaGraphNodeGetEnabled(gexec, n_evr, &en_tmp));
    exp_ge_alloc = static_cast<int>(cudaGraphNodeGetEnabled(gexec, n_alloc, &en_tmp));

    exp_se_ms = static_cast<int>(cudaGraphNodeSetEnabled(gexec, n_ms, 0));
    exp_se_mc = static_cast<int>(cudaGraphNodeSetEnabled(gexec, n_mc, 0));
    exp_se_empty = static_cast<int>(cudaGraphNodeSetEnabled(gexec, n_empty, 0));
    exp_se_host = static_cast<int>(cudaGraphNodeSetEnabled(gexec, n_host, 0));
    exp_se_child = static_cast<int>(cudaGraphNodeSetEnabled(gexec, n_child, 0));
    exp_se_evr = static_cast<int>(cudaGraphNodeSetEnabled(gexec, n_evr, 0));
    exp_se_alloc = static_cast<int>(cudaGraphNodeSetEnabled(gexec, n_alloc, 0));
    cudaGraphNodeSetEnabled(gexec, n_ms, 1);
    cudaGraphNodeSetEnabled(gexec, n_mc, 1);

    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    exp_up = static_cast<int>(cudaGraphUpload(gexec, st));
    exp_launch = static_cast<int>(cudaGraphLaunch(gexec, st));
    cudaStreamSynchronize(st);

    Sha256 sha; sha.init();
    sha.update(hbuf, sizeof(hbuf));
    sha.update(hsym_out, sizeof(hsym_out));

    // ExecUpdate same topology
    msp.value = 0x55667788u;
    cudaGraphMemsetNodeSetParams(n_ms, &msp);
    cudaGraphExecUpdateResultInfo u1;
    memset(&u1, 0, sizeof(u1));
    exp_upd_ok[0] = static_cast<int>(cudaGraphExecUpdate(gexec, g, &u1));
    exp_upd_ok[1] = static_cast<int>(u1.result);
    cudaGraphLaunch(gexec, st);
    cudaStreamSynchronize(st);
    sha.update(hbuf, sizeof(hbuf));

    // Direct ExecMemsetNodeSetParams
    msp.value = 0x99AABBCCu;
    exp_exec_ms = static_cast<int>(cudaGraphExecMemsetNodeSetParams(gexec, n_ms, &msp));
    cudaGraphLaunch(gexec, st);
    cudaStreamSynchronize(st);
    sha.update(hbuf, sizeof(hbuf));

    // Disable memset node -> dbuf stays 0x99AABBCC even if we change dbuf externally to 0xDEADBEEF!
    uint32_t sentinel = 0xDEADBEEFu;
    cudaMemcpy(dbuf, &sentinel, sizeof(sentinel), cudaMemcpyHostToDevice);
    cudaGraphNodeSetEnabled(gexec, n_ms, 0);
    cudaGraphLaunch(gexec, st);
    cudaStreamSynchronize(st);
    sha.update(hbuf, sizeof(hbuf));
    sha.hex(dig_explicit);

    // Topology change update -> [910, 2]
    cudaGraphNode_t n_extra = nullptr;
    cudaGraphAddEmptyNode(&n_extra, g, &n_free, 1);
    cudaGraphExecUpdateResultInfo u2;
    memset(&u2, 0, sizeof(u2));
    exp_upd_topo[0] = static_cast<int>(cudaGraphExecUpdate(gexec, g, &u2));
    exp_upd_topo[1] = static_cast<int>(u2.result);
    cudaGraphDestroyNode(n_extra);

    // Node type change update -> [910, 3]
    cudaGraph_t ga = nullptr, gb = nullptr;
    cudaGraphCreate(&ga, 0); cudaGraphCreate(&gb, 0);
    cudaGraphNode_t na0 = nullptr, nb0 = nullptr;
    cudaGraphAddEmptyNode(&na0, ga, nullptr, 0);
    cudaGraphAddMemsetNode(&nb0, gb, nullptr, 0, &msp);
    cudaGraphExec_t gea = nullptr;
    cudaGraphInstantiate(&gea, ga, 0);
    cudaGraphExecUpdateResultInfo u3;
    memset(&u3, 0, sizeof(u3));
    exp_upd_type[0] = static_cast<int>(cudaGraphExecUpdate(gea, gb, &u3));
    exp_upd_type[1] = static_cast<int>(u3.result);
    cudaGraphExecDestroy(gea); cudaGraphDestroy(ga); cudaGraphDestroy(gb);

    // GraphMem attributes
    uint64_t gm_hi = 0, nz = 1234, zr = 0;
    exp_gm_get = static_cast<int>(cudaDeviceGetGraphMemAttribute(0, cudaGraphMemAttrUsedMemHigh, &gm_hi));
    exp_gm_hi_gt0 = (gm_hi > 0) ? 1 : 0;
    exp_gm_set_nz = static_cast<int>(cudaDeviceSetGraphMemAttribute(0, cudaGraphMemAttrUsedMemHigh, &nz));
    exp_gm_set_z = static_cast<int>(cudaDeviceSetGraphMemAttribute(0, cudaGraphMemAttrUsedMemHigh, &zr));
    exp_gm_trim = static_cast<int>(cudaDeviceGraphMemTrim(0));

    // DebugDotPrint
    char dot_path[128];
    snprintf(dot_path, sizeof(dot_path), "/tmp/cuda_emu_parity_graph_%d.dot", static_cast<int>(getpid()));
    exp_dot_ok = static_cast<int>(cudaGraphDebugDotPrint(g, dot_path, 0));
    remove(dot_path);
    exp_dot_bad = static_cast<int>(cudaGraphDebugDotPrint(g, "/nonexistent_dir_parity_xyz/g.dot", 0));

    // UserObject
    int uo_payload = 7;
    cudaUserObject_t uo = nullptr;
    exp_uo_cr = static_cast<int>(cudaUserObjectCreate(&uo, &uo_payload, uo_destroy_fn, 1, cudaUserObjectNoDestructorSync));
    exp_uo_ret = static_cast<int>(cudaGraphRetainUserObject(g, uo, 1, cudaGraphUserObjectMove));
    exp_uo_before = g_uo_counter;

    cudaGraphExecDestroy(gexec);
    cudaGraphDestroy(gclone);
    cudaGraphDestroy(g);
    exp_uo_after = g_uo_counter;

    cudaGraphDestroy(child);
    cudaEventDestroy(ev);
    cudaStreamDestroy(st);
    cudaFree(dbuf);
  }

  // 2. Multi-stream Fork/Join Stream Capture + Kernel Launch consuming captured outputs
  int cap_ex1 = -1, cap_ex2 = -1, cap_def_mode = -1, cap_s0 = -1;
  int cap_ci_pre[3] = {-1, -1, -1}, cap_end_not = -1;
  int cap_begin = -1, cap_end = -1, cap_forb = -1, cap_st_inv = -1, cap_end_inv = -1;
  size_t cap_nodes = 0, cap_edges = 0;
  {
    enum cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cap_ex1 = static_cast<int>(cudaThreadExchangeStreamCaptureMode(&mode));
    cap_def_mode = static_cast<int>(mode);
    cap_ex2 = static_cast<int>(cudaThreadExchangeStreamCaptureMode(&mode));

    cudaStream_t s1 = nullptr, s2 = nullptr;
    cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking);
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    cudaEventCreate(&ev_fork);
    cudaEventCreate(&ev_join);

    cap_s0 = static_cast<int>(cudaStreamBeginCapture(0, cudaStreamCaptureModeGlobal));
    enum cudaStreamCaptureStatus st_pre = static_cast<enum cudaStreamCaptureStatus>(99);
    unsigned long long id_pre = 99;
    cap_ci_pre[0] = static_cast<int>(cudaStreamGetCaptureInfo(s1, &st_pre, &id_pre));
    cap_ci_pre[1] = static_cast<int>(st_pre);
    cap_ci_pre[2] = static_cast<int>(id_pre);

    cudaGraph_t not_g = nullptr;
    cap_end_not = static_cast<int>(cudaStreamEndCapture(s1, &not_g));

    const int N = 256;
    uint32_t *dA = nullptr, *dB = nullptr, *dOut = nullptr;
    uint32_t hA[N], hB[N], hOut[N];
    memset(hA, 0, sizeof(hA)); memset(hB, 0, sizeof(hB)); memset(hOut, 0, sizeof(hOut));
    cudaMalloc(&dA, sizeof(hA));
    cudaMalloc(&dB, sizeof(hB));
    cudaMalloc(&dOut, sizeof(hOut));

    cap_begin = static_cast<int>(cudaStreamBeginCapture(s1, cudaStreamCaptureModeGlobal));
    cudaMemsetAsync(dA, 0xA5, sizeof(hA), s1);
    cudaEventRecord(ev_fork, s1);
    cudaStreamWaitEvent(s2, ev_fork, 0);
    cudaMemcpyAsync(dB, dA, sizeof(hB), cudaMemcpyDeviceToDevice, s2);
    cudaEventRecord(ev_join, s2);
    cudaStreamWaitEvent(s1, ev_join, 0);
    cudaMemcpyAsync(hA, dA, sizeof(hA), cudaMemcpyDeviceToHost, s1);
    cudaMemcpyAsync(hB, dB, sizeof(hB), cudaMemcpyDeviceToHost, s1);

    cudaGraph_t cg = nullptr;
    cap_end = static_cast<int>(cudaStreamEndCapture(s1, &cg));
    cudaGraphGetNodes(cg, nullptr, &cap_nodes);
    cudaGraphGetEdges(cg, nullptr, nullptr, nullptr, &cap_edges);

    cudaGraphExec_t cexec = nullptr;
    cudaGraphInstantiate(&cexec, cg, 0);
    cudaGraphLaunch(cexec, s1);
    cudaStreamSynchronize(s1);

    // Feed captured graph outputs into an actual GPU/emulated kernel!
    const cudaLaunchConfig_t kcfg{dim3(4, 1, 1), dim3(64, 1, 1), 0, s1, nullptr, 0};
    cudaLaunchKernelEx(&kcfg, graph_mix_kernel, dA, dB, dOut, N);
    cudaStreamSynchronize(s1);
    cudaMemcpy(hOut, dOut, sizeof(hOut), cudaMemcpyDeviceToHost);

    Sha256 sha; sha.init();
    sha.update(hA, sizeof(hA));
    sha.update(hB, sizeof(hB));
    sha.update(hOut, sizeof(hOut));
    sha.hex(dig_capture);

    cudaGraphExecDestroy(cexec);
    cudaGraphDestroy(cg);

    // Forbidden sync during capture
    cudaStreamBeginCapture(s1, cudaStreamCaptureModeGlobal);
    cap_forb = static_cast<int>(cudaStreamSynchronize(s1));
    enum cudaStreamCaptureStatus st_inv = static_cast<enum cudaStreamCaptureStatus>(99);
    cudaStreamGetCaptureInfo(s1, &st_inv);
    cap_st_inv = static_cast<int>(st_inv);
    cudaGraph_t inv_g = nullptr;
    cap_end_inv = static_cast<int>(cudaStreamEndCapture(s1, &inv_g));

    cudaEventDestroy(ev_fork); cudaEventDestroy(ev_join);
    cudaStreamDestroy(s1); cudaStreamDestroy(s2);
    cudaFree(dA); cudaFree(dB); cudaFree(dOut);
  }

  // 3. Driver Graph + BatchMemOp Node + Batch Memcpy + Atomic Caps + Context Affinity + Luid + Tex1DMaxW
  int drv_attach = -1, drv_attach_bad = -1, drv_detach = -1, drv_aff_rc = -1, drv_aff_sup_rc = -1, drv_aff_sup_val = -1;
  unsigned int drv_aff_sm = 0;
  int drv_luid = -1, drv_tex_rc = -1, drv_flush_rt = -1, drv_flush_cu = -1, drv_svd = -1;
  size_t drv_tex_w = 0;
  int drv_hatom_rc = -1, drv_hatom_or = 0, drv_patom_00 = -1, drv_patom_01 = -1;
  int drv_batch_rc = -1, drv_pref_rc = -1, drv_disc_rc = -1, drv_dp_rc = -1;
  {
    CUexecAffinityParam ap;
    memset(&ap, 0, sizeof(ap));
    drv_aff_rc = static_cast<int>(cuCtxGetExecAffinity(&ap, CU_EXEC_AFFINITY_TYPE_SM_COUNT));
    drv_aff_sm = ap.param.smCount.val;
    drv_aff_sup_rc = static_cast<int>(cuDeviceGetExecAffinitySupport(&drv_aff_sup_val, CU_EXEC_AFFINITY_TYPE_SM_COUNT, 0));

    char luid[8] = {0};
    unsigned int nm = 0;
    drv_luid = static_cast<int>(cuDeviceGetLuid(luid, &nm, 0));
    drv_tex_rc = static_cast<int>(cuDeviceGetTexture1DLinearMaxWidth(&drv_tex_w, CU_AD_FORMAT_FLOAT, 1, 0));
    drv_flush_rt = static_cast<int>(cudaDeviceFlushGPUDirectRDMAWrites(
        cudaFlushGPUDirectRDMAWritesTargetCurrentDevice, cudaFlushGPUDirectRDMAWritesToOwner));
    drv_flush_cu = static_cast<int>(cuFlushGPUDirectRDMAWrites(
        CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX, CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER));
    int darr[1] = {0};
    drv_svd = static_cast<int>(cudaSetValidDevices(darr, 1));
    cudaSetDevice(0);
    cudaFree(0);

    enum cudaAtomicOperation ops[4] = {
      cudaAtomicOperationIntegerAdd, cudaAtomicOperationCAS,
      cudaAtomicOperationFloatAdd, cudaAtomicOperationFloatMax
    };
    unsigned int caps[4] = {9, 9, 9, 9};
    drv_hatom_rc = static_cast<int>(cudaDeviceGetHostAtomicCapabilities(caps, ops, 4, 0));
    drv_hatom_or = static_cast<int>(caps[0] | caps[1] | caps[2] | caps[3]);
    drv_patom_00 = static_cast<int>(cudaDeviceGetP2PAtomicCapabilities(caps, ops, 4, 0, 0));
    drv_patom_01 = static_cast<int>(cudaDeviceGetP2PAtomicCapabilities(caps, ops, 4, 0, 1));

    // Driver Graph with Memset + BatchMemOp (write32 + wait32) + Memcpy + BatchMemcpyAsync
    CUdeviceptr d_mem = 0, d_mgd = 0;
    cuMemAlloc(&d_mem, 256);
    cuMemAllocManaged(&d_mgd, 4096, CU_MEM_ATTACH_GLOBAL);
    uint32_t h_drv_out[16];
    memset(h_drv_out, 0, sizeof(h_drv_out));

    CUgraph dg = nullptr;
    cuGraphCreate(&dg, 0);
    CUgraphNode dn_ms = nullptr, dn_mo = nullptr, dn_mc = nullptr;
    CUDA_MEMSET_NODE_PARAMS dmsp;
    memset(&dmsp, 0, sizeof(dmsp));
    dmsp.dst = d_mem; dmsp.pitch = 64; dmsp.value = 0x33445566u; dmsp.elementSize = 4; dmsp.width = 16; dmsp.height = 1;
    cuGraphAddMemsetNode(&dn_ms, dg, nullptr, 0, &dmsp, nullptr);

    CUstreamBatchMemOpParams bops[2];
    memset(bops, 0, sizeof(bops));
    bops[0].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    bops[0].writeValue.address = d_mem + 4u;
    bops[0].writeValue.value = 0x778899AAu;
    bops[0].writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
    bops[1].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
    bops[1].waitValue.address = d_mem + 4u;
    bops[1].waitValue.value = 0x778899AAu;
    bops[1].waitValue.flags = CU_STREAM_WAIT_VALUE_EQ;
    CUDA_BATCH_MEM_OP_NODE_PARAMS bmnp;
    memset(&bmnp, 0, sizeof(bmnp));
    cuCtxGetCurrent(&bmnp.ctx);
    bmnp.count = 2; bmnp.paramArray = bops; bmnp.flags = 0;
    cuGraphAddBatchMemOpNode(&dn_mo, dg, &dn_ms, 1, &bmnp);

    CUDA_MEMCPY3D c3;
    memset(&c3, 0, sizeof(c3));
    c3.srcMemoryType = CU_MEMORYTYPE_DEVICE; c3.srcDevice = d_mem; c3.srcPitch = 64; c3.srcHeight = 1;
    c3.dstMemoryType = CU_MEMORYTYPE_HOST; c3.dstHost = h_drv_out; c3.dstPitch = 64; c3.dstHeight = 1;
    c3.WidthInBytes = 64; c3.Height = 1; c3.Depth = 1;
    cuGraphAddMemcpyNode(&dn_mc, dg, &dn_mo, 1, &c3, bmnp.ctx);

    CUgraphExec dge = nullptr;
    cuGraphInstantiate(&dge, dg, 0);
    CUstream dstrm = nullptr;
    cuStreamCreate(&dstrm, CU_STREAM_NON_BLOCKING);
    cuGraphLaunch(dge, dstrm);
    cuStreamSynchronize(dstrm);

    // Batch memcpy (2 disjoint H2D copies in batch 1, then 2 disjoint D2H copies in batch 2)
    cudaStream_t st_batch = nullptr;
    cudaStreamCreate(&st_batch);
    uint32_t h_batch_in[8] = {11, 22, 33, 44, 55, 66, 77, 88};
    uint32_t h_batch_out[8] = {0};
    void* dsts1[2] = {
      reinterpret_cast<void*>(static_cast<uintptr_t>(d_mem + 128u)),
      reinterpret_cast<void*>(static_cast<uintptr_t>(d_mem + 160u))
    };
    const void* srcs1[2] = { &h_batch_in[0], &h_batch_in[4] };
    size_t szs[2] = { 16u, 16u };
    cudaMemcpyAttributes ma;
    memset(&ma, 0, sizeof(ma));
    ma.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t ma_idx = 0;
    drv_batch_rc = static_cast<int>(cudaMemcpyBatchAsync(dsts1, srcs1, szs, 2, &ma, &ma_idx, 1, st_batch));
    void* dsts2[2] = { &h_batch_out[0], &h_batch_out[4] };
    const void* srcs2[2] = {
      reinterpret_cast<const void*>(static_cast<uintptr_t>(d_mem + 128u)),
      reinterpret_cast<const void*>(static_cast<uintptr_t>(d_mem + 160u))
    };
    cudaMemcpyBatchAsync(dsts2, srcs2, szs, 2, &ma, &ma_idx, 1, st_batch);
    void* mptrs[1] = { reinterpret_cast<void*>(static_cast<uintptr_t>(d_mgd)) };
    size_t mszs[1] = { 4096 };
    cudaMemLocation mloc;
    mloc.type = cudaMemLocationTypeDevice; mloc.id = 0;
    size_t midx = 0;
    drv_pref_rc = static_cast<int>(cudaMemPrefetchBatchAsync(mptrs, mszs, 1, &mloc, &midx, 1, 0, st_batch));
    drv_disc_rc = static_cast<int>(cudaMemDiscardBatchAsync(mptrs, mszs, 1, 0, st_batch));
    drv_dp_rc = static_cast<int>(cudaMemDiscardAndPrefetchBatchAsync(mptrs, mszs, 1, &mloc, &midx, 1, 0, st_batch));
    cudaStreamSynchronize(st_batch);
    cudaStreamDestroy(st_batch);

    Sha256 sha; sha.init();
    sha.update(h_drv_out, sizeof(h_drv_out));
    sha.update(h_batch_out, sizeof(h_batch_out));
    sha.hex(dig_driver);

    cuGraphExecDestroy(dge);
    cuGraphDestroy(dg);
    cuStreamDestroy(dstrm);
    cuMemFree(d_mem);
    cuMemFree(d_mgd);

    CUcontext att = nullptr;
    drv_attach = static_cast<int>(cuCtxAttach(&att, 0));
    drv_attach_bad = static_cast<int>(cuCtxAttach(&att, 1));
    drv_detach = static_cast<int>(cuCtxDetach(att));
  }

  printf("{\n");
  printf("  \"digests\": {\n");
  printf("    \"explicit_graph_dag\": \"%s\",\n", dig_explicit);
  printf("    \"captured_fork_join_kernel\": \"%s\",\n", dig_capture);
  printf("    \"driver_graph_batch_memop\": \"%s\"\n", dig_driver);
  printf("  },\n");
  printf("  \"explicit_graph\": {\n");
  printf("    \"init\": [%d, %d],\n", static_cast<int>(cr), static_cast<int>(er));
  printf("    \"ids\": [%d],\n", exp_child_ne);
  printf("    \"edge_errs\": [%d, %d, %d, %d, %d, %d],\n", exp_cycle_add, exp_cycle_inst, exp_self, exp_dup, exp_rem_miss, exp_cross);
  printf("    \"clone\": [%d, %d, %d, %d],\n", exp_clone, exp_fic, exp_clone_cont, exp_clone_alloc);
  printf("    \"inst\": [%d, %d, %llu, %d, %d, %d],\n", exp_inst, exp_inst_res, exp_eflags, exp_up, exp_launch, exp_hsum);
  printf("    \"get_en\": [%d, %d, %d, %d, %d, %d, %d, %d, %d],\n",
         exp_ge_ms[0], exp_ge_ms[1], exp_ge_mc[0], exp_ge_mc[1], exp_ge_empty, exp_ge_host, exp_ge_child, exp_ge_evr, exp_ge_alloc);
  printf("    \"set_en\": [%d, %d, %d, %d, %d, %d, %d],\n",
         exp_se_ms, exp_se_mc, exp_se_empty, exp_se_host, exp_se_child, exp_se_evr, exp_se_alloc);
  printf("    \"update\": [%d, %d, %d, %d, %d, %d, %d],\n",
         exp_upd_ok[0], exp_upd_ok[1], exp_upd_topo[0], exp_upd_topo[1], exp_upd_type[0], exp_upd_type[1], exp_exec_ms);
  printf("    \"graph_mem\": [%d, %d, %d, %d, %d],\n", exp_gm_get, exp_gm_hi_gt0, exp_gm_set_nz, exp_gm_set_z, exp_gm_trim);
  printf("    \"dot\": [%d, %d],\n", exp_dot_ok, exp_dot_bad);
  printf("    \"uo\": [%d, %d, %d, %d]\n", exp_uo_cr, exp_uo_ret, exp_uo_before, exp_uo_after);
  printf("  },\n");
  printf("  \"stream_capture\": {\n");
  printf("    \"mode\": [%d, %d, %d, %d],\n", cap_ex1, cap_ex2, cap_def_mode, cap_s0);
  printf("    \"pre\": [%d, %d, %d, %d],\n", cap_ci_pre[0], cap_ci_pre[1], cap_ci_pre[2], cap_end_not);
  printf("    \"fork_join\": [%d, %d, %zu, %zu],\n", cap_begin, cap_end, cap_nodes, cap_edges);
  printf("    \"invalidated\": [%d, %d, %d]\n", cap_forb, cap_st_inv, cap_end_inv);
  printf("  },\n");
  printf("  \"driver_and_caps\": {\n");
  printf("    \"ctx_aff\": [%d, %d, %d, %d, %u, %d, %d],\n",
         drv_attach, drv_attach_bad, drv_detach, drv_aff_rc, drv_aff_sm, drv_aff_sup_rc, drv_aff_sup_val);
  printf("    \"dev_caps\": [%d, %d, %zu, %d, %d, %d, %d, %d, %d, %d],\n",
         drv_luid, drv_tex_rc, drv_tex_w, drv_flush_rt, drv_flush_cu, drv_svd, drv_hatom_rc, drv_hatom_or, drv_patom_00, drv_patom_01);
  printf("    \"batch_mem\": [%d, %d, %d, %d]\n", drv_batch_rc, drv_pref_rc, drv_disc_rc, drv_dp_rc);
  printf("  }\n");
  printf("}\n");
  return 0;
}
