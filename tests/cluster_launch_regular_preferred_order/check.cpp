// SPDX-License-Identifier: Apache-2.0
// CPU-first fixture for installed cluster launches with swapped order of
// cudaLaunchAttributeClusterDimension and cudaLaunchAttributePreferredClusterDimension
// across both compatible and incompatible preferred geometries.
// Verifies exact status, reported geometry/ranks/DSMEM, exact block/thread callback
// counts, untouched guards and output slots on refusal, and a wrong control.

#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint64_t kGuardBefore = 0xDEADBEEFCAFEBABEULL;
constexpr uint64_t kGuardAfter = 0xA5A55A5AF00DBAADULL;
constexpr uint64_t kUntouchedSlot = 0x0F1E2D3C4B5A6978ULL;
constexpr size_t kGuardWords = 8;
constexpr uint32_t kThreadsPerBlock = 32;

alignas(128) thread_local uint32_t g_smem[2048];
__shared__ uint32_t g_peer_slot[1];
void register_smem() { emu::shared_region(g_smem, sizeof g_smem); }

struct BlockRecord {
  uint32_t specified;
  uint32_t cdim_x, cdim_y, cdim_z;
  uint32_t cidx_x, cidx_y, cidx_z;
  uint32_t rel_x, rel_y, rel_z;
  uint32_t rank;
  uint32_t size;
  uint32_t gdim_x, gdim_y, gdim_z;
  uint32_t peer_tag;
};

static_assert(sizeof(BlockRecord) == 16 * sizeof(uint32_t), "unexpected BlockRecord size");

struct SharedRefusalState {
  uint64_t guard_before[kGuardWords];
  std::atomic<uint32_t> block_callbacks;
  std::atomic<uint32_t> thread_callbacks;
  uint64_t output_words[16];
  uint64_t guard_after[kGuardWords];
};

struct GeometryCase {
  const char* name;
  dim3 grid;
  dim3 regular;
  dim3 preferred;
};

enum class AttrOrder {
  RegularFirst,
  PreferredFirst,
};

void fail(const std::string& msg) {
  std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
  std::_Exit(1);
}

void build_attrs(cudaLaunchAttribute attrs[2], dim3 regular, dim3 preferred, AttrOrder order) {
  std::memset(attrs, 0, 2 * sizeof(cudaLaunchAttribute));
  const int reg_idx = (order == AttrOrder::RegularFirst) ? 0 : 1;
  const int pref_idx = 1 - reg_idx;
  attrs[reg_idx].id = cudaLaunchAttributeClusterDimension;
  attrs[reg_idx].val.clusterDim = {regular.x, regular.y, regular.z};
  attrs[pref_idx].id = cudaLaunchAttributePreferredClusterDimension;
  attrs[pref_idx].val.preferredClusterDim = {preferred.x, preferred.y, preferred.z};
}

void probe_kernel(BlockRecord* records, std::atomic<uint32_t>* block_callbacks,
                  std::atomic<uint32_t>* thread_callbacks, uint32_t salt) {
  thread_callbacks->fetch_add(1u, std::memory_order_relaxed);
  const uint32_t rank = __clusterRelativeBlockRank();
  const uint32_t size = __clusterSizeInBlocks();
  const dim3 cidx = __clusterIdx();
  const uint32_t my_tag = salt ^ (rank * 0x9E3779B1u) ^ (cidx.x * 0x85EBCA6Bu) ^
                          (cidx.y * 0xC2B2AE35u) ^ (cidx.z * 0x27D4EB2Fu);

  if (threadIdx.x == 0) {
    block_callbacks->fetch_add(1u, std::memory_order_relaxed);
    g_peer_slot[0] = my_tag;
  }

  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    const uint32_t peer_rank = (rank + 1u) % size;
    const uint32_t* peer_ptr = static_cast<const uint32_t*>(__cluster_map_shared_rank(&g_peer_slot[0], peer_rank));
    const uint32_t linear_block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    const dim3 cdim = __clusterDim();
    const dim3 rel = __clusterRelativeBlockIdx();
    const dim3 gdim = __clusterGridDimInClusters();

    BlockRecord rec{};
    rec.specified = __clusterDimIsSpecified() ? 1u : 0u;
    rec.cdim_x = cdim.x;
    rec.cdim_y = cdim.y;
    rec.cdim_z = cdim.z;
    rec.cidx_x = cidx.x;
    rec.cidx_y = cidx.y;
    rec.cidx_z = cidx.z;
    rec.rel_x = rel.x;
    rec.rel_y = rel.y;
    rec.rel_z = rel.z;
    rec.rank = rank;
    rec.size = size;
    rec.gdim_x = gdim.x;
    rec.gdim_y = gdim.y;
    rec.gdim_z = gdim.z;
    rec.peer_tag = *peer_ptr;
    records[linear_block] = rec;
  }

  __cluster_barrier_arrive();
  __cluster_barrier_wait();
}

void refusal_probe_kernel(SharedRefusalState* state) {
  state->thread_callbacks.fetch_add(1u, std::memory_order_relaxed);
  if (threadIdx.x == 0) {
    state->block_callbacks.fetch_add(1u, std::memory_order_relaxed);
    const uint32_t linear = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    if (linear < 16u) state->output_words[linear] = 0xBAD0000000000000ULL | linear;
  }
}

std::vector<BlockRecord> run_compatible(const GeometryCase& g, AttrOrder order, uint32_t salt) {
  const uint32_t total_blocks = g.grid.x * g.grid.y * g.grid.z;
  const uint32_t pref_size = g.preferred.x * g.preferred.y * g.preferred.z;
  const size_t record_bytes = total_blocks * sizeof(BlockRecord);
  const size_t total_words = kGuardWords + (record_bytes / sizeof(uint64_t)) + kGuardWords;

  std::vector<uint64_t> buf(total_words, kUntouchedSlot);
  for (size_t i = 0; i < kGuardWords; ++i) {
    buf[i] = kGuardBefore ^ static_cast<uint64_t>(i);
    buf[total_words - kGuardWords + i] = kGuardAfter ^ static_cast<uint64_t>(i);
  }
  auto* records = reinterpret_cast<BlockRecord*>(buf.data() + kGuardWords);

  cudaLaunchAttribute attrs[2];
  build_attrs(attrs, g.regular, g.preferred, order);

  std::atomic<uint32_t> block_callbacks{0};
  std::atomic<uint32_t> thread_callbacks{0};
  emu::blocks_together(12, register_smem);
  const cudaLaunchConfig_t cfg = {g.grid, dim3(kThreadsPerBlock, 1, 1), 0, nullptr, attrs, 2};
  const int rc = cudaLaunchKernelEx(&cfg, probe_kernel, records, &block_callbacks, &thread_callbacks, salt);
  if (rc != 0) fail(std::string("cudaLaunchKernelEx returned non-zero for ") + g.name);

  if (block_callbacks.load(std::memory_order_acquire) != total_blocks ||
      thread_callbacks.load(std::memory_order_acquire) != total_blocks * kThreadsPerBlock) {
    fail(std::string("callback count mismatch for ") + g.name);
  }

  for (size_t i = 0; i < kGuardWords; ++i) {
    if (buf[i] != (kGuardBefore ^ static_cast<uint64_t>(i)) ||
        buf[total_words - kGuardWords + i] != (kGuardAfter ^ static_cast<uint64_t>(i))) {
      fail(std::string("guard corrupted for ") + g.name);
    }
  }

  std::vector<BlockRecord> out(records, records + total_blocks);
  for (uint32_t bz = 0; bz < g.grid.z; ++bz) {
    for (uint32_t by = 0; by < g.grid.y; ++by) {
      for (uint32_t bx = 0; bx < g.grid.x; ++bx) {
        const uint32_t linear = bx + g.grid.x * (by + g.grid.y * bz);
        const BlockRecord& r = out[linear];
        const uint32_t exp_cidx_x = bx / g.preferred.x;
        const uint32_t exp_cidx_y = by / g.preferred.y;
        const uint32_t exp_cidx_z = bz / g.preferred.z;
        const uint32_t exp_rel_x = bx % g.preferred.x;
        const uint32_t exp_rel_y = by % g.preferred.y;
        const uint32_t exp_rel_z = bz % g.preferred.z;
        const uint32_t exp_rank = exp_rel_x + g.preferred.x * (exp_rel_y + g.preferred.y * exp_rel_z);
        const uint32_t peer_rank = (exp_rank + 1u) % pref_size;
        const uint32_t exp_peer = salt ^ (peer_rank * 0x9E3779B1u) ^ (exp_cidx_x * 0x85EBCA6Bu) ^
                                  (exp_cidx_y * 0xC2B2AE35u) ^ (exp_cidx_z * 0x27D4EB2Fu);
        const bool ok = (r.specified == 1u) && (r.cdim_x == g.preferred.x) && (r.cdim_y == g.preferred.y) &&
                        (r.cdim_z == g.preferred.z) && (r.cidx_x == exp_cidx_x) && (r.cidx_y == exp_cidx_y) &&
                        (r.cidx_z == exp_cidx_z) && (r.rel_x == exp_rel_x) && (r.rel_y == exp_rel_y) &&
                        (r.rel_z == exp_rel_z) && (r.rank == exp_rank) && (r.size == pref_size) &&
                        (r.gdim_x == g.grid.x / g.preferred.x) && (r.gdim_y == g.grid.y / g.preferred.y) &&
                        (r.gdim_z == g.grid.z / g.preferred.z) && (r.peer_tag == exp_peer);
        if (!ok) fail(std::string("geometry/DSMEM mismatch at block ") + std::to_string(linear) + " for " + g.name);
      }
    }
  }
  return out;
}

void run_incompatible(const char* name, dim3 grid, dim3 regular, dim3 preferred, AttrOrder order,
                      const char* expected_diag, bool expect_abort) {
  void* mem = mmap(nullptr, sizeof(SharedRefusalState), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (mem == MAP_FAILED) fail("mmap failed");
  auto* state = new (mem) SharedRefusalState{};
  for (size_t i = 0; i < kGuardWords; ++i) {
    state->guard_before[i] = kGuardBefore ^ static_cast<uint64_t>(i);
    state->guard_after[i] = kGuardAfter ^ static_cast<uint64_t>(i);
  }
  state->block_callbacks.store(0u, std::memory_order_relaxed);
  state->thread_callbacks.store(0u, std::memory_order_relaxed);
  for (uint64_t& w : state->output_words) w = kUntouchedSlot;

  int pipefd[2];
  if (pipe(pipefd) != 0) fail("pipe failed");
  const pid_t pid = fork();
  if (pid < 0) fail("fork failed");
  if (pid == 0) {
    close(pipefd[0]);
    dup2(pipefd[1], STDERR_FILENO);
    close(pipefd[1]);
    cudaLaunchAttribute attrs[2];
    build_attrs(attrs, regular, preferred, order);
    emu::blocks_together(12, register_smem);
    const cudaLaunchConfig_t cfg = {grid, dim3(kThreadsPerBlock, 1, 1), 0, nullptr, attrs, 2};
    cudaLaunchKernelEx(&cfg, refusal_probe_kernel, state);
    _exit(0);
  }

  close(pipefd[1]);
  std::string err_text;
  char chunk[256];
  ssize_t n = 0;
  while ((n = read(pipefd[0], chunk, sizeof chunk)) > 0) err_text.append(chunk, static_cast<size_t>(n));
  close(pipefd[0]);

  int status = 0;
  if (waitpid(pid, &status, 0) < 0) fail("waitpid failed");
  const bool aborted = (!WIFEXITED(status)) || (WEXITSTATUS(status) != 0);
  if (aborted != expect_abort) {
    munmap(mem, sizeof(SharedRefusalState));
    fail(std::string("refusal outcome mismatch for ") + name);
  }
  if (expect_abort) {
    if (err_text.find(expected_diag) == std::string::npos) {
      munmap(mem, sizeof(SharedRefusalState));
      fail(std::string("missing diagnostic for ") + name + ": got '" + err_text + "'");
    }
    if (state->block_callbacks.load(std::memory_order_acquire) != 0u ||
        state->thread_callbacks.load(std::memory_order_acquire) != 0u) {
      munmap(mem, sizeof(SharedRefusalState));
      fail(std::string("refused launch leaked callbacks for ") + name);
    }
    for (size_t i = 0; i < kGuardWords; ++i) {
      if (state->guard_before[i] != (kGuardBefore ^ static_cast<uint64_t>(i)) ||
          state->guard_after[i] != (kGuardAfter ^ static_cast<uint64_t>(i))) {
        munmap(mem, sizeof(SharedRefusalState));
        fail(std::string("refused launch corrupted guard for ") + name);
      }
    }
    for (size_t i = 0; i < 16; ++i) {
      if (state->output_words[i] != kUntouchedSlot) {
        munmap(mem, sizeof(SharedRefusalState));
        fail(std::string("refused launch touched output slot for ") + name);
      }
    }
  }
  munmap(mem, sizeof(SharedRefusalState));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--wrong-swapped-incompatible-control") == 0) {
    run_incompatible("wrong_swapped_incompat", dim3(6, 1, 1), dim3(2, 1, 1), dim3(4, 1, 1), AttrOrder::PreferredFirst,
                     nullptr, false);
    return 0;
  }
  if (argc != 1) fail("usage: check [--wrong-swapped-incompatible-control]");

  const GeometryCase compat[] = {
      {"grid16x1x1_reg2x1x1_pref4x1x1", dim3(16, 1, 1), dim3(2, 1, 1), dim3(4, 1, 1)},
      {"grid4x4x2_reg1x1x2_pref2x2x2", dim3(4, 4, 2), dim3(1, 1, 2), dim3(2, 2, 2)},
  };
  uint32_t salt = 0x55AA1234u;
  for (const auto& g : compat) {
    const auto a = run_compatible(g, AttrOrder::RegularFirst, salt);
    const auto b = run_compatible(g, AttrOrder::PreferredFirst, salt);
    if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(BlockRecord)) != 0) {
      fail(std::string("swapped regular/preferred output divergence for ") + g.name);
    }
    salt += 0x1020304u;
  }

  for (AttrOrder order : {AttrOrder::RegularFirst, AttrOrder::PreferredFirst}) {
    const char* tag = (order == AttrOrder::RegularFirst) ? "regular-first" : "preferred-first";
    run_incompatible((std::string("non-divisible 6x1x1 reg2 pref4 (") + tag + ")").c_str(), dim3(6, 1, 1),
                     dim3(2, 1, 1), dim3(4, 1, 1), order,
                     "the dimensions of a preferred cluster do not divide those of the grid", true);
    run_incompatible((std::string("non-multiple 16x1x1 reg2 pref3 (") + tag + ")").c_str(), dim3(16, 1, 1),
                     dim3(2, 1, 1), dim3(3, 1, 1), order,
                     "the dimensions of a preferred cluster are not multiples of those of the cluster", true);
    run_incompatible((std::string("smaller-pref 8x1x1 reg4 pref2 (") + tag + ")").c_str(), dim3(8, 1, 1),
                     dim3(4, 1, 1), dim3(2, 1, 1), order,
                     "the dimensions of a preferred cluster are not multiples of those of the cluster", true);
  }

  std::printf("PASS: 4 compatible swapped-order launches, 6 incompatible swapped-order refusals, exact callbacks and untouched guards\n");
  return 0;
}
