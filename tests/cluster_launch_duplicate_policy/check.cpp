// SPDX-License-Identifier: Apache-2.0
// CPU-first fixture for extended cluster launches with duplicate
// cudaLaunchAttributeClusterSchedulingPolicyPreference attributes
// (both valid orders and invalid adjacent to valid in both orders),
// matching direct GB10 hardware semantics (CUDA 13.5, gpuq job 1205).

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

void fail(const std::string& msg) {
  std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
  std::_Exit(1);
}

void probe_kernel(BlockRecord* records, std::atomic<uint32_t>* block_callbacks,
                  std::atomic<uint32_t>* thread_callbacks, uint32_t salt) {
  thread_callbacks->fetch_add(1u, std::memory_order_relaxed);
  const uint32_t rank = __clusterRelativeBlockRank();
  const uint32_t size = __clusterSizeInBlocks();
  const dim3 cidx = __clusterIdx();
  const uint32_t my_tag = salt ^ (rank * 0x9E3779B1u) ^ (cidx.x * 0x85EBCA6Bu);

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

std::vector<BlockRecord> run_accepted(const char* name, const std::vector<int>& policies, uint32_t salt) {
  const dim3 grid(4, 1, 1);
  const dim3 cluster(2, 1, 1);
  const uint32_t total_blocks = 4u;
  const size_t record_bytes = total_blocks * sizeof(BlockRecord);
  const size_t total_words = kGuardWords + (record_bytes / sizeof(uint64_t)) + kGuardWords;

  std::vector<uint64_t> buf(total_words, kUntouchedSlot);
  for (size_t i = 0; i < kGuardWords; ++i) {
    buf[i] = kGuardBefore ^ static_cast<uint64_t>(i);
    buf[total_words - kGuardWords + i] = kGuardAfter ^ static_cast<uint64_t>(i);
  }
  auto* records = reinterpret_cast<BlockRecord*>(buf.data() + kGuardWords);

  std::vector<cudaLaunchAttribute> attrs(1 + policies.size());
  std::memset(attrs.data(), 0, attrs.size() * sizeof(cudaLaunchAttribute));
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim = {cluster.x, cluster.y, cluster.z};
  for (size_t i = 0; i < policies.size(); ++i) {
    attrs[1 + i].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    attrs[1 + i].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicy(policies[i]);
  }

  std::atomic<uint32_t> block_callbacks{0};
  std::atomic<uint32_t> thread_callbacks{0};
  emu::blocks_together(12, register_smem);
  const cudaLaunchConfig_t cfg = {grid, dim3(kThreadsPerBlock, 1, 1), 0, nullptr, attrs.data(),
                                  static_cast<unsigned int>(attrs.size())};
  const int rc = cudaLaunchKernelEx(&cfg, probe_kernel, records, &block_callbacks, &thread_callbacks, salt);
  if (rc != 0) fail(std::string("cudaLaunchKernelEx returned non-zero for ") + name);

  const uint32_t got_blocks = block_callbacks.load(std::memory_order_acquire);
  const uint32_t got_threads = thread_callbacks.load(std::memory_order_acquire);
  if (got_blocks != total_blocks || got_threads != total_blocks * kThreadsPerBlock) {
    fail(std::string("callback count mismatch for ") + name + ": blocks=" + std::to_string(got_blocks) +
         ", threads=" + std::to_string(got_threads));
  }

  for (size_t i = 0; i < kGuardWords; ++i) {
    if (buf[i] != (kGuardBefore ^ static_cast<uint64_t>(i)) ||
        buf[total_words - kGuardWords + i] != (kGuardAfter ^ static_cast<uint64_t>(i))) {
      fail(std::string("guard corrupted for ") + name);
    }
  }

  std::vector<BlockRecord> out(records, records + total_blocks);
  for (uint32_t bx = 0; bx < total_blocks; ++bx) {
    const BlockRecord& r = out[bx];
    const uint32_t exp_cidx = bx / 2u;
    const uint32_t exp_rank = bx % 2u;
    const uint32_t peer_rank = (exp_rank + 1u) % 2u;
    const uint32_t exp_peer = salt ^ (peer_rank * 0x9E3779B1u) ^ (exp_cidx * 0x85EBCA6Bu);
    const bool ok = (r.specified == 1u) && (r.cdim_x == 2u) && (r.cdim_y == 1u) && (r.cdim_z == 1u) &&
                    (r.cidx_x == exp_cidx) && (r.cidx_y == 0u) && (r.cidx_z == 0u) && (r.rel_x == exp_rank) &&
                    (r.rel_y == 0u) && (r.rel_z == 0u) && (r.rank == exp_rank) && (r.size == 2u) &&
                    (r.gdim_x == 2u) && (r.gdim_y == 1u) && (r.gdim_z == 1u) && (r.peer_tag == exp_peer);
    if (!ok) fail(std::string("geometry/DSMEM mismatch at block ") + std::to_string(bx) + " for " + name);
  }
  return out;
}

void run_refused(const char* name, const std::vector<int>& policies, bool expect_abort) {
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
    std::vector<cudaLaunchAttribute> attrs(1 + policies.size());
    std::memset(attrs.data(), 0, attrs.size() * sizeof(cudaLaunchAttribute));
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {2, 1, 1};
    for (size_t i = 0; i < policies.size(); ++i) {
      attrs[1 + i].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
      attrs[1 + i].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicy(policies[i]);
    }
    emu::blocks_together(12, register_smem);
    const cudaLaunchConfig_t cfg = {dim3(4, 1, 1), dim3(kThreadsPerBlock, 1, 1), 0, nullptr, attrs.data(),
                                    static_cast<unsigned int>(attrs.size())};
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
    fail(std::string("refusal outcome mismatch for ") + name + ": aborted=" + (aborted ? "true" : "false") +
         ", expected=" + (expect_abort ? "true" : "false"));
  }
  if (expect_abort) {
    if (err_text.find("a cluster scheduling policy the emulator does not have") == std::string::npos) {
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
  if (argc == 2 && std::strcmp(argv[1], "--wrong-invalid-before-valid-control") == 0) {
    // Deliberately wrong control: expect [3, LoadBalancing] to succeed via last-wins; must fail non-zero.
    run_refused("wrong_inv3_then_lb", {3, 2}, false);
    return 0;
  }
  if (argc != 1) fail("usage: check [--wrong-invalid-before-valid-control]");

  constexpr uint32_t kSalt = 0x11335577u;
  const auto single_def = run_accepted("single_default", {0}, kSalt);
  const auto single_spr = run_accepted("single_spread", {1}, kSalt);
  const auto single_lb = run_accepted("single_load_balancing", {2}, kSalt);

  const std::pair<const char*, std::vector<int>> dup_valid[] = {
      {"dup_default_then_spread", {0, 1}},       {"dup_spread_then_default", {1, 0}},
      {"dup_default_then_lb", {0, 2}},           {"dup_lb_then_default", {2, 0}},
      {"dup_spread_then_lb", {1, 2}},            {"dup_lb_then_spread", {2, 1}},
  };
  for (const auto& [name, pols] : dup_valid) {
    const auto out = run_accepted(name, pols, kSalt);
    if (std::memcmp(single_lb.data(), out.data(), single_lb.size() * sizeof(BlockRecord)) != 0 ||
        std::memcmp(single_def.data(), single_spr.data(), single_def.size() * sizeof(BlockRecord)) != 0) {
      fail(std::string("duplicate valid policy output diverged from single control for ") + name);
    }
  }

  run_refused("inv3_then_lb", {3, 2}, true);
  run_refused("lb_then_inv3", {2, 3}, true);
  run_refused("inv99_then_lb", {99, 2}, true);
  run_refused("lb_then_inv99", {2, 99}, true);

  std::printf("PASS: 3 single controls, 6 duplicate valid pairs, 4 invalid-adjacent refusals, exact callbacks and untouched guards\n");
  return 0;
}
