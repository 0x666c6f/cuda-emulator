// SPDX-License-Identifier: Apache-2.0
// CPU-first fixture for preferred cluster fallback and incompatible-grid refusal,
// anchored to retained GB10 evidence in tests/cluster/preferred.json.
// Verifies exact reported geometry, rank, peer DSMEM membership, exact block/thread
// callback counts, untouched memory guards, and wrong-preference controls.

#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint64_t kGuardBefore = 0xCAFEBABEDEADBEEFULL;
constexpr uint64_t kGuardAfter = 0xF00DBAADA5A55A5AULL;
constexpr uint64_t kUntouchedSlot = 0x1122334455667788ULL;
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
  uint32_t peer_hash;
};

static_assert(sizeof(BlockRecord) == 16 * sizeof(uint32_t), "unexpected BlockRecord size");

struct SharedRefusalState {
  uint64_t guard_before[kGuardWords];
  std::atomic<uint32_t> block_callbacks;
  std::atomic<uint32_t> thread_callbacks;
  uint64_t output_words[16];
  uint64_t guard_after[kGuardWords];
};

struct FallbackCase {
  const char* key;
  dim3 grid;
  dim3 regular;
  dim3 preferred;
  const char* expected_forms;
  bool allow_non_portable;
};

struct RefusalCase {
  const char* key;
  dim3 grid;
  dim3 regular;
  dim3 preferred;
  const char* expected_diag;
};

void fail(const std::string& msg) {
  std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
  std::_Exit(1);
}

std::string read_file(const char* path) {
  std::ifstream in(path);
  if (!in) fail(std::string("cannot open retained evidence file: ") + path);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

void verify_json_entry(const std::string& json, const char* key, int want_status, const char* want_forms) {
  const std::string needle = std::string("\"") + key + "\": {";
  const size_t pos = json.find(needle);
  if (pos == std::string::npos) {
    fail(std::string("missing retained preferred.json key: ") + key);
  }
  const size_t end = json.find('}', pos);
  if (end == std::string::npos) {
    fail(std::string("unterminated preferred.json object for key: ") + key);
  }
  const std::string entry = json.substr(pos, end - pos + 1);
  const std::string status_str = std::string("\"status\": ") + std::to_string(want_status);
  if (entry.find(status_str) == std::string::npos) {
    fail(std::string("retained preferred.json status mismatch for ") + key + ": expected " + status_str);
  }
  if (want_forms) {
    const std::string forms_str = std::string("\"forms\": \"") + want_forms + "\"";
    if (entry.find(forms_str) == std::string::npos) {
      fail(std::string("retained preferred.json forms mismatch for ") + key + ": expected " + forms_str);
    }
  }
}

void fallback_kernel(BlockRecord* records, std::atomic<uint32_t>* block_callbacks,
                     std::atomic<uint32_t>* thread_callbacks) {
  thread_callbacks->fetch_add(1u, std::memory_order_relaxed);
  const uint32_t linear_block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  const uint32_t rank = __clusterRelativeBlockRank();
  const uint32_t size = __clusterSizeInBlocks();

  if (threadIdx.x == 0) {
    block_callbacks->fetch_add(1u, std::memory_order_relaxed);
    g_peer_slot[0] = linear_block + 1u;
  }

  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    uint32_t hash = 0;
    for (uint32_t r = 0; r < size; ++r) {
      const uint32_t* p = static_cast<const uint32_t*>(__cluster_map_shared_rank(&g_peer_slot[0], r));
      hash = hash * 1664525u + *p;
    }
    const dim3 cdim = __clusterDim();
    const dim3 cidx = __clusterIdx();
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
    rec.peer_hash = hash;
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
    if (linear < 16u) {
      state->output_words[linear] = 0xBAD0000000000000ULL | linear;
    }
  }
}

void run_fallback_case(const FallbackCase& c, dim3 expected_effective) {
  const uint32_t total_blocks = c.grid.x * c.grid.y * c.grid.z;
  const uint32_t eff_size = expected_effective.x * expected_effective.y * expected_effective.z;
  const size_t record_bytes = total_blocks * sizeof(BlockRecord);
  const size_t total_words = kGuardWords + (record_bytes / sizeof(uint64_t)) + kGuardWords;

  std::vector<uint64_t> buf(total_words, kUntouchedSlot);
  for (size_t i = 0; i < kGuardWords; ++i) {
    buf[i] = kGuardBefore ^ static_cast<uint64_t>(i);
    buf[total_words - kGuardWords + i] = kGuardAfter ^ static_cast<uint64_t>(i);
  }
  auto* records = reinterpret_cast<BlockRecord*>(buf.data() + kGuardWords);

  std::atomic<uint32_t> block_callbacks{0};
  std::atomic<uint32_t> thread_callbacks{0};

  cudaLaunchAttribute attrs[2] = {};
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = c.regular.x;
  attrs[0].val.clusterDim.y = c.regular.y;
  attrs[0].val.clusterDim.z = c.regular.z;
  attrs[1].id = cudaLaunchAttributePreferredClusterDimension;
  attrs[1].val.preferredClusterDim.x = c.preferred.x;
  attrs[1].val.preferredClusterDim.y = c.preferred.y;
  attrs[1].val.preferredClusterDim.z = c.preferred.z;

  if (c.allow_non_portable) {
    emu::non_portable_clusters(reinterpret_cast<const void*>(fallback_kernel), true);
  }
  emu::blocks_together(12, register_smem);
  const cudaLaunchConfig_t cfg = {c.grid, dim3(kThreadsPerBlock, 1, 1), 0, nullptr, attrs, 2};
  const int rc = cudaLaunchKernelEx(&cfg, fallback_kernel, records, &block_callbacks, &thread_callbacks);
  if (c.allow_non_portable) {
    emu::non_portable_clusters(reinterpret_cast<const void*>(fallback_kernel), false);
  }
  if (rc != 0) {
    fail(std::string("cudaLaunchKernelEx failed for ") + c.key);
  }

  const uint32_t got_blocks = block_callbacks.load(std::memory_order_acquire);
  const uint32_t got_threads = thread_callbacks.load(std::memory_order_acquire);
  if (got_blocks != total_blocks) {
    fail(std::string("block callback count mismatch for ") + c.key + ": got " + std::to_string(got_blocks) +
         ", expected " + std::to_string(total_blocks));
  }
  if (got_threads != total_blocks * kThreadsPerBlock) {
    fail(std::string("thread callback count mismatch for ") + c.key + ": got " + std::to_string(got_threads) +
         ", expected " + std::to_string(total_blocks * kThreadsPerBlock));
  }

  for (size_t i = 0; i < kGuardWords; ++i) {
    if (buf[i] != (kGuardBefore ^ static_cast<uint64_t>(i))) {
      fail(std::string("leading guard corrupted for ") + c.key);
    }
    if (buf[total_words - kGuardWords + i] != (kGuardAfter ^ static_cast<uint64_t>(i))) {
      fail(std::string("trailing guard corrupted for ") + c.key);
    }
  }

  for (uint32_t bz = 0; bz < c.grid.z; ++bz) {
    for (uint32_t by = 0; by < c.grid.y; ++by) {
      for (uint32_t bx = 0; bx < c.grid.x; ++bx) {
        const uint32_t linear = bx + c.grid.x * (by + c.grid.y * bz);
        const BlockRecord& r = records[linear];
        const uint32_t exp_cidx_x = bx / expected_effective.x;
        const uint32_t exp_cidx_y = by / expected_effective.y;
        const uint32_t exp_cidx_z = bz / expected_effective.z;
        const uint32_t exp_rel_x = bx % expected_effective.x;
        const uint32_t exp_rel_y = by % expected_effective.y;
        const uint32_t exp_rel_z = bz % expected_effective.z;
        const uint32_t exp_rank = exp_rel_x + expected_effective.x * (exp_rel_y + expected_effective.y * exp_rel_z);

        uint32_t exp_hash = 0;
        for (uint32_t rr = 0; rr < eff_size; ++rr) {
          const uint32_t px = exp_cidx_x * expected_effective.x + (rr % expected_effective.x);
          const uint32_t py = exp_cidx_y * expected_effective.y + ((rr / expected_effective.x) % expected_effective.y);
          const uint32_t pz = exp_cidx_z * expected_effective.z + (rr / (expected_effective.x * expected_effective.y));
          const uint32_t peer_linear = px + c.grid.x * (py + c.grid.y * pz);
          exp_hash = exp_hash * 1664525u + (peer_linear + 1u);
        }

        const bool ok = (r.specified == 1u) && (r.cdim_x == expected_effective.x) &&
                        (r.cdim_y == expected_effective.y) && (r.cdim_z == expected_effective.z) &&
                        (r.cidx_x == exp_cidx_x) && (r.cidx_y == exp_cidx_y) && (r.cidx_z == exp_cidx_z) &&
                        (r.rel_x == exp_rel_x) && (r.rel_y == exp_rel_y) && (r.rel_z == exp_rel_z) &&
                        (r.rank == exp_rank) && (r.size == eff_size) &&
                        (r.gdim_x == c.grid.x / expected_effective.x) &&
                        (r.gdim_y == c.grid.y / expected_effective.y) &&
                        (r.gdim_z == c.grid.z / expected_effective.z) && (r.peer_hash == exp_hash);
        if (!ok) {
          fail(std::string("geometry/rank/DSMEM mismatch at block ") + std::to_string(linear) + " for " + c.key +
               ": got cdim=" + std::to_string(r.cdim_x) + "x" + std::to_string(r.cdim_y) + "x" +
               std::to_string(r.cdim_z) + ", expected " + std::to_string(expected_effective.x) + "x" +
               std::to_string(expected_effective.y) + "x" + std::to_string(expected_effective.z));
        }
      }
    }
  }
}

void run_refusal_case(const RefusalCase& c) {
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

    cudaLaunchAttribute attrs[2] = {};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = c.regular.x;
    attrs[0].val.clusterDim.y = c.regular.y;
    attrs[0].val.clusterDim.z = c.regular.z;
    attrs[1].id = cudaLaunchAttributePreferredClusterDimension;
    attrs[1].val.preferredClusterDim.x = c.preferred.x;
    attrs[1].val.preferredClusterDim.y = c.preferred.y;
    attrs[1].val.preferredClusterDim.z = c.preferred.z;

    emu::blocks_together(12, register_smem);
    const cudaLaunchConfig_t cfg = {c.grid, dim3(kThreadsPerBlock, 1, 1), 0, nullptr, attrs, 2};
    cudaLaunchKernelEx(&cfg, refusal_probe_kernel, state);
    _exit(0);
  }

  close(pipefd[1]);
  std::string err_text;
  char chunk[256];
  ssize_t n = 0;
  while ((n = read(pipefd[0], chunk, sizeof chunk)) > 0) {
    err_text.append(chunk, static_cast<size_t>(n));
  }
  close(pipefd[0]);

  int status = 0;
  if (waitpid(pid, &status, 0) < 0) fail("waitpid failed");

  const bool aborted = (!WIFEXITED(status)) || (WEXITSTATUS(status) != 0);
  if (!aborted) {
    munmap(mem, sizeof(SharedRefusalState));
    fail(std::string("incompatible preferred launch unexpectedly succeeded for ") + c.key);
  }
  if (err_text.find(c.expected_diag) == std::string::npos) {
    munmap(mem, sizeof(SharedRefusalState));
    fail(std::string("missing diagnostic for ") + c.key + ": expected '" + c.expected_diag + "', got '" + err_text +
         "'");
  }
  const uint32_t bc = state->block_callbacks.load(std::memory_order_acquire);
  const uint32_t tc = state->thread_callbacks.load(std::memory_order_acquire);
  if (bc != 0u || tc != 0u) {
    munmap(mem, sizeof(SharedRefusalState));
    fail(std::string("refused preferred launch leaked callbacks for ") + c.key);
  }
  for (size_t i = 0; i < kGuardWords; ++i) {
    if (state->guard_before[i] != (kGuardBefore ^ static_cast<uint64_t>(i)) ||
        state->guard_after[i] != (kGuardAfter ^ static_cast<uint64_t>(i))) {
      munmap(mem, sizeof(SharedRefusalState));
      fail(std::string("refused preferred launch corrupted guard for ") + c.key);
    }
  }
  for (size_t i = 0; i < 16; ++i) {
    if (state->output_words[i] != kUntouchedSlot) {
      munmap(mem, sizeof(SharedRefusalState));
      fail(std::string("refused preferred launch touched output slot for ") + c.key);
    }
  }
  munmap(mem, sizeof(SharedRefusalState));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3) {
    fail("usage: check <preferred.json> [--wrong-preference-control]");
  }
  const bool wrong_control = (argc == 3 && std::strcmp(argv[2], "--wrong-preference-control") == 0);
  if (argc == 3 && !wrong_control) {
    fail("unknown flag; expected --wrong-preference-control");
  }

  const std::string golden = read_file(argv[1]);

  if (wrong_control) {
    // Deliberately wrong-preference control: expect preferred 14x1x1 to be active instead of falling back to 2x1x1.
    const FallbackCase probe = {"grid 28x1x1, cluster 2x1x1, preferred 14x1x1", dim3(28, 1, 1), dim3(2, 1, 1),
                                dim3(14, 1, 1), "rr", false};
    run_fallback_case(probe, probe.preferred);
    return 0;
  }

  const FallbackCase fallbacks[] = {
      {"grid 26x1x1, cluster 1x1x1, preferred 13x1x1", dim3(26, 1, 1), dim3(1, 1, 1), dim3(13, 1, 1), "rr", false},
      {"grid 28x1x1, cluster 2x1x1, preferred 14x1x1", dim3(28, 1, 1), dim3(2, 1, 1), dim3(14, 1, 1), "rr", false},
      {"grid 32x1x1, cluster 2x1x1, preferred 16x1x1", dim3(32, 1, 1), dim3(2, 1, 1), dim3(16, 1, 1), "rr", false},
      {"grid 48x1x1, cluster 2x1x1, preferred 24x1x1", dim3(48, 1, 1), dim3(2, 1, 1), dim3(24, 1, 1), "rr", false},
      {"grid 64x1x1, cluster 2x1x1, preferred 32x1x1", dim3(64, 1, 1), dim3(2, 1, 1), dim3(32, 1, 1), "rr", false},
      {"grid 16x8x1, cluster 2x1x1, preferred 8x4x1", dim3(16, 8, 1), dim3(2, 1, 1), dim3(8, 4, 1), "rrrr", false},
      {"grid 24x1x1, cluster 12x1x1, preferred 24x1x1, allowed", dim3(24, 1, 1), dim3(12, 1, 1), dim3(24, 1, 1), "r",
       true},
      {"grid 8x1x1, cluster 2x1x1, preferred 0x0x0", dim3(8, 1, 1), dim3(2, 1, 1), dim3(0, 0, 0), "rrrr", false},
  };

  const RefusalCase refusals[] = {
      {"grid 6x1x1, cluster 2x1x1, preferred 4x1x1", dim3(6, 1, 1), dim3(2, 1, 1), dim3(4, 1, 1),
       "the dimensions of a preferred cluster do not divide those of the grid"},
      {"grid 4x4x1, cluster 1x1x1, preferred 1x3x1", dim3(4, 4, 1), dim3(1, 1, 1), dim3(1, 3, 1),
       "the dimensions of a preferred cluster do not divide those of the grid"},
      {"grid 16x1x1, cluster 2x1x1, preferred 3x1x1", dim3(16, 1, 1), dim3(2, 1, 1), dim3(3, 1, 1),
       "the dimensions of a preferred cluster are not multiples of those of the cluster"},
      {"grid 4x4x2, cluster 2x1x1, preferred 2x1x2", dim3(4, 4, 2), dim3(2, 1, 1), dim3(2, 1, 2),
       "the dimensions of a preferred cluster are not multiples of those of the cluster"},
  };

  for (const auto& c : fallbacks) {
    verify_json_entry(golden, c.key, 0, c.expected_forms);
    run_fallback_case(c, c.regular);
  }
  for (const auto& r : refusals) {
    verify_json_entry(golden, r.key, 912, nullptr);
    run_refusal_case(r);
  }

  std::printf("PASS: %zu fallback launches, %zu incompatible-grid refusals, exact callbacks and untouched guards\n",
              sizeof(fallbacks) / sizeof(fallbacks[0]), sizeof(refusals) / sizeof(refusals[0]));
  return 0;
}
