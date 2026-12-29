// SPDX-License-Identifier: Apache-2.0
// Standalone CPU launch-geometry rejection fixture for the merged ordinary and
// preferred cluster launch interfaces (no __cluster_dims__ / PR #239 dependency).
// Verifies invalid grids, incompatible preferred shapes, mmap-backed callback
// suppression on every rejection, accepted controls, and exact retained GB10 rows.
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <string>

namespace {
#define T threadIdx.x
#define META __cluster_barrier_arrive(), __cluster_barrier_wait()

alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

std::atomic<uint32_t>* shared_callbacks = nullptr;
std::atomic<uint32_t>* shared_last_size = nullptr;

__global__ void k_regular() {
  if (T == 0) {
    shared_callbacks->fetch_add(1u, std::memory_order_relaxed);
    shared_last_size->store(__clusterSizeInBlocks(), std::memory_order_relaxed);
  }
  META;
}

int total_cases = 0, failures = 0, gb10_rejects = 0, gb10_accepts = 0, cpu_rejects = 0, cpu_accepts = 0;

struct Outcome {
  bool aborted = false;
  uint32_t callbacks = 0;
  uint32_t last_size = 0;
  std::string stderr_text;
};

Outcome run_isolated(const std::function<void()>& fn) {
  shared_callbacks->store(0u, std::memory_order_relaxed);
  shared_last_size->store(0u, std::memory_order_relaxed);
  int pipefd[2];
  if (pipe(pipefd) != 0) _exit(2);
  std::fflush(nullptr);
  const pid_t pid = fork();
  if (pid < 0) _exit(2);
  if (pid == 0) {
    prctl(PR_SET_DUMPABLE, 0);
    alarm(15);
    dup2(pipefd[1], 2);
    close(pipefd[0]);
    close(pipefd[1]);
    fn();
    _exit(0);
  }
  close(pipefd[1]);
  Outcome out;
  char buf[512];
  for (ssize_t n; (n = read(pipefd[0], buf, sizeof buf)) > 0;) out.stderr_text.append(buf, size_t(n));
  close(pipefd[0]);
  int status = 0;
  if (waitpid(pid, &status, 0) != pid) _exit(2);
  out.aborted = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
  out.callbacks = shared_callbacks->load(std::memory_order_relaxed);
  out.last_size = shared_last_size->load(std::memory_order_relaxed);
  return out;
}

void check_reject(bool gb10_covered, const std::string& name, const char* want_prefix, const std::function<void()>& fn) {
  ++total_cases;
  if (gb10_covered) ++gb10_rejects;
  else ++cpu_rejects;
  const Outcome o = run_isolated(fn);
  const std::string full_prefix = std::string("cuda_emu: ") + want_prefix;
  const bool ok = o.aborted && o.callbacks == 0u && o.stderr_text.rfind(full_prefix, 0) == 0;
  if (!ok) {
    ++failures;
    std::printf("WRONG [%s] %s: aborted=%d callbacks=%u want=%s got=%s\n", gb10_covered ? "GB10" : "CPU-only", name.c_str(), int(o.aborted), o.callbacks, want_prefix,
                o.stderr_text.c_str());
  }
}

void check_accept(bool gb10_covered, const std::string& name, uint32_t want_blocks, uint32_t want_csize, const std::function<void()>& fn) {
  ++total_cases;
  if (gb10_covered) ++gb10_accepts;
  else ++cpu_accepts;
  const Outcome o = run_isolated(fn);
  const bool ok = !o.aborted && o.stderr_text.empty() && o.callbacks == want_blocks && o.last_size == want_csize;
  if (!ok) {
    ++failures;
    std::printf("WRONG [%s] %s: aborted=%d callbacks=%u (want %u) csize=%u (want %u) stderr=%s\n", gb10_covered ? "GB10" : "CPU-only", name.c_str(), int(o.aborted), o.callbacks,
                want_blocks, o.last_size, want_csize, o.stderr_text.c_str());
  }
}

void launch_ex(void (*kernel)(), dim3 grid, bool has_cluster, dim3 cluster, bool has_pref, dim3 pref, bool allowed = false) {
  emu::non_portable_clusters(kernel, allowed);
  emu::blocks_together(12, region);
  cudaLaunchAttribute attrs[2] = {};
  unsigned n = 0;
  if (has_cluster) {
    attrs[n].id = cudaLaunchAttributeClusterDimension;
    attrs[n].val.clusterDim = {cluster.x, cluster.y, cluster.z};
    ++n;
  }
  if (has_pref) {
    attrs[n].id = cudaLaunchAttributePreferredClusterDimension;
    attrs[n].val.preferredClusterDim = {pref.x, pref.y, pref.z};
    ++n;
  }
  const cudaLaunchConfig_t cfg = {grid, dim3(32, 1, 1), 0, nullptr, n ? attrs : nullptr, n};
  cudaLaunchKernelEx(&cfg, kernel);
}

bool file_contains(const std::string& path, const std::string& needle) {
  std::ifstream in(path);
  if (!in.good()) return false;
  std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  return content.find(needle) != std::string::npos;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: cluster_geometry_reject PATH_TO_PREFERRED_JSON PATH_TO_OCCUPANCY_GB10_TXT\n");
    return 2;
  }
  const std::string preferred_json = argv[1], occupancy_txt = argv[2];
  void* mem = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (mem == MAP_FAILED) return 2;
  shared_callbacks = new (mem) std::atomic<uint32_t>(0);
  shared_last_size = new (static_cast<char*>(mem) + 64) std::atomic<uint32_t>(0);
  region();

  // ---- 1. Invalid grids on merged ordinary and preferred launch interfaces ----
  const char kEmptyGrid[] = "a launch of an empty grid";
  const char kLargeGrid[] = "a larger grid than a device takes";
  const char kNotDiv[] = "the dimensions of a cluster do not divide those of the grid";
  const char kPrefNotDiv[] = "the dimensions of a preferred cluster do not divide those of the grid";

  check_reject(false, "empty grid x=0 (regular)", kEmptyGrid, [] { launch_ex(k_regular, dim3(0, 1, 1), true, dim3(2, 1, 1), false, {}); });
  check_reject(false, "empty grid z=0 (preferred)", kEmptyGrid, [] { launch_ex(k_regular, dim3(4, 1, 0), true, dim3(2, 1, 1), true, dim3(4, 1, 1)); });
  check_reject(false, "oversized grid x > 2^31-1 (regular)", kLargeGrid, [] { launch_ex(k_regular, dim3(0x80000000u, 1, 1), false, {}, false, {}); });
  check_reject(false, "oversized grid z > 65535 (preferred)", kLargeGrid, [] { launch_ex(k_regular, dim3(4, 1, 65536u), true, dim3(2, 1, 1), true, dim3(4, 1, 1)); });

  // Retained GB10 occupancy row: portable width=2 grid=3 returns status 912.
  const char kOccGrid3Reject[] =
      "case portable width=2 mode=-1 threads=32 grid=3 smem=0 potential=912,912,-99 active=912,912,-99 launch=912,912 sync=0";
  if (!file_contains(occupancy_txt, kOccGrid3Reject)) {
    std::fprintf(stderr, "missing retained GB10 grid=3 cluster=2 evidence\n");
    return 2;
  }
  check_reject(true, "GB10-covered grid=3 not divisible by cluster=2", kNotDiv, [] { launch_ex(k_regular, dim3(3, 1, 1), true, dim3(2, 1, 1), false, {}); });
  check_reject(false, "grid=2x3x1 not divisible by cluster=2x2x1", kNotDiv, [] { launch_ex(k_regular, dim3(2, 3, 1), true, dim3(2, 2, 1), false, {}); });

  // ---- 2. Incompatible preferred shapes (all 10 status-912 rows in retained preferred.json) ----
  const char kPrefMult[] = "the dimensions of a preferred cluster are not multiples of those of the cluster";
  const char kPrefNoCluster[] = "a preferred cluster without a cluster dimension";
  const char kPrefZero[] = "a preferred cluster without blocks in one dimension";
  const char kPrefTooLarge[] = "a preferred cluster of more than 32 blocks";
  const char kTooLarge[] = "a larger cluster than a GB10 runs";

  const char* gb10_pref_912[] = {
      "\"grid 16x1x1, cluster 2x1x1, preferred 3x1x1\": {\n\"status\": 912",
      "\"grid 6x1x1, cluster 2x1x1, preferred 4x1x1\": {\n\"status\": 912",
      "\"grid 8x1x1, cluster none, preferred 4x1x1\": {\n\"status\": 912",
      "\"grid 8x1x1, cluster 0x0x0, preferred 4x1x1\": {\n\"status\": 912",
      "\"grid 8x1x1, cluster 4x1x1, preferred 2x1x1\": {\n\"status\": 912",
      "\"grid 8x1x1, cluster 2x1x1, preferred 4x0x1\": {\n\"status\": 912",
      "\"grid 4x4x2, cluster 2x1x1, preferred 2x1x2\": {\n\"status\": 912",
      "\"grid 4x4x1, cluster 1x1x1, preferred 1x3x1\": {\n\"status\": 912",
      "\"grid 4x4x1, cluster 1x2x1, preferred 1x3x1\": {\n\"status\": 912",
      "\"grid 32x1x1, cluster 16x1x1, preferred 16x1x1, allowed\": {\n\"status\": 912",
  };
  for (const char* entry : gb10_pref_912) {
    if (!file_contains(preferred_json, entry)) {
      std::fprintf(stderr, "missing retained preferred.json evidence: %s\n", entry);
      return 2;
    }
  }
  check_reject(true, "GB10 preferred 3x1x1 not multiple of 2x1x1", kPrefMult, [] { launch_ex(k_regular, dim3(16, 1, 1), true, dim3(2, 1, 1), true, dim3(3, 1, 1)); });
  check_reject(true, "GB10 preferred 4x1x1 does not divide grid 6x1x1", kPrefNotDiv, [] { launch_ex(k_regular, dim3(6, 1, 1), true, dim3(2, 1, 1), true, dim3(4, 1, 1)); });
  check_reject(true, "GB10 preferred 4x1x1 without cluster attr", kPrefNoCluster, [] { launch_ex(k_regular, dim3(8, 1, 1), false, {}, true, dim3(4, 1, 1)); });
  check_reject(true, "GB10 preferred 4x1x1 with cluster 0x0x0", kPrefNoCluster, [] { launch_ex(k_regular, dim3(8, 1, 1), true, dim3(0, 0, 0), true, dim3(4, 1, 1)); });
  check_reject(true, "GB10 preferred 2x1x1 smaller than cluster 4x1x1", kPrefMult, [] { launch_ex(k_regular, dim3(8, 1, 1), true, dim3(4, 1, 1), true, dim3(2, 1, 1)); });
  check_reject(true, "GB10 preferred 4x0x1 has zero dim", kPrefZero, [] { launch_ex(k_regular, dim3(8, 1, 1), true, dim3(2, 1, 1), true, dim3(4, 0, 1)); });
  check_reject(true, "GB10 preferred 2x1x2 differs in z from 2x1x1", kPrefMult, [] { launch_ex(k_regular, dim3(4, 4, 2), true, dim3(2, 1, 1), true, dim3(2, 1, 2)); });
  check_reject(true, "GB10 preferred 1x3x1 does not divide grid 4x4x1", kPrefNotDiv, [] { launch_ex(k_regular, dim3(4, 4, 1), true, dim3(1, 1, 1), true, dim3(1, 3, 1)); });
  check_reject(true, "GB10 preferred 1x3x1 not multiple of 1x2x1", kPrefMult, [] { launch_ex(k_regular, dim3(4, 4, 1), true, dim3(1, 2, 1), true, dim3(1, 3, 1)); });
  check_reject(true, "GB10 regular 16x1x1 allowed exceeds GB10 limit", kTooLarge, [] { launch_ex(k_regular, dim3(32, 1, 1), true, dim3(16, 1, 1), true, dim3(16, 1, 1), true); });
  check_reject(false, "preferred 34x1x1 exceeds driver-580 safety cap (32)", kPrefTooLarge, [] { launch_ex(k_regular, dim3(68, 1, 1), true, dim3(2, 1, 1), true, dim3(34, 1, 1)); });

  // ---- 3. Accepted controls backed by retained GB10 status-0 rows ----
  const char kOccGrid4Accept[] =
      "case portable width=2 mode=-1 threads=32 grid=4 smem=0 potential=0,0,8 active=0,0,48 launch=0,0 sync=0";
  const char kPrefGrid12Accept[] = "\"grid 12x1x1, cluster 2x1x1, preferred 4x1x1\": {\n\"status\": 0,";
  if (!file_contains(occupancy_txt, kOccGrid4Accept)) {
    std::fprintf(stderr, "missing retained GB10 grid=4 cluster=2 accepted control\n");
    return 2;
  }
  if (!file_contains(preferred_json, kPrefGrid12Accept)) {
    std::fprintf(stderr, "missing retained GB10 grid=12 cluster=2 preferred=4 accepted control\n");
    return 2;
  }
  check_accept(true, "control accepted: GB10 grid=4 cluster=2", 4, 2, [] { launch_ex(k_regular, dim3(4, 1, 1), true, dim3(2, 1, 1), false, {}); });
  check_accept(true, "control accepted: GB10 grid=12 cluster=2 preferred=4", 12, 4, [] { launch_ex(k_regular, dim3(12, 1, 1), true, dim3(2, 1, 1), true, dim3(4, 1, 1)); });

  // ---- 4. Callback-suppression self-check: a simulated premature callback before abort must be caught ----
  ++total_cases;
  const Outcome premature = run_isolated([] {
    shared_callbacks->fetch_add(1u, std::memory_order_relaxed);
    launch_ex(k_regular, dim3(6, 1, 1), true, dim3(2, 1, 1), true, dim3(4, 1, 1));
  });
  if (!premature.aborted || premature.callbacks != 1u) {
    ++failures;
    std::printf("WRONG [CPU-only] callback-suppression self-check: aborted=%d callbacks=%u\n", int(premature.aborted), premature.callbacks);
  }

  munmap(mem, 4096);
  std::printf("%d cases, %d not as declared (retained GB10: %d rejected, %d accepted; CPU-only: %d rejected, %d accepted, 1 premature-callback control; all rejected launches suppressed callbacks)\n",
              total_cases, failures, gb10_rejects, gb10_accepts, cpu_rejects, cpu_accepts);
  return failures != 0;
}
