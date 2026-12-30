// SPDX-License-Identifier: Apache-2.0
// Standalone test delta over merged #231 (`cluster_launches`, which already replays all 196
// in-tree rows): verifies attribute-17 rejection from a relocated installed package across
// all 3 mode values (0, 1, 2) on both portable and allowed kernels using retained
// tests/cluster/launches.txt evidence, then verifies ordinary cluster launches still work.
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <signal.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {
#define T threadIdx.x
#define RANK __clusterRelativeBlockRank()
#define SIZE __clusterSizeInBlocks()
#define META __cluster_barrier_arrive(), __cluster_barrier_wait()

alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

__global__ void k_portable() {}
__global__ void k_allowed() {}

__global__ void k_ordinary(uint32_t* out_size, uint32_t* out_peer) {
  if (T == 0) smem[0] = blockIdx.x + 1u;
  META;
  if (T == 0) {
    const uint32_t next = (RANK + 1u) % SIZE;
    out_size[blockIdx.x] = SIZE;
    out_peer[blockIdx.x] = *static_cast<uint32_t*>(__cluster_map_shared_rank(smem, next));
  }
  META;
}

struct ModeRow {
  std::string kind;
  int width = -1, mode = -1, threads = 32, grid = 2, smem_bytes = 0, status = 0;
};

std::vector<ModeRow> load_delta_attr17_rows(const char* path) {
  std::ifstream in(path);
  if (!in.good()) {
    std::fprintf(stderr, "could not open %s\n", path);
    std::exit(2);
  }
  std::vector<ModeRow> rows;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    ModeRow r;
    char kind[32] = {};
    if (std::sscanf(line.c_str(), "%31s %d %d %d %d %d %d", kind, &r.width, &r.mode, &r.threads, &r.grid, &r.smem_bytes, &r.status) != 7) continue;
    r.kind = kind;
    // Representative retained delta: all 3 mode values (0, 1, 2) for portable width=2 and allowed width=12.
    if (r.mode >= 0 && ((r.kind == "portable" && r.width == 2) || (r.kind == "allowed" && r.width == 12))) rows.push_back(r);
  }
  return rows;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: cluster_mode_consumer PATH_TO_LAUNCHES_TXT\n");
    return 2;
  }
  region();
  const std::vector<ModeRow> rows = load_delta_attr17_rows(argv[1]);
  if (rows.size() != 6) {
    std::fprintf(stderr, "expected 6 representative attribute-17 rows (3 modes x portable/allowed), got %zu\n", rows.size());
    return 2;
  }
  const std::string kWant =
      "cuda_emu: cudaLaunchAttributePortableClusterSizeMode, which driver 580 of a GB10 refuses with cudaErrorInvalidValue: allow the size for the kernel";

  int failures = 0;
  for (const ModeRow& r : rows) {
    if (r.status != 1) {
      std::fprintf(stderr, "WRONG row %s width=%d mode=%d has GB10 status %d != 1\n", r.kind.c_str(), r.width, r.mode, r.status);
      return 2;
    }
    int pipefd[2];
    if (pipe(pipefd) != 0) return 2;
    std::fflush(nullptr);
    const pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
      prctl(PR_SET_DUMPABLE, 0);
      alarm(15);
      dup2(pipefd[1], 2);
      close(pipefd[0]);
      close(pipefd[1]);
      void (*kernel)() = r.kind == "allowed" ? k_allowed : k_portable;
      emu::non_portable_clusters(kernel, r.kind == "allowed");
      emu::blocks_together(12, region);
      cudaLaunchAttribute attrs[2] = {};
      unsigned nattrs = 0;
      if (r.width >= 0) {
        attrs[nattrs].id = cudaLaunchAttributeClusterDimension;
        attrs[nattrs].val.clusterDim = {unsigned(r.width), 1u, 1u};
        ++nattrs;
      }
      attrs[nattrs].id = cudaLaunchAttributePortableClusterSizeMode;
      attrs[nattrs].val.portableClusterSizeMode = static_cast<cudaLaunchAttributePortableClusterMode>(r.mode);
      ++nattrs;
      const cudaLaunchConfig_t cfg = {dim3(unsigned(r.grid), 1, 1), dim3(unsigned(r.threads), 1, 1), size_t(r.smem_bytes), nullptr, attrs, nattrs};
      cudaLaunchKernelEx(&cfg, kernel);
      _exit(0);
    }
    close(pipefd[1]);
    std::string err;
    char buf[512];
    for (ssize_t n; (n = read(pipefd[0], buf, sizeof buf)) > 0;) err.append(buf, size_t(n));
    close(pipefd[0]);
    int status = 0;
    if (waitpid(pid, &status, 0) != pid) return 2;
    const bool rejected = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT && err.rfind(kWant, 0) == 0;
    if (!rejected) {
      ++failures;
      std::printf("WRONG %s width=%d mode=%d: status=0x%x stderr=%s\n", r.kind.c_str(), r.width, r.mode, unsigned(status), err.c_str());
    }
  }
  if (failures) {
    std::printf("%d of %zu attribute-17 rows were not rejected as expected\n", failures, rows.size());
    return 1;
  }

  // After all 6 representative rejections, ordinary cluster launches must still work cleanly.
  // 1. Portable 2x1x1 cluster with default scheduling policy (attribute 5).
  {
    std::vector<uint32_t> sizes(4, 0), peers(4, 0);
    emu::blocks_together(12, region);
    cudaLaunchAttribute attrs[2] = {};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {2u, 1u, 1u};
    attrs[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    attrs[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicyDefault;
    const cudaLaunchConfig_t cfg = {dim3(4, 1, 1), dim3(32, 1, 1), 64, nullptr, attrs, 2};
    cudaLaunchKernelEx(&cfg, k_ordinary, sizes.data(), peers.data());
    for (uint32_t b = 0; b < 4; ++b) {
      const uint32_t want_peer = (b / 2) * 2 + ((b % 2 + 1) % 2) + 1;
      if (sizes[b] != 2u || peers[b] != want_peer) {
        std::fprintf(stderr, "WRONG ordinary portable launch block %u: size=%u peer=%u\n", b, sizes[b], peers[b]);
        return 1;
      }
    }
  }
  // 2. Non-portable 12x1x1 cluster with per-kernel opt-in.
  {
    std::vector<uint32_t> sizes(12, 0), peers(12, 0);
    emu::non_portable_clusters(k_ordinary, true);
    emu::blocks_together(12, region);
    cudaLaunchAttribute attrs[1] = {};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {12u, 1u, 1u};
    const cudaLaunchConfig_t cfg = {dim3(12, 1, 1), dim3(32, 1, 1), 64, nullptr, attrs, 1};
    cudaLaunchKernelEx(&cfg, k_ordinary, sizes.data(), peers.data());
    for (uint32_t b = 0; b < 12; ++b) {
      const uint32_t want_peer = ((b + 1) % 12) + 1;
      if (sizes[b] != 12u || peers[b] != want_peer) {
        std::fprintf(stderr, "WRONG ordinary non-portable launch block %u: size=%u peer=%u\n", b, sizes[b], peers[b]);
        return 1;
      }
    }
  }

  std::printf("6 installed attribute-17 rejections (modes 0/1/2 x portable/allowed) verified; post-rejection portable (2x1x1) and non-portable (12x1x1) launches succeeded\n");
  return 0;
}
