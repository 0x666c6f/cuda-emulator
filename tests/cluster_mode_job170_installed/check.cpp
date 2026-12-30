// SPDX-License-Identifier: Apache-2.0
// Standalone CPU-first relocated replay of retained GB10 job 170 (tests/cluster_occupancy/gb10.txt)
// explicit portable cluster-size modes (cudaLaunchAttributePortableClusterSizeMode, modes 0/1/2)
// for width=-1 (no cluster dim) and width=2, verifying exact driver-580 refusal, mmap-backed
// untouched output sentinel (0 writes), and the valid width-2 scheduling control (mode=-2).
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

namespace {
#define T threadIdx.x
#define RANK __clusterRelativeBlockRank()
#define SIZE __clusterSizeInBlocks()
#define META __cluster_barrier_arrive(), __cluster_barrier_wait()

constexpr uint32_t kSentinel = 0x5A5A5A5Au;
alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

struct SharedState {
  std::atomic<uint32_t> callbacks;
  std::atomic<uint32_t> words[8];
};
SharedState* g_state = nullptr;

__global__ void k_probe() {
  if (T == 0u) {
    smem[0] = 0xC1000000u | (blockIdx.x + 1u);
  }
  META;
  if (T == 0u) {
    const uint32_t next = (RANK + 1u) % SIZE;
    const uint32_t peer_val = *static_cast<uint32_t*>(__cluster_map_shared_rank(smem, next));
    g_state->callbacks.fetch_add(1u, std::memory_order_relaxed);
    if (blockIdx.x < 8u) {
      g_state->words[blockIdx.x].store((SIZE << 16) | (peer_val & 0xFFFFu), std::memory_order_relaxed);
    }
  }
  META;
}

bool file_contains(const std::string& path, const std::string& needle) {
  std::ifstream in(path);
  if (!in) return false;
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  return text.find(needle) != std::string::npos;
}

struct ModeCase {
  const char* label;
  const char* gb10_row;
  int width;  // -1 => no cluster dimension attribute
  int mode;   // 0, 1, 2 => explicit portable mode (refused); -2 => default scheduling policy (accepted)
  uint32_t grid;
};

bool run_refused_case(const ModeCase& mc, const std::string& want_err) {
  g_state->callbacks.store(0u, std::memory_order_relaxed);
  for (uint32_t i = 0; i < 8u; ++i) g_state->words[i].store(kSentinel, std::memory_order_relaxed);

  int pipefd[2];
  if (pipe(pipefd) != 0) return false;
  std::fflush(nullptr);
  const pid_t pid = fork();
  if (pid < 0) return false;
  if (pid == 0) {
    prctl(PR_SET_DUMPABLE, 0);
    alarm(15);
    dup2(pipefd[1], 2);
    close(pipefd[0]);
    close(pipefd[1]);
    region();
    emu::blocks_together(4u, region);
    cudaLaunchAttribute attrs[2] = {};
    unsigned nattrs = 0u;
    if (mc.width >= 0) {
      attrs[nattrs].id = cudaLaunchAttributeClusterDimension;
      attrs[nattrs].val.clusterDim = {static_cast<unsigned>(mc.width), 1u, 1u};
      ++nattrs;
    }
    attrs[nattrs].id = cudaLaunchAttributePortableClusterSizeMode;
    attrs[nattrs].val.portableClusterSizeMode = static_cast<cudaLaunchAttributePortableClusterMode>(mc.mode);
    ++nattrs;
    const cudaLaunchConfig_t cfg = {dim3(mc.grid, 1u, 1u), dim3(32u, 1u, 1u), 64u, nullptr, attrs, nattrs};
    cudaLaunchKernelEx(&cfg, k_probe);
    _exit(0);
  }
  close(pipefd[1]);
  std::string err;
  char buf[512];
  for (ssize_t n; (n = read(pipefd[0], buf, sizeof buf)) > 0;) err.append(buf, static_cast<size_t>(n));
  close(pipefd[0]);
  int status = 0;
  if (waitpid(pid, &status, 0) != pid) return false;

  const bool aborted = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
  const bool msg_ok = err.rfind(want_err, 0) == 0;
  const uint32_t cb = g_state->callbacks.load(std::memory_order_relaxed);
  bool sentinel_intact = true;
  for (uint32_t i = 0; i < 8u; ++i) {
    if (g_state->words[i].load(std::memory_order_relaxed) != kSentinel) sentinel_intact = false;
  }
  if (!aborted || !msg_ok || cb != 0u || !sentinel_intact) {
    std::fprintf(stderr, "FAIL %s: aborted=%d msg_ok=%d callbacks=%u sentinel_intact=%d stderr=%s\n",
                 mc.label, int(aborted), int(msg_ok), cb, int(sentinel_intact), err.c_str());
    return false;
  }
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "Usage: %s <path_to_cluster_occupancy_gb10.txt>\n", argv[0]);
    return 2;
  }
  const std::string gb10_txt = argv[1];

  void* mem = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (mem == MAP_FAILED) return 2;
  g_state = new (mem) SharedState();

  const ModeCase refused[] = {
      {"portable width=-1 mode=0", "case portable width=-1 mode=0 threads=32 grid=2 smem=0 potential=1,1,-99 active=1,1,-99 launch=1,1 sync=0", -1, 0, 2u},
      {"portable width=-1 mode=1", "case portable width=-1 mode=1 threads=32 grid=2 smem=0 potential=1,1,-99 active=1,1,-99 launch=1,1 sync=0", -1, 1, 2u},
      {"portable width=-1 mode=2", "case portable width=-1 mode=2 threads=32 grid=2 smem=0 potential=1,1,-99 active=1,1,-99 launch=1,1 sync=0", -1, 2, 2u},
      {"portable width=2 mode=0", "case portable width=2 mode=0 threads=32 grid=4 smem=0 potential=1,1,-99 active=1,1,-99 launch=1,1 sync=0", 2, 0, 4u},
      {"portable width=2 mode=1", "case portable width=2 mode=1 threads=32 grid=4 smem=0 potential=1,1,-99 active=1,1,-99 launch=1,1 sync=0", 2, 1, 4u},
      {"portable width=2 mode=2", "case portable width=2 mode=2 threads=32 grid=4 smem=0 potential=1,1,-99 active=1,1,-99 launch=1,1 sync=0", 2, 2, 4u},
  };
  const char* kValidSchedRow =
      "case portable width=2 mode=-2 threads=32 grid=4 smem=0 potential=0,0,8 active=0,0,48 launch=0,0 sync=0";
  const std::string kWantErr =
      "cuda_emu: cudaLaunchAttributePortableClusterSizeMode, which driver 580 of a GB10 refuses with cudaErrorInvalidValue: allow the size for the kernel";

  for (const ModeCase& mc : refused) {
    if (!file_contains(gb10_txt, mc.gb10_row)) {
      std::fprintf(stderr, "FAIL missing retained job-170 row for %s\n", mc.label);
      munmap(mem, 4096);
      return 2;
    }
    if (!run_refused_case(mc, kWantErr)) {
      munmap(mem, 4096);
      return 1;
    }
  }

  if (!file_contains(gb10_txt, kValidSchedRow)) {
    std::fprintf(stderr, "FAIL missing retained job-170 valid width=2 mode=-2 row\n");
    munmap(mem, 4096);
    return 2;
  }

  // Valid width-2 scheduling control (mode=-2 => cudaClusterSchedulingPolicyDefault).
  g_state->callbacks.store(0u, std::memory_order_relaxed);
  for (uint32_t i = 0; i < 8u; ++i) g_state->words[i].store(kSentinel, std::memory_order_relaxed);
  region();
  emu::blocks_together(2u, region);
  cudaLaunchAttribute attrs[2] = {};
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim = {2u, 1u, 1u};
  attrs[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
  attrs[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicyDefault;
  const cudaLaunchConfig_t cfg = {dim3(4u, 1u, 1u), dim3(32u, 1u, 1u), 64u, nullptr, attrs, 2u};
  const int err = cudaLaunchKernelEx(&cfg, k_probe);
  if (err != 0 || g_state->callbacks.load(std::memory_order_relaxed) != 4u) {
    std::fprintf(stderr, "FAIL valid width=2 scheduling control: err=%d callbacks=%u\n",
                 err, g_state->callbacks.load(std::memory_order_relaxed));
    munmap(mem, 4096);
    return 1;
  }
  for (uint32_t b = 0; b < 4u; ++b) {
    const uint32_t want_peer = (b / 2u) * 2u + ((b % 2u + 1u) % 2u) + 1u;
    const uint32_t want = (2u << 16) | want_peer;
    const uint32_t got = g_state->words[b].load(std::memory_order_relaxed);
    if (got != want) {
      std::fprintf(stderr, "FAIL valid width=2 scheduling control block %u: got=0x%08x want=0x%08x\n", b, got, want);
      munmap(mem, 4096);
      return 1;
    }
  }
  for (uint32_t b = 4u; b < 8u; ++b) {
    if (g_state->words[b].load(std::memory_order_relaxed) != kSentinel) {
      std::fprintf(stderr, "FAIL trailing guard slot %u was overwritten\n", b);
      munmap(mem, 4096);
      return 1;
    }
  }

  munmap(mem, 4096);
  std::printf("PASS cluster_mode_job170_installed: 6 job-170 explicit portable mode refusals (width=-1,2 x mode=0,1,2; untouched sentinels) + valid width=2 scheduling control verified\n");
  return 0;
}
