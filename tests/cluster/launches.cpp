// SPDX-License-Identifier: Apache-2.0
// The launches of a GB10 capture with and without attributes for clusters, by cudaLaunchKernelEx in the emulator. Each is a process of its own, as a refusal stops it.
// This does not read the capture. It prints a line for each launch, and launches.py compares them.
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMIC_ADD_U32
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <initializer_list>
#include <string>
#include <vector>

namespace {
alignas(128) thread_local uint32_t smem[(49153 + 4096 + 3) / 4 + 1];
void region() { emu::shared_region(smem, sizeof smem); }

// Every thread of every block comes by once, and each block has the place that the launch gives it.
void regular(uint32_t* threads, uint32_t width) {
  const uint32_t size = width ? width : 1u, block = blockIdx.x;
  if (__clusterSizeInBlocks() != size || __clusterDimIsSpecified() != (width != 0) || __clusterRelativeBlockRank() != block % size || __clusterIdx().x != block / size ||
      __clusterGridDimInClusters().x != gridDim.x / size)
    emu::stop("another place in the clusters");
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  atomicAdd(&threads[block], 1u);
}

// What a stop stands for. Any other one is not among CUDA's errors here.
const struct { int status; const char* words; } kErrors[] = {
    {1, "cudaLaunchAttributePortableClusterSizeMode, which driver 580 of a GB10 refuses with cudaErrorInvalidValue"},
    {912, "a cluster without blocks in one dimension"},
    {912, "the dimensions of a cluster do not divide those of the grid"},
    {912, "a larger cluster than the 8 blocks of a portable one"},
    {912, "a larger cluster than a GB10 runs"},
};

int launch(bool allowed, int width, int mode, uint32_t block, uint32_t grid, size_t bytes) {
  cudaLaunchAttribute at[2] = {};
  unsigned count = 0;
  if (width >= 0) {
    at[count].id = cudaLaunchAttributeClusterDimension;
    at[count].val.clusterDim.x = unsigned(width);
    at[count].val.clusterDim.y = at[count].val.clusterDim.z = 1;
    count++;
  }
  if (mode == -2) {
    at[count].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[count++].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicyDefault;
  } else if (mode >= 0) {
    at[count].id = cudaLaunchAttributePortableClusterSizeMode;
    at[count++].val.portableClusterSizeMode = cudaLaunchAttributePortableClusterMode(mode);
  }
  emu::non_portable_clusters(regular, allowed);
  emu::blocks_together(16, region);
  std::vector<uint32_t> threads(grid);
  const cudaLaunchConfig_t c = {grid, block, bytes, nullptr, at, count};
  const int status = cudaLaunchKernelEx(&c, regular, threads.data(), uint32_t(width < 0 ? 0 : width));
  for (uint32_t n : threads)
    if (n != block) return 99;
  return status;
}

void line(bool allowed, int width, int mode = -1, uint32_t block = 32, uint32_t grid = 0, size_t bytes = 0) {
  if (!grid) grid = width > 0 ? 2 * uint32_t(width) : 2;
  int ends[2];
  if (pipe(ends)) exit(2);
  fflush(nullptr);
  const pid_t child = fork();
  if (child < 0) exit(2);
  if (!child) {
    prctl(PR_SET_DUMPABLE, 0);
    alarm(20);
    dup2(ends[1], 2);
    close(ends[0]);
    close(ends[1]);
    _exit(launch(allowed, width, mode, block, grid, bytes));
  }
  close(ends[1]);
  std::string said;
  char part[512];
  for (ssize_t n; (n = read(ends[0], part, sizeof part)) > 0;) said.append(part, size_t(n));
  close(ends[0]);
  int status = 0;
  if (waitpid(child, &status, 0) != child) exit(2);
  int result = WIFEXITED(status) && !WEXITSTATUS(status) && said.empty() ? 0 : -1;
  for (const auto& e : kErrors)
    if (WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT && said.rfind(std::string("cuda_emu: ") + e.words, 0) == 0) result = e.status;
  printf("%s %d %d %u %u %zu %d\n", allowed ? "allowed" : "portable", width, mode, block, grid, bytes, result);
  if (result < 0) printf("# status %x: %s\n", unsigned(status), said.substr(0, said.find('\n')).c_str());
}
}  // namespace

int main() {
  region();
  for (bool allowed : {false, true}) {
    for (int width = -1; width <= 16; width++) line(allowed, width);
    for (int mode : {-2, 0, 1, 2})
      for (int width : {-1, 2, 8, 9, 12, 13}) line(allowed, width, mode);
    for (int width : {1, 2, 3, 4, 5, 6, 8, 12})
      for (uint32_t block : {64u, 128u, 256u, 512u, 768u, 1024u}) line(allowed, width, -1, block);
    for (uint32_t grid : {1u, 3u, 4u, 1024u}) line(allowed, 2, -1, 32, grid);
    for (size_t bytes : {8192u, 24576u, 49152u, 49153u}) line(allowed, 2, -1, 32, 4, bytes);
  }
}
