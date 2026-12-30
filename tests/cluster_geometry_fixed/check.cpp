// SPDX-License-Identifier: Apache-2.0
// Which grids and cluster sizes a kernel with __cluster_dims__(2, 1, 1) takes, held to a GB10, and that a refused launch runs no block.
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
#include <cstring>
#include <fstream>
#include <map>
#include <string>

namespace {
alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

struct Seen {
  std::atomic<uint32_t> blocks, size;
};
Seen* seen = nullptr; // shared with the children

__global__ __cluster_dims__(2, 1, 1) void k_fixed2() {
  if (threadIdx.x == 0) {
    seen->blocks.fetch_add(1u);
    seen->size.store(__clusterSizeInBlocks());
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
}
__global__ __cluster_dims__(0, 1, 1) void k_fixed_zero() {
  if (threadIdx.x == 0) seen->blocks.fetch_add(1u);
}

struct Case {
  const char* name;
  dim3 grid;
  bool has_cluster;
  dim3 cluster;
  bool has_preferred;
  dim3 preferred;
  const char* why; // the message of a refusal; null: the launch runs
  bool zero = false, early = false;
};

const char kDivide[] = "the dimensions of a cluster do not divide those of the grid";
const char kPreferredDivide[] = "the dimensions of a preferred cluster do not divide those of the grid";
const char kMultiple[] = "the dimensions of a preferred cluster are not multiples of those of the cluster in x and y, and the same in z";
const char kPreferredZero[] = "a preferred cluster without blocks in one dimension";
const char kMismatch[] = "cluster dimension does not match the kernel's __cluster_dims__";

struct Result {
  bool refused = false;
  uint32_t blocks = 0, size = 0;
  std::string said;
};

Result launch(const Case& c) {
  seen->blocks = 0;
  seen->size = 0;
  int fd[2];
  if (pipe(fd)) _exit(2);
  std::fflush(nullptr);
  const pid_t child = fork();
  if (child < 0) _exit(2);
  if (!child) {
    prctl(PR_SET_DUMPABLE, 0); // no crash report for each refusal
    alarm(15);
    dup2(fd[1], 2);
    close(fd[0]);
    close(fd[1]);
    if (c.early) seen->blocks.fetch_add(1u);
    emu::blocks_together(12, region);
    cudaLaunchAttribute attrs[2] = {};
    unsigned n = 0;
    if (c.has_cluster) {
      attrs[n].id = cudaLaunchAttributeClusterDimension;
      attrs[n++].val.clusterDim = {c.cluster.x, c.cluster.y, c.cluster.z};
    }
    if (c.has_preferred) {
      attrs[n].id = cudaLaunchAttributePreferredClusterDimension;
      attrs[n++].val.preferredClusterDim = {c.preferred.x, c.preferred.y, c.preferred.z};
    }
    const cudaLaunchConfig_t cfg = {c.grid, dim3(32, 1, 1), 0, nullptr, n ? attrs : nullptr, n};
    cudaLaunchKernelEx(&cfg, c.zero ? k_fixed_zero : k_fixed2);
    _exit(0);
  }
  close(fd[1]);
  Result r;
  char part[512];
  for (ssize_t n; (n = read(fd[0], part, sizeof part)) > 0;) r.said.append(part, size_t(n));
  close(fd[0]);
  int status = 0;
  if (waitpid(child, &status, 0) != child) _exit(2);
  r.refused = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
  if (!r.refused && (!WIFEXITED(status) || WEXITSTATUS(status))) r.said += "(ended abnormally)";
  r.blocks = seen->blocks;
  r.size = seen->size;
  return r;
}

struct Device {
  unsigned status = 0, blocks = 0, size = 0;
};

bool agrees(const Case& c, const Device& want, bool loud = true) {
  const Result r = launch(c);
  const std::string message = c.why ? std::string("cuda_emu: ") + c.why + " (" : "";
  const bool ok = r.refused == (want.status != 0) && r.blocks == want.blocks && r.size == want.size &&
                  (c.why ? r.said.compare(0, message.size(), message) == 0 : r.said.empty());
  if (!ok && loud) std::printf("WRONG %s: refused=%d blocks=%u size=%u, wanted status=%u blocks=%u size=%u: %s\n", c.name, int(r.refused), r.blocks, r.size, want.status, want.blocks, want.size, r.said.c_str());
  return ok;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  void* const memory = mmap(nullptr, sizeof(Seen), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (memory == MAP_FAILED) return 2;
  seen = new (memory) Seen{};
  region();

  // The rows of the two captures.
  std::map<std::string, Device> device;
  std::string line;
  for (std::ifstream in(argv[1]); std::getline(in, line);) {
    char name[64];
    Device d;
    unsigned grid, last, sync;
    if (std::sscanf(line.c_str(), "case %63s blocks= %u launch=%u last=%u sync=%u callbacks=%u cluster_size=%u", name, &grid, &d.status, &last, &sync, &d.blocks, &d.size) != 7) continue;
    if (last != d.status || sync || !device.emplace(name, d).second) return std::printf("a bad row: %s\n", line.c_str()), 2;
  }
  device.erase("ctrl_regular_grid12_c2_p4"); // of a kernel without the qualifier: tests/cluster/preferred.json has this launch
  for (std::ifstream in(argv[2]); std::getline(in, line);) {
    int width, mode;
    unsigned threads, grid, smem_bytes, first, last;
    if (std::sscanf(line.c_str(), "case fixed width=%d mode=%d threads=%u grid=%u smem=%u", &width, &mode, &threads, &grid, &smem_bytes) != 5) continue;
    const size_t at = line.find(" launch=");
    if (at == std::string::npos || std::sscanf(line.c_str() + at, " launch=%u,%u", &first, &last) != 2 || first != last) return std::printf("a bad row: %s\n", line.c_str()), 2;
    if (first) device["width " + std::to_string(width) + " grid " + std::to_string(grid)] = {first, 0, 0};
  }

  const dim3 none(0, 0, 0), two(2, 1, 1), four(4, 1, 1);
  const Case held[] = {
      {"ctrl_fixed2_grid4_c2", four, true, two, false, none, nullptr},
      {"ctrl_fixed2_grid4_noattr", four, false, none, false, none, nullptr},
      {"fixed2_grid3_noattr", dim3(3, 1, 1), false, none, false, none, kDivide},
      {"fixed2_grid8_noattr_p4", dim3(8, 1, 1), false, none, true, four, nullptr},
      {"fixed2_grid12_noattr_p3", dim3(12, 1, 1), false, none, true, dim3(3, 1, 1), kMultiple},
      {"fixed2_grid6_noattr_p4", dim3(6, 1, 1), false, none, true, four, kPreferredDivide},
      {"fixed2_grid4x4x2_noattr_p2x1x2", dim3(4, 4, 2), false, none, true, dim3(2, 1, 2), kMultiple},
      {"fixed2_grid8_noattr_p4x0x1", dim3(8, 1, 1), false, none, true, dim3(4, 0, 1), kPreferredZero},
      {"fixed2_grid8_c2_p4", dim3(8, 1, 1), true, two, true, four, nullptr},
      {"fixed2_grid12_c2_p3", dim3(12, 1, 1), true, two, true, dim3(3, 1, 1), kMultiple},
      {"fixed2_grid6_c2_p4", dim3(6, 1, 1), true, two, true, four, kPreferredDivide},
      {"fixed2_grid4x4x2_c2_p2x1x2", dim3(4, 4, 2), true, two, true, dim3(2, 1, 2), kMultiple},
      {"fixed2_grid8_c2_p4x0x1", dim3(8, 1, 1), true, two, true, dim3(4, 0, 1), kPreferredZero},
      {"width 0 grid 2", two, true, dim3(0, 1, 1), false, none, kMismatch},
      {"width 1 grid 2", two, true, dim3(1, 1, 1), false, none, kMismatch},
      {"width 3 grid 6", dim3(6, 1, 1), true, dim3(3, 1, 1), false, none, kMismatch},
      {"width 4 grid 8", dim3(8, 1, 1), true, four, false, none, kMismatch},
  };
  int bad = 0, refused = 0, caught = 0;
  for (const Case& c : held) {
    const auto d = device.find(c.name);
    if (d == device.end()) {
      std::printf("WRONG: no GB10 row for %s\n", c.name);
      ++bad;
      continue;
    }
    refused += d->second.status != 0;
    bad += !agrees(c, d->second);
    Device other = d->second; // the comparison must see the opposite answer
    other.status = other.status ? 0 : 912;
    caught += !agrees(c, other, false);
    device.erase(d);
  }
  for (const auto& d : device) std::printf("WRONG: no launch for the GB10 row %s\n", d.first.c_str()), ++bad;

  // On the CPU only.
  const Case own[] = {
      {"empty grid, y = 0", dim3(2, 0, 1), false, none, false, none, "a launch of an empty grid"},
      {"grid y > 65535", dim3(2, 65536u, 1), false, none, false, none, "a larger grid than a device takes"},
      {"__cluster_dims__(0, 1, 1)", two, false, none, false, none, "a cluster without blocks in one dimension", true},
  };
  for (const Case& c : own) bad += !agrees(c, {912, 0, 0});
  Case early = held[5]; // a block that runs before the refusal
  early.early = true;
  caught += !agrees(early, {912, 0, 0}, false);

  const int cases = int(sizeof held / sizeof *held), controls = cases + 1;
  std::printf("%d launches held to a GB10 (%d refused), %d on the CPU only, %d wrong; %d of %d wrong answers noticed\n", cases, refused, int(sizeof own / sizeof *own), bad, caught, controls);
  return bad || caught != controls;
}
