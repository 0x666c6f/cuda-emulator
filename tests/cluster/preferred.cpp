// SPDX-License-Identifier: Apache-2.0
// One launch of preferred.h in the emulator, as a refusal stops the process: preferred OUTPUT NUMBER TIMES SEED FORMS.
// TIMES: how many of the largest clusters are there at once. FORMS: a letter for each part of the grid that a preferred cluster covers, x first: P for the preferred cluster, r for
// regular ones, or - to leave it to the emulator.
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMIC_ADD_U32
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <sys/prctl.h>

#include <cstdio>
#include <string>

#include "preferred.h"

alignas(128) thread_local uint32_t smem[(64 + 4096) / 4 + 32];

int main(int count, char** args) {
  prctl(PR_SET_DUMPABLE, 0); // preferred.py starts this for each refusal: no crash report
  const std::vector<Preferred> all = preferred_launches();
  if (count != 6 || size_t(atoi(args[2])) >= all.size()) return 2;
  const Preferred launch = all[size_t(atoi(args[2]))];
  puts(launch.name().c_str());
  fflush(stdout);
  const auto region = [] { emu::shared_region(smem, sizeof smem); };
  region();
  emu::B.rng = strtoull(args[4], nullptr, 10);
  emu::blocks_together(uint32_t(atoi(args[3])) * emu::kLargestCluster, region);
  const std::string forms = args[5];
  if (forms != "-")
    emu::choose_clusters([&](uint3 at) { return forms.at(at.x + launch.grid.x / launch.preferred.x * (at.y + launch.grid.y / launch.preferred.y * at.z)) == 'P'; });
  std::vector<uint32_t> out(kGeometryWords * launch.blocks());
  cudaLaunchAttribute at[2] = {};
  const unsigned n = attributes(launch, at);
  const cudaLaunchConfig_t c = {dim3(launch.grid.x, launch.grid.y, launch.grid.z), launch.threads, 64, nullptr, at, n};
  emu::non_portable_clusters(k_geometry, launch.allowed);
  Result r = {launch.name(), {uint32_t(cudaLaunchKernelEx(&c, k_geometry, out.data(), launch.cycles)), 0, 0}};
  r.words.insert(r.words.end(), out.begin(), out.end());
  return !write(args[1], {r});
}
