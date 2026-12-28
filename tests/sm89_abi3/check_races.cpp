// SPDX-License-Identifier: Apache-2.0
// Negative checks mirroring the sm_89 racecheck/synccheck comparison recorded in README.md.
#include "api.h"
#define CUDA_EMU_ATOMIC_ADD_U32
#define CUDA_EMU_ATOMIC_MAX_U32
#include "cuda_builtins.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>

namespace {
constexpr uint32_t kSmem = 512 * 4;
alignas(128) uint8_t shared[kSmem + 4096];
alignas(16) uint32_t cp_src[512];
__shared__ uint32_t s_auto[64];
volatile uint32_t sink;

int print_observations(const char* path) {
  std::ifstream in(path);
  if (!in) return fprintf(stderr, "cannot open %s\n", path), 2;
  const std::map<std::string, std::pair<std::string, std::string>> expected = {
      {"race_cpasync", {"racecheck", "9"}},
      {"race_static_shfl", {"racecheck", "9"}},
      {"syncwarp_sites", {"synccheck", "0"}},
      {"syncwarp_round_skip", {"synccheck", "0"}},
      {"static_atomic_add", {"racecheck", "0"}},
      {"static_atomic_max", {"racecheck", "0"}},
      {"static_memcpy12", {"racecheck", "9"}},
      {"static_memset16", {"racecheck", "9"}},
      {"static_memcpy64", {"racecheck", "9"}},
      {"cpasync_ldmatrix", {"racecheck", "9"}},
      {"syncthreads_round_skip", {"synccheck", "9"}},
      {"syncthreads_sites", {"synccheck", "9"}},
  };
  std::set<std::string> seen;
  std::string line, gpu, arch, driver, cuda;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    if (line.compare(0, 4, "gpu ") == 0) {
      if (!gpu.empty() || line.size() <= 4) return fprintf(stderr, "invalid/duplicate gpu header\n"), 1;
      gpu = line.substr(4);
    } else if (line.compare(0, 5, "arch ") == 0) {
      if (!arch.empty() || line.size() <= 5) return fprintf(stderr, "invalid/duplicate arch header\n"), 1;
      arch = line.substr(5);
    } else if (line.compare(0, 7, "driver ") == 0) {
      if (!driver.empty() || line.size() <= 7) return fprintf(stderr, "invalid/duplicate driver header\n"), 1;
      driver = line.substr(7);
    } else if (line.compare(0, 5, "cuda ") == 0) {
      if (!cuda.empty() || line.size() <= 5) return fprintf(stderr, "invalid/duplicate cuda header\n"), 1;
      cuda = line.substr(5);
    } else if (line.compare(0, 4, "obs ") == 0) {
      std::istringstream iss(line.substr(4));
      std::string name, tool, rc_str, note, extra;
      if (!(iss >> name >> tool >> rc_str >> note) || (iss >> extra))
        return fprintf(stderr, "malformed obs line: %s\n", line.c_str()), 1;
      const auto it = expected.find(name);
      if (it == expected.end())
        return fprintf(stderr, "unknown observation case '%s'\n", name.c_str()), 1;
      if (tool != it->second.first || rc_str != it->second.second)
        return fprintf(stderr, "mismatched (tool, rc) for '%s': got (%s, %s), want (%s, %s)\n",
                       name.c_str(), tool.c_str(), rc_str.c_str(), it->second.first.c_str(), it->second.second.c_str()), 1;
      if (!seen.insert(name).second)
        return fprintf(stderr, "duplicate observation case '%s'\n", name.c_str()), 1;
    } else {
      return fprintf(stderr, "unexpected observation line: %s\n", line.c_str()), 1;
    }
  }
  if (gpu.empty() || arch.empty() || driver.empty() || cuda.empty() || seen.size() != expected.size()) {
    fprintf(stderr, "incomplete device observation profile: %s (obs=%zu/%zu)\n", path, seen.size(), expected.size());
    return 1;
  }
  // Explicitly tag this quirk profile with the exact GPU tuple so other GPUs record their own.
  printf("device=%s arch=%s driver=%s cuda=%s observations=%zu (scoped to this GPU only; emulator remains strict across all GPUs)\n",
         gpu.c_str(), arch.c_str(), driver.c_str(), cuda.c_str(), seen.size());
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  if (argc == 3 && !strcmp(argv[1], "observations")) return print_observations(argv[2]);
  if (argc != 2) return 2;
  const char* mode = argv[1];
  uint32_t* const ds = reinterpret_cast<uint32_t*>(shared);
  for (uint32_t i = 0; i < 512; ++i) cp_src[i] = 10000u + i;

  if (!strcmp(mode, "race_cpasync")) {
    emu::run_grid(1, 64, kSmem, [&] {
      const uint32_t t = threadIdx.x;
      emu::copy_async(ds + 4u * t, cp_src + 4u * t, 16);
      emu::copies_commit();
      emu::copy_async(ds + 4u * (t + 64u), cp_src + 4u * (t + 64u), 16);
      emu::copies_commit();
      emu::copies_wait<1>();
      __syncthreads();
      sink = ds[4u * ((t ^ 1u) + 64u)];
      __syncthreads();
      emu::copies_wait<0>();
    });
    return 2;
  }
  if (!strcmp(mode, "race_static_shfl")) {
    emu::run_grid(1, 64, 0, [] {
      const uint32_t t = threadIdx.x;
      s_auto[t] = t + 1u;
      (void)__shfl_xor_sync(0xFFFFFFFFu, t, 1);
      sink = s_auto[t ^ 1u];
    });
    return 2;
  }
  if (!strcmp(mode, "sm89_abi3_syncwarp_sites")) {
    emu::run_grid(1, 32, 0, [] {
      if (threadIdx.x < 16u) __syncwarp();
      else __syncwarp();
    });
    return 2;
  }
  if (!strcmp(mode, "sm89_abi3_syncwarp_round_skip")) {
    emu::run_grid(1, 32, 0, [] {
      static char site;
      for (uint64_t r = 0; r < 2; ++r) {
        if (threadIdx.x < 16u && r == 0) continue;
        emu::syncwarp_round_impl(&site, r);
      }
    });
    return 2;
  }
  if (!strcmp(mode, "sm89_abi3_static_atomic_add")) {
    emu::run_grid(1, 64, 0, [] {
      const uint32_t t = threadIdx.x;
      if (t == 0u) s_auto[0] = 0u;
      __syncthreads();
      if (t != 0u) atomicAdd(&s_auto[0], 1u);
      else sink = s_auto[0];
    });
    return 2;
  }
  if (!strcmp(mode, "sm89_abi3_static_atomic_max")) {
    emu::run_grid(1, 64, 0, [] {
      const uint32_t t = threadIdx.x;
      if (t == 0u) s_auto[0] = 0u;
      __syncthreads();
      if (t != 0u) atomicMax(&s_auto[0], t);
      else sink = s_auto[0];
    });
    return 2;
  }
  if (!strcmp(mode, "sm89_abi3_static_memcpy12")) {
    emu::run_grid(1, 64, 0, [] {
      const uint32_t t = threadIdx.x;
      if (t == 0u) memcpy(s_auto, cp_src, 12);
      else if (t == 1u) sink = s_auto[2];
    });
    return 2;
  }
  if (!strcmp(mode, "sm89_abi3_static_memset16")) {
    emu::run_grid(1, 64, 0, [] {
      const uint32_t t = threadIdx.x;
      if (t == 0u) memset(s_auto, 0, 16);
      else if (t == 1u) sink = s_auto[3];
    });
    return 2;
  }
  if (!strcmp(mode, "sm89_abi3_static_memcpy64")) {
    emu::run_grid(1, 64, 0, [] {
      const uint32_t t = threadIdx.x;
      if (t == 0u) memcpy(s_auto, cp_src, 64);
      else if (t == 1u) sink = s_auto[15];
    });
    return 2;
  }
  if (!strcmp(mode, "sm89_abi3_cpasync_ldmatrix")) {
    emu::run_grid(1, 64, kSmem, [&] {
      const uint32_t t = threadIdx.x;
      emu::copy_async(ds + 4u * t, cp_src + 4u * t, 16);
      emu::copies_commit();
      emu::copies_wait<0>();
      (void)__shfl_xor_sync(0xFFFFFFFFu, t, 1);
      uint32_t r[4];
      emu::ldmatrix_x4(r, ds + 4u * (t ^ 1u));
      sink = r[0];
    });
    return 2;
  }
  if (!strcmp(mode, "sm89_abi3_syncthreads_round_skip")) {
    emu::run_grid(1, 64, 0, [] {
      static char site;
      for (uint64_t r = 0; r < 2; ++r) {
        if (threadIdx.x < 32u && r == 0) continue;
        emu::syncthreads_round_impl(&site, r);
      }
    });
    return 2;
  }
  if (!strcmp(mode, "sm89_abi3_syncthreads_sites")) {
    emu::run_grid(1, 64, 0, [] {
      if (threadIdx.x < 32u) __syncthreads();
      else __syncthreads();
    });
    return 2;
  }
  return 2;
}
