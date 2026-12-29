// SPDX-License-Identifier: Apache-2.0
// Launches with a preferred cluster dimension. nvcc compiles this file for a GB10 (preferred.cu) and g++ for the emulator (preferred.cpp).
#pragma once
#include "kernels.h"

// Eight or more preferred clusters do not fit at once with 1,024 threads for each block. A GB10 then has regular clusters too, if the blocks stay for a while.
#ifdef __CUDACC__
__device__ inline void hold(uint32_t cycles) {
  const long long from = clock64();
  while (clock64() - from < cycles) {}
}
#else
inline void hold(uint32_t) {}
#endif

constexpr uint32_t kGeometryWords = 16;
__global__ void k_geometry(uint32_t* out, uint32_t cycles) {
  if (T == 0) smem[0] = block_number() + 1;
  META;
  if (T == 0) {
    uint32_t *o = out + kGeometryWords * block_number(), n = 0, blocks = 0;
    const dim3 dims[4] = {__clusterDim(), __clusterRelativeBlockIdx(), __clusterGridDimInClusters(), __clusterIdx()};
    for (int i = 0; i < 4; i++) o[n++] = dims[i].x, o[n++] = dims[i].y, o[n++] = dims[i].z;
    o[n++] = __clusterDimIsSpecified();
    o[n++] = RANK;
    o[n++] = SIZE;
    for (uint32_t r = 0; r < SIZE; r++) blocks = blocks * 1664525u + *at_rank(smem, r);  // which blocks the cluster has, by rank
    o[n++] = blocks;
  }
  hold(cycles);
  META;
}

constexpr uint32_t kAbsent = UINT32_MAX;
struct Preferred {
  Shape3 grid, cluster, preferred;  // x = kAbsent: without that attribute
  uint32_t threads = 32, cycles = 0;
  bool allowed = false, first = false;  // the kernel may have a size that is not portable; the preferred dimension comes before the other one

  uint32_t blocks() const { return grid.x * grid.y * grid.z; }
  std::string name() const {
    const auto text = [](Shape3 s) { return s.x == kAbsent ? std::string("none") : std::to_string(s.x) + "x" + std::to_string(s.y) + "x" + std::to_string(s.z); };
    return "grid " + text(grid) + ", cluster " + text(cluster) + ", preferred " + text(preferred) + (threads == 32 ? "" : ", " + std::to_string(threads) + " threads") + (allowed ? ", allowed" : "") +
           (first ? ", named first" : "");
  }
};
inline std::vector<Preferred> preferred_launches() {
  const Shape3 none = {kAbsent, 0, 0};
  std::vector<Preferred> all = {
      // The size fits.
      {{12, 1, 1}, {2, 1, 1}, {4, 1, 1}}, {{16, 1, 1}, {2, 1, 1}, {4, 1, 1}}, {{16, 1, 1}, {4, 1, 1}, {4, 1, 1}}, {{16, 1, 1}, {2, 1, 1}, {8, 1, 1}}, {{20, 1, 1}, {2, 1, 1}, {10, 1, 1}},
      {{24, 1, 1}, {2, 1, 1}, {12, 1, 1}}, {{4, 4, 2}, {2, 1, 1}, {2, 2, 1}}, {{4, 4, 2}, {1, 2, 1}, {4, 2, 1}}, {{4, 4, 2}, {1, 1, 2}, {2, 2, 2}}, {{4, 4, 2}, {1, 1, 1}, {4, 1, 1}}, {{6, 8, 2}, {1, 2, 1}, {3, 4, 1}},
      // It does not.
      {{26, 1, 1}, {1, 1, 1}, {13, 1, 1}}, {{28, 1, 1}, {2, 1, 1}, {14, 1, 1}}, {{32, 1, 1}, {2, 1, 1}, {16, 1, 1}}, {{48, 1, 1}, {2, 1, 1}, {24, 1, 1}}, {{64, 1, 1}, {2, 1, 1}, {32, 1, 1}}, {{16, 8, 1}, {2, 1, 1}, {8, 4, 1}},
      // Three zeros are no dimension.
      {{8, 1, 1}, {2, 1, 1}, {0, 0, 0}}, {{8, 1, 1}, none, {0, 0, 0}}, {{8, 1, 1}, {0, 0, 0}, {0, 0, 0}},
      // Refused: no multiple, no divisor of the grid, no cluster dimension, and others.
      {{16, 1, 1}, {2, 1, 1}, {3, 1, 1}}, {{6, 1, 1}, {2, 1, 1}, {4, 1, 1}}, {{8, 1, 1}, none, {4, 1, 1}}, {{8, 1, 1}, {0, 0, 0}, {4, 1, 1}}, {{8, 1, 1}, {4, 1, 1}, {2, 1, 1}}, {{8, 1, 1}, {2, 1, 1}, {4, 0, 1}},
      {{4, 4, 2}, {2, 1, 1}, {2, 1, 2}}, {{4, 4, 1}, {1, 1, 1}, {1, 3, 1}}, {{4, 4, 1}, {1, 2, 1}, {1, 3, 1}},
      // There is no room for all.
      {{192, 1, 1}, {2, 1, 1}, {8, 1, 1}, 1024, 2000000}, {{240, 1, 1}, {2, 1, 1}, {10, 1, 1}, 1024, 2000000}, {{16, 24, 1}, {2, 1, 1}, {4, 2, 1}, 1024, 2000000},
  };
  Preferred p = {{16, 1, 1}, {2, 1, 1}, {4, 1, 1}};
  p.first = true;
  all.push_back(p);
  p = {{24, 1, 1}, {12, 1, 1}, {24, 1, 1}};
  p.allowed = true;
  all.push_back(p);
  p = {{32, 1, 1}, {16, 1, 1}, {16, 1, 1}};
  p.allowed = true;
  all.push_back(p);
  return all;
}
// Fills in the attributes. The type is CUDA's or the emulator's.
template <class Attribute>
unsigned attributes(const Preferred& p, Attribute* at) {
  unsigned n = 0;
  for (int i = 0; i < 2; i++) {
    const bool preferred = (i == 0) == p.first;
    const Shape3 s = preferred ? p.preferred : p.cluster;
    if (s.x == kAbsent) continue;
    at[n].id = preferred ? cudaLaunchAttributePreferredClusterDimension : cudaLaunchAttributeClusterDimension;
    auto& to = at[n++].val;
    if (preferred) to.preferredClusterDim.x = s.x, to.preferredClusterDim.y = s.y, to.preferredClusterDim.z = s.z;
    else to.clusterDim.x = s.x, to.clusterDim.y = s.y, to.clusterDim.z = s.z;
  }
  return n;
}
