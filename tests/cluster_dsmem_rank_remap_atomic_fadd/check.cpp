// SPDX-License-Identifier: Apache-2.0
// atomicAdd of float and double on another block's shared memory through __cluster_map_shared_rank, with the
// special values a GB10 treats in its own way in shared memory: subnormal sums (kept, not flushed), a tie that rounds
// to even, signed zeros, NaN inputs and inf + -inf. Ranks 0 and 1 of each 4-block cluster add to words 0..6 of
// ranks 2 and 3; word 7 is a guard. The reference follows what a GB10 does in shared memory: FP32 gives its one NaN
// 0x7FFFFFFF for any NaN; FP64 keeps the word that was there if it is a NaN, else the added one, made quiet, and
// gives 0xFFF8000000000000 for inf + -inf.
//
// The same file builds for both sides: nvcc compiles it for a GB10, the host compiler for the emulator.
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMICS
#include "cuda_builtins.h"
#include "launch_ex.h"
#define KERNEL
#else
#include <cuda_runtime.h>
#define KERNEL __global__
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr unsigned kCases = 7;
constexpr unsigned kSlots = kCases + 1;  // word 7 is a guard
constexpr unsigned kClusterBlocks = 4;
constexpr unsigned kGridBlocks = 8;
constexpr unsigned kWideOffset = 32;     // bytes: 8 float words, then 8 double words
constexpr unsigned kBytes = kWideOffset + kSlots * 8;

#ifdef __CUDACC__
extern __shared__ __align__(16) unsigned char smem[];
#else
alignas(128) thread_local unsigned char smem[8192];
void region() { emu::shared_region(smem, sizeof smem); }
#endif

struct Record {
  uint32_t narrow[kSlots];
  uint64_t wide[kSlots];
  uint32_t old_narrow[kCases];
  uint64_t old_wide[kCases];
  uint32_t mapping_ok;
};

// Seeds by receiving block, operands by calling block. Each case mixes in the block, so the control moves them.
__host__ __device__ uint32_t seed32(unsigned block, unsigned slot) {
  switch (slot) {
    case 0: return 0x00000100u + block;        // subnormal
    case 1: return 0x3F800000u + 2 * block;    // 1 + 2b ulp: even, so the tie below rounds down
    case 2: return 0x80000000u;                // -0
    case 3: return 0x7FA00000u | block;        // signalling NaN with a payload
    case 4: return 0x3F800000u + block;        // 1 + b ulp
    case 5: return 0x7F800000u;                // +inf
    case 6: return 0x00400000u | block;        // the largest subnormals: the sum crosses into the normal range
    default: return 0xA5A50000u | (block << 8);
  }
}

__host__ __device__ uint32_t operand32(unsigned slot, unsigned caller) {
  switch (slot) {
    case 0: return 0x00000010u + caller;      // subnormal
    case 1: return 0x33800000u;               // 2^-24: half an ulp of 1
    case 2: return 0x00000000u;               // +0
    case 3: return 0x3F800000u;               // 1
    case 4: return 0xFFC00000u | caller;      // quiet NaN with a payload
    case 5: return 0xFF800000u;               // -inf
    default: return 0x00400000u | (caller << 4);
  }
}

__host__ __device__ uint64_t seed64(unsigned block, unsigned slot) {
  const uint64_t b = block;
  switch (slot) {
    case 0: return 0x0000000000000100ull + b;
    case 1: return 0x3FF0000000000000ull + 2 * b;
    case 2: return 0x8000000000000000ull;
    case 3: return 0x7FF4000000000000ull | b;  // signalling NaN: made quiet
    case 4: return 0x3FF0000000000000ull + b;
    case 5: return 0x7FF0000000000000ull;
    case 6: return 0x7FF0000000000001ull + b;  // signalling NaN, and a NaN added: the one there first stays
    default: return 0xA5A5A5A500000000ull | (b << 8);
  }
}

__host__ __device__ uint64_t operand64(unsigned slot, unsigned caller) {
  const uint64_t c = caller;
  switch (slot) {
    case 0: return 0x0000000000000010ull + c;
    case 1: return 0x3CA0000000000000ull;      // 2^-53
    case 2: return 0x0000000000000000ull;
    case 3: return 0x3FF0000000000000ull;
    case 4: return 0xFFF4000000000000ull | c;  // signalling NaN operand: made quiet
    case 5: return 0xFFF0000000000000ull;
    default: return 0xFFF8000000000000ull | (c << 8);
  }
}

uint32_t ref32(uint32_t a, uint32_t b) {
  float x, y;
  std::memcpy(&x, &a, 4);
  std::memcpy(&y, &b, 4);
  if (std::isnan(x) || std::isnan(y)) return 0x7FFFFFFFu;
  const volatile float s = x + y;  // round to nearest even, with subnormals
  const float t = s;
  uint32_t r;
  std::memcpy(&r, &t, 4);
  return std::isnan(t) ? 0x7FFFFFFFu : r;
}

uint64_t ref64(uint64_t a, uint64_t b) {
  double x, y;
  std::memcpy(&x, &a, 8);
  std::memcpy(&y, &b, 8);
  if (std::isnan(x)) return a | (1ull << 51);
  if (std::isnan(y)) return b | (1ull << 51);
  const volatile double s = x + y;
  const double t = s;
  uint64_t r;
  std::memcpy(&r, &t, 8);
  return std::isnan(t) ? 0xFFF8000000000000ull : r;
}

__device__ float as_float(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
__device__ double as_double(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }
__device__ uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
__device__ uint64_t bits(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }

KERNEL void fadd_kernel(Record* records, bool wrong_peer) {
  auto* narrow = reinterpret_cast<float*>(smem);
  auto* wide = reinterpret_cast<double*>(smem + kWideOffset);
  const unsigned block = blockIdx.x;
  const unsigned rank = __clusterRelativeBlockRank();
  if (threadIdx.x == 0) {
    for (unsigned s = 0; s < kSlots; ++s) {
      narrow[s] = as_float(seed32(block, s));
      wide[s] = as_double(seed64(block, s));
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    Record& record = records[block];
    record.mapping_ok = 1;
    if (rank < 2) {  // ranks 0 and 1 add to ranks 2 and 3; the control swaps the two peers
      const unsigned peer = rank ^ (wrong_peer ? 3u : 2u);
      auto* to32 = static_cast<float*>(__cluster_map_shared_rank(narrow, peer));
      auto* to64 = static_cast<double*>(__cluster_map_shared_rank(wide, peer));
      record.mapping_ok = __isClusterShared(to32) && !__isCtaShared(to32) && __cluster_query_shared_rank(to32) == peer &&
                          __isClusterShared(to64) && __cluster_query_shared_rank(to64) == peer;
      if (record.mapping_ok) {
        for (unsigned s = 0; s < kCases; ++s) {
          record.old_narrow[s] = bits(atomicAdd(to32 + s, as_float(operand32(s, block))));
          record.old_wide[s] = bits(atomicAdd(to64 + s, as_double(operand64(s, block))));
        }
      }
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    for (unsigned s = 0; s < kSlots; ++s) {
      records[block].narrow[s] = bits(narrow[s]);
      records[block].wide[s] = bits(wide[s]);
    }
  }
}

#ifdef __CUDACC__
void require(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "ERROR %s: %s (%d)\n", what, cudaGetErrorString(status), int(status));
    std::exit(2);
  }
}
#endif

std::vector<Record> run(bool wrong_peer) {
  std::vector<Record> records(kGridBlocks);
  std::memset(records.data(), 0, records.size() * sizeof(Record));
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = kClusterBlocks;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(kGridBlocks), dim3(32), kBytes, nullptr, &attr, 1};
#ifdef __CUDACC__
  Record* d = nullptr;
  const size_t n = records.size() * sizeof(Record);
  require(cudaMalloc(&d, n), "allocate");
  require(cudaMemset(d, 0, n), "clear");
  require(cudaLaunchKernelEx(&cfg, fadd_kernel, d, wrong_peer), "launch");
  require(cudaDeviceSynchronize(), "synchronize");
  require(cudaMemcpy(records.data(), d, n, cudaMemcpyDeviceToHost), "read");
  cudaFree(d);
#else
  emu::blocks_together(kClusterBlocks, region);
  if (cudaLaunchKernelEx(&cfg, fadd_kernel, records.data(), wrong_peer) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    std::exit(2);
  }
#endif
  return records;
}

// 0: as intended; 1: every word what the launched mapping gives, some not what the intended one gives; 2: other.
int check(bool wrong_peer, bool capture, unsigned& old_mismatches, unsigned& final_mismatches) {
  const std::vector<Record> records = run(wrong_peer);
  old_mismatches = final_mismatches = 0;
  for (unsigned block = 0; block < kGridBlocks; ++block) {
    const Record& r = records[block];
    if (capture) {
      std::printf("BLOCK %s %u %u", wrong_peer ? "wrong-peer" : "boundary", block, r.mapping_ok);
      for (unsigned s = 0; s < kCases; ++s) std::printf(" %08x %016llx", r.old_narrow[s], (unsigned long long)r.old_wide[s]);
      for (unsigned s = 0; s < kSlots; ++s) std::printf(" %08x %016llx", r.narrow[s], (unsigned long long)r.wide[s]);
      std::putchar('\n');
    }
    if (!r.mapping_ok) {
      std::fprintf(stderr, "ERROR block %u: peer mapping failed\n", block);
      return 2;
    }
    const unsigned rank = block % kClusterBlocks, base = block - rank;
    const bool receiver = rank >= 2;
    for (unsigned s = 0; s < kSlots; ++s) {
      if (receiver && s < kCases) continue;
      if (r.narrow[s] != seed32(block, s) || r.wide[s] != seed64(block, s)) {
        std::fprintf(stderr, "ERROR block %u: local word %u changed\n", block, s);
        return 2;
      }
    }
    for (unsigned s = 0; s < kCases; ++s) {
      if (receiver) {
        const unsigned caller = base + ((rank - 2) ^ unsigned(wrong_peer)), intended = base + rank - 2;
        const uint32_t want32 = ref32(seed32(block, s), operand32(s, caller));
        const uint64_t want64 = ref64(seed64(block, s), operand64(s, caller));
        if (r.narrow[s] != want32 || r.wide[s] != want64) {
          std::fprintf(stderr, "ERROR block %u case %u: sums %08x %016llx, not %08x %016llx\n", block, s, r.narrow[s],
                       (unsigned long long)r.wide[s], want32, (unsigned long long)want64);
          return 2;
        }
        final_mismatches += (want32 != ref32(seed32(block, s), operand32(s, intended))) +
                            (want64 != ref64(seed64(block, s), operand64(s, intended)));
      } else {
        const unsigned peer = base + (rank ^ (wrong_peer ? 3u : 2u)), intended = base + rank + 2;
        if (r.old_narrow[s] != seed32(peer, s) || r.old_wide[s] != seed64(peer, s)) {
          std::fprintf(stderr, "ERROR block %u case %u: returned words %08x %016llx\n", block, s, r.old_narrow[s],
                       (unsigned long long)r.old_wide[s]);
          return 2;
        }
        old_mismatches += (r.old_narrow[s] != seed32(intended, s)) + (r.old_wide[s] != seed64(intended, s));
      }
    }
  }
  return (old_mismatches || final_mismatches) ? 1 : 0;
}

}  // namespace

// --capture prints each block record.
int main(int argc, char** argv) {
  bool wrong_peer = false, capture = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) capture = true;
    else if (!wrong_peer && std::strcmp(argv[i], "--wrong-peer") == 0) wrong_peer = true;
    else return 2;
  }
#ifdef __CUDACC__
  cudaDeviceProp device{};
  require(cudaGetDeviceProperties(&device, 0), "identify device");
  if (device.major != 12 || device.minor != 1 || !std::strstr(device.name, "GB10")) {
    std::fprintf(stderr, "ERROR expected NVIDIA GB10\n");
    return 2;
  }
  std::fprintf(stderr, "DEVICE %s cc=%d.%d\n", device.name, device.major, device.minor);
#endif
  unsigned olds = 0, finals = 0;
  if (wrong_peer) {
    const int status = check(true, capture, olds, finals);
    if (status == 1) std::fprintf(stderr, "FAIL: %u old values and %u final words differ\n", olds, finals);
    return status;
  }
  if (check(false, capture, olds, finals) != 0) {
    std::fprintf(stderr, "FAIL: %u old values and %u final words differ\n", olds, finals);
    return 1;
  }
  // Seeds of words 2 and 5 are the same in every block, and some sums agree under both mappings (NaN results,
  // ties): 40 of the 56 old values and 16 of the 56 sums must move.
  if (check(true, false, olds, finals) != 1 || olds != 40 || finals != 16) {
    std::fprintf(stderr, "FAIL wrong-peer control: %u old values and %u final words differ\n", olds, finals);
    return 1;
  }
  std::printf("cluster_dsmem_rank_remap_atomic_fadd: 56 old values, 56 sums of special values, 72 unchanged words; "
              "wrong-peer control rejected %u old values and %u sums\n", olds, finals);
  return 0;
}
