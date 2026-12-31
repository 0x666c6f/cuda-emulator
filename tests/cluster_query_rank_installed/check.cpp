// SPDX-License-Identifier: Apache-2.0
// Standalone CPU-first relocated replay for cluster rank queries across single-block fallback
// (non-cluster 0x0x0 and explicit 1x1x1) and mixed X/Y boundaries (portable 2x3x1 and non-portable
// 3x4x1), verified bit-for-bit against retained GB10 SHA-256 digests in tests/cluster/gb10.json
// with intact trailing guard words and swapped-axis controls across 4 schedules.
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {
#define RANK __clusterRelativeBlockRank()
#define SIZE __clusterSizeInBlocks()
#define T threadIdx.x

constexpr uint32_t kPlaceWords = 64u;
constexpr uint32_t kUsedWords = 34u;  // o[0..33] populated by k_place; o[34..63] must stay 0 (guards)

alignas(128) thread_local uint32_t smem[(20 * 1024 + 4096) / 4];
void region() { emu::shared_region(smem, sizeof smem); }

uint32_t block_number() { return blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z); }

template <class V>
V* at_rank(V* p, uint32_t rank) {
  return static_cast<V*>(__cluster_map_shared_rank(p, rank));
}

// Exact k_place kernel matching tests/cluster/kernels.h (GB10 capture in tests/cluster/gb10.json).
__global__ void k_place(uint32_t* out) {
  if (T) return;
  uint32_t* o = out + kPlaceWords * block_number();
  uint32_t n = 0, local = 0;
  const dim3 dims[4] = {__clusterDim(), __clusterRelativeBlockIdx(), __clusterGridDimInClusters(), __clusterIdx()};
  for (int i = 0; i < 4; ++i) o[n++] = dims[i].x, o[n++] = dims[i].y, o[n++] = dims[i].z;
  o[n++] = __clusterDimIsSpecified();
  o[n++] = RANK;
  o[n++] = SIZE;
  const void* p[3] = {smem + 3, out, &local};
  for (int i = 0; i < 3; ++i) o[n++] = __isCtaShared(p[i]), o[n++] = __isClusterShared(p[i]);
  o[n++] = __cluster_query_shared_rank(p[0]);
  for (uint32_t bit = 0; bit < 3; ++bit) {
    const uint2 m = __cluster_map_shared_multicast(smem + 5 * bit, bit == 2 ? 0xFFFFFFFFu : 0xA5u << bit);
    o[n++] = m.x, o[n++] = m.y;
  }
  const uint32_t to = (RANK + 1u) % SIZE;
  uint32_t* q = at_rank(smem + 3, to);
  o[n++] = __isCtaShared(q);
  o[n++] = __isClusterShared(q);
  o[n++] = __cluster_query_shared_rank(q);
  o[n++] = at_rank(q, RANK) == smem + 3;
  o[n++] = __cluster_query_shared_rank(at_rank(q, SIZE - 1u));
  o[n++] = __cluster_map_shared_multicast(q, 1u).x;
  o[n++] = local;
}

// Minimal self-contained SHA-256 (FIPS 180-4) for verifying retained tests/cluster/gb10.json digests.
std::string sha256_hex(const uint8_t* data, size_t len) {
  static constexpr uint32_t k[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
  };
  auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); };
  uint32_t h[8] = {
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
  };
  std::vector<uint8_t> msg(data, data + len);
  msg.push_back(0x80u);
  while ((msg.size() % 64u) != 56u) msg.push_back(0u);
  const uint64_t bits = static_cast<uint64_t>(len) * 8u;
  for (int i = 7; i >= 0; --i) msg.push_back(static_cast<uint8_t>((bits >> (i * 8)) & 0xFFu));

  for (size_t off = 0; off < msg.size(); off += 64u) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t(msg[off + i * 4]) << 24) | (uint32_t(msg[off + i * 4 + 1]) << 16) |
             (uint32_t(msg[off + i * 4 + 2]) << 8) | uint32_t(msg[off + i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t temp2 = S0 + maj;
      hh = g; g = f; f = e; e = d + temp1;
      d = c; c = b; b = a; a = temp1 + temp2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  char buf[65];
  for (int i = 0; i < 8; ++i) std::snprintf(buf + i * 8, 9, "%08x", h[i]);
  buf[64] = '\0';
  return std::string(buf);
}

bool read_gb10_digest(const std::string& json_text, const std::string& key, size_t expected_words, std::string* out_sha) {
  const std::string needle = "\"" + key + "\": [";
  const size_t pos = json_text.find(needle);
  if (pos == std::string::npos) return false;
  const size_t num_start = pos + needle.size();
  const size_t comma = json_text.find(',', num_start);
  if (comma == std::string::npos) return false;
  const size_t words = std::stoull(json_text.substr(num_start, comma - num_start));
  if (words != expected_words) return false;
  const size_t q1 = json_text.find('"', comma);
  const size_t q2 = (q1 == std::string::npos) ? std::string::npos : json_text.find('"', q1 + 1);
  if (q1 == std::string::npos || q2 == std::string::npos) return false;
  *out_sha = json_text.substr(q1 + 1, q2 - q1 - 1);
  return out_sha->size() == 64u;
}

struct CaseSpec {
  const char* key;
  dim3 grid;
  dim3 cluster;  // (0,0,0) => non-cluster single-block fallback (numAttrs = 0)
  uint32_t expected_specified;
  uint32_t expected_size;
};

std::vector<uint32_t> run_place(const CaseSpec& cs) {
  const size_t blocks = size_t(cs.grid.x) * cs.grid.y * cs.grid.z;
  const size_t words = blocks * kPlaceWords;
  std::vector<uint32_t> out(words, 0u);
  region();
  emu::non_portable_clusters(k_place, true);
  emu::blocks_together(cs.expected_size, region);

  cudaLaunchAttribute at[2] = {};
  at[0].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
  at[0].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread;
  at[1].id = cudaLaunchAttributeClusterDimension;
  at[1].val.clusterDim.x = cs.cluster.x;
  at[1].val.clusterDim.y = cs.cluster.y;
  at[1].val.clusterDim.z = cs.cluster.z;

  const cudaLaunchConfig_t cfg = {cs.grid, dim3(64, 1, 1), 256, nullptr, at, cs.cluster.x ? 2u : 0u};
  const int err = cudaLaunchKernelEx(&cfg, k_place, out.data());
  if (err != 0) {
    std::fprintf(stderr, "FAIL cudaLaunchKernelEx failed for %s: %d\n", cs.key, err);
    std::exit(1);
  }
  return out;
}

uint32_t verify_semantics_and_guards(const CaseSpec& cs, const std::vector<uint32_t>& out, bool swapped_axis_control) {
  const uint32_t cx = cs.cluster.x ? cs.cluster.x : 1u;
  const uint32_t cy = cs.cluster.y ? cs.cluster.y : 1u;
  const uint32_t cz = cs.cluster.z ? cs.cluster.z : 1u;
  uint32_t mismatches = 0u;
  for (uint32_t bz = 0; bz < cs.grid.z; ++bz) {
    for (uint32_t by = 0; by < cs.grid.y; ++by) {
      for (uint32_t bx = 0; bx < cs.grid.x; ++bx) {
        const uint32_t b = bx + cs.grid.x * (by + cs.grid.y * bz);
        const uint32_t* o = out.data() + b * kPlaceWords;
        const uint32_t rx = bx % cx;
        const uint32_t ry = by % cy;
        const uint32_t rz = bz % cz;
        const uint32_t expected_rank = swapped_axis_control
                                           ? (ry + cy * (rx + cx * rz))
                                           : (rx + cx * (ry + cy * rz));
        if (o[12] != cs.expected_specified) ++mismatches;
        if (o[13] != expected_rank) ++mismatches;
        if (o[14] != cs.expected_size) ++mismatches;
        if (o[21] != expected_rank) ++mismatches;  // __cluster_query_shared_rank(smem + 3)
        if (o[30] != ((expected_rank + 1u) % cs.expected_size)) ++mismatches;  // __cluster_query_shared_rank(peer)
        if (o[31] != 1u) ++mismatches;  // round-trip at_rank(q, RANK) == smem + 3
        if (o[32] != (cs.expected_size - 1u)) ++mismatches;  // __cluster_query_shared_rank(at_rank(q, SIZE - 1))
        for (uint32_t g = kUsedWords; g < kPlaceWords; ++g) {
          if (o[g] != 0u) ++mismatches;
        }
      }
    }
  }
  return mismatches;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "Usage: %s <path_to_gb10.json>\n", argv[0]);
    return 2;
  }
  std::ifstream in(argv[1]);
  if (!in) {
    std::fprintf(stderr, "FAIL cannot open %s\n", argv[1]);
    return 2;
  }
  const std::string json_text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

  const CaseSpec cases[] = {
      {"place 3x2x2 by 0x0x0", dim3(3, 2, 2), dim3(0, 0, 0), 0u, 1u},
      {"place 4x1x1 by 1x1x1", dim3(4, 1, 1), dim3(1, 1, 1), 1u, 1u},
      {"place 4x6x2 by 2x3x1", dim3(4, 6, 2), dim3(2, 3, 1), 1u, 6u},
      {"place 6x4x1 by 3x4x1", dim3(6, 4, 1), dim3(3, 4, 1), 1u, 12u},
  };
  struct Sched {
    const char* blocks;
    const char* warps;
  };
  const Sched schedules[] = {
      {"ascending", "legacy"},
      {"descending", "ascending"},
      {"seeded:7", "descending"},
      {"seeded:11", "interleaved:6"},
  };

  size_t total_words = 0u;
  uint32_t swap_2x3_diffs = 0u;
  uint32_t swap_3x4_diffs = 0u;

  for (const CaseSpec& cs : cases) {
    const size_t expected_words = size_t(cs.grid.x) * cs.grid.y * cs.grid.z * kPlaceWords;
    std::string expected_sha;
    if (!read_gb10_digest(json_text, cs.key, expected_words, &expected_sha)) {
      std::fprintf(stderr, "FAIL missing or malformed gb10.json entry for %s\n", cs.key);
      return 2;
    }
    total_words += expected_words;

    for (const Sched& s : schedules) {
      setenv("CUDA_EMU_BLOCK_ORDER", s.blocks, 1);
      setenv("CUDA_EMU_WARP_ORDER", s.warps, 1);
      const std::vector<uint32_t> out = run_place(cs);
      const uint32_t sem_bad = verify_semantics_and_guards(cs, out, false);
      if (sem_bad != 0u) {
        std::fprintf(stderr, "FAIL %s under %s/%s had %u semantic/guard mismatches\n",
                     cs.key, s.blocks, s.warps, sem_bad);
        return 1;
      }
      const std::string got_sha = sha256_hex(reinterpret_cast<const uint8_t*>(out.data()), out.size() * sizeof(uint32_t));
      if (got_sha != expected_sha) {
        std::fprintf(stderr, "FAIL %s under %s/%s SHA-256 mismatch: got=%s expected=%s\n",
                     cs.key, s.blocks, s.warps, got_sha.c_str(), expected_sha.c_str());
        return 1;
      }
      if (cs.cluster.x == 2u && cs.cluster.y == 3u) {
        swap_2x3_diffs = verify_semantics_and_guards(cs, out, true);
        if (swap_2x3_diffs == 0u) {
          std::fprintf(stderr, "FAIL swapped-axis control on 2x3x1 was not detected\n");
          return 1;
        }
      }
      if (cs.cluster.x == 3u && cs.cluster.y == 4u) {
        swap_3x4_diffs = verify_semantics_and_guards(cs, out, true);
        if (swap_3x4_diffs == 0u) {
          std::fprintf(stderr, "FAIL swapped-axis control on 3x4x1 was not detected\n");
          return 1;
        }
      }
    }
  }

  std::printf("PASS cluster_query_rank_installed: 4 cases (%zu words) x 4 schedules match GB10 SHA-256; swapped-axis controls caught (2x3x1=%u, 3x4x1=%u)\n",
              total_words, swap_2x3_diffs, swap_3x4_diffs);
  return 0;
}
