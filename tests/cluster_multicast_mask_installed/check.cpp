// SPDX-License-Identifier: Apache-2.0
// Standalone CPU-first relocated replay for non-contiguous cluster multicast masks distinct from
// 2x2x1 and cross-Z captures: non-power-of-two 3x1x1 (masks 0x5, 0x3, 0x6) and 5x1x1 (non-contiguous
// masks 0x1D, 0x1B, 0x17, 0x0F, 0x1E), verified bit-for-bit against retained GB10 SHA-256 digests
// in tests/cluster/gb10.json with unchanged unselected lanes and a widened-mask control across 4 schedules.
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMIC_ADD_U32
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {
#define RANK __clusterRelativeBlockRank()
#define SIZE __clusterSizeInBlocks()
#define T threadIdx.x
#define META __cluster_barrier_arrive(), __cluster_barrier_wait()

alignas(128) thread_local uint32_t smem[(20 * 1024 + 4096) / 4];
void region() { emu::shared_region(smem, sizeof smem); }

uint32_t block_number() { return blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z); }

uint32_t prng_word(uint64_t& s) {
  s ^= s << 13, s ^= s >> 7, s ^= s << 17;
  return uint32_t(s >> 32);
}

void ready_for(uint32_t bytes) { smem[0] = bytes; }

void copy_to_all(uint32_t* to, const uint32_t* from, uint32_t mask) {
  const uint2 a = __cluster_map_shared_multicast(to, mask);
  const uint2 b = __cluster_map_shared_multicast(smem, mask);
  for (uint32_t r = 0; r < SIZE; ++r) {
    if (void* const p = emu::cluster_multicast_target(a, r)) {
      std::memcpy(p, from, 32);
      __threadfence_cluster();
      atomicAdd(static_cast<uint32_t*>(emu::cluster_multicast_target(b, r)), uint32_t(-32));
    }
  }
}

void await_all() {
  while (*(volatile uint32_t*)smem) __threadfence_cluster();
  __threadfence_cluster();
}

// Exact k_multicast kernel matching tests/cluster/kernels.h (GB10 capture in tests/cluster/gb10.json).
__global__ void k_multicast_exact(uint32_t* out, const uint32_t* in) {
  const uint32_t n = SIZE, block = block_number(), full = (1u << n) - 1u;
  uint32_t* const place = smem + 4;
  if (T == 0) {
    for (uint32_t i = 0; i < 8u * n; ++i) place[i] = 0xEEEE0000u + i;
    ready_for(32u * (n - 1u));
  }
  META;
  if (T == 5) copy_to_all(place + 8u * RANK, in + 8u * block, full & ~(1u << ((RANK + 1u) % n)));
  __syncwarp();
  if (T == 0) {
    await_all();
    for (uint32_t i = 0; i < 8u * n; ++i) out[8u * n * block + i] = place[i];
  }
  META;
}

// Widened-mask negative control: widens the non-contiguous mask to `full` so the previously
// unselected lane is overwritten instead of preserving its 0xEEEE0000+i sentinel words.
__global__ void k_multicast_widened(uint32_t* out, const uint32_t* in) {
  const uint32_t n = SIZE, block = block_number(), full = (1u << n) - 1u;
  uint32_t* const place = smem + 4;
  if (T == 0) {
    for (uint32_t i = 0; i < 8u * n; ++i) place[i] = 0xEEEE0000u + i;
    ready_for(32u * n);
  }
  META;
  if (T == 5) copy_to_all(place + 8u * RANK, in + 8u * block, full);
  __syncwarp();
  if (T == 0) {
    await_all();
    for (uint32_t i = 0; i < 8u * n; ++i) out[8u * n * block + i] = place[i];
  }
  META;
}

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

std::vector<uint32_t> build_input(uint32_t size) {
  std::vector<uint32_t> in(16u * size, 0u);
  uint64_t seed = 5u + size;
  for (uint32_t i = 0; i < 16u * size; ++i) in[i] = prng_word(seed);
  return in;
}

std::vector<uint32_t> ref_multicast(uint32_t size, const std::vector<uint32_t>& in) {
  const uint32_t blocks = 2u * size;
  std::vector<uint32_t> out(16u * size * size, 0u);
  for (uint32_t b = 0; b < blocks; ++b) {
    const uint32_t cluster_base = (b / size) * size;
    const uint32_t rank = b % size;
    const uint32_t skipped_sender = (rank + size - 1u) % size;
    uint32_t* const dst = out.data() + 8u * size * b;
    for (uint32_t sender = 0; sender < size; ++sender) {
      for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t idx = 8u * sender + i;
        if (sender == skipped_sender) {
          dst[idx] = 0xEEEE0000u + idx;
        } else {
          dst[idx] = in[8u * (cluster_base + sender) + i];
        }
      }
    }
  }
  return out;
}

std::vector<uint32_t> run_multicast(uint32_t size, const std::vector<uint32_t>& in, bool widened) {
  std::vector<uint32_t> out(16u * size * size, 0u);
  region();
  emu::blocks_together(size, region);
  cudaLaunchAttribute at[2] = {};
  at[0].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
  at[0].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread;
  at[1].id = cudaLaunchAttributeClusterDimension;
  at[1].val.clusterDim.x = size;
  at[1].val.clusterDim.y = 1u;
  at[1].val.clusterDim.z = 1u;
  const cudaLaunchConfig_t cfg = {dim3(2u * size, 1u, 1u), dim3(32u, 1u, 1u), 16u + 32u * size, nullptr, at, 2u};
  auto* fn = widened ? k_multicast_widened : k_multicast_exact;
  const int err = cudaLaunchKernelEx(&cfg, fn, out.data(), in.data());
  if (err != 0) {
    std::fprintf(stderr, "FAIL cudaLaunchKernelEx failed for size=%u widened=%d: %d\n", size, int(widened), err);
    std::exit(1);
  }
  return out;
}

size_t diff_words(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  size_t d = 0;
  for (size_t i = 0; i < a.size(); ++i)
    if (a[i] != b[i]) ++d;
  return d;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "Usage: %s <path_to_gb10.json>\n", argv[0]);
    return 2;
  }
  std::ifstream in_file(argv[1]);
  if (!in_file) {
    std::fprintf(stderr, "FAIL cannot open %s\n", argv[1]);
    return 2;
  }
  const std::string json_text((std::istreambuf_iterator<char>(in_file)), std::istreambuf_iterator<char>());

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

  size_t total_words = 0;
  size_t widened_3_diffs = 0;
  size_t widened_5_diffs = 0;

  for (uint32_t size : {3u, 5u}) {
    const std::string key = "multicast, " + std::to_string(size) + " blocks";
    const size_t expected_words = size_t(16u) * size * size;
    std::string expected_sha;
    if (!read_gb10_digest(json_text, key, expected_words, &expected_sha)) {
      std::fprintf(stderr, "FAIL missing or malformed gb10.json entry for %s\n", key.c_str());
      return 2;
    }
    const std::vector<uint32_t> input = build_input(size);
    const std::vector<uint32_t> ref = ref_multicast(size, input);
    const std::string ref_sha = sha256_hex(reinterpret_cast<const uint8_t*>(ref.data()), ref.size() * sizeof(uint32_t));
    if (ref_sha != expected_sha) {
      std::fprintf(stderr, "FAIL deterministic ref SHA-256 mismatch for %s: got=%s expected=%s\n",
                   key.c_str(), ref_sha.c_str(), expected_sha.c_str());
      return 1;
    }
    total_words += expected_words;

    for (const Sched& s : schedules) {
      setenv("CUDA_EMU_BLOCK_ORDER", s.blocks, 1);
      setenv("CUDA_EMU_WARP_ORDER", s.warps, 1);
      const std::vector<uint32_t> got = run_multicast(size, input, false);
      const size_t bad = diff_words(got, ref);
      if (bad != 0u) {
        std::fprintf(stderr, "FAIL %s under %s/%s had %zu word diffs\n", key.c_str(), s.blocks, s.warps, bad);
        return 1;
      }
      const std::string got_sha = sha256_hex(reinterpret_cast<const uint8_t*>(got.data()), got.size() * sizeof(uint32_t));
      if (got_sha != expected_sha) {
        std::fprintf(stderr, "FAIL %s under %s/%s SHA-256 mismatch\n", key.c_str(), s.blocks, s.warps);
        return 1;
      }

      const std::vector<uint32_t> wide = run_multicast(size, input, true);
      const size_t wdiffs = diff_words(wide, ref);
      const size_t expected_wdiffs = size_t(2u) * size * 8u;  // 8 unselected-lane guard words per block
      if (wdiffs != expected_wdiffs) {
        std::fprintf(stderr, "FAIL widened-mask control for %s under %s/%s expected %zu diffs, got %zu\n",
                     key.c_str(), s.blocks, s.warps, expected_wdiffs, wdiffs);
        return 1;
      }
      if (size == 3u) widened_3_diffs = wdiffs;
      if (size == 5u) widened_5_diffs = wdiffs;
    }
  }

  std::printf("PASS cluster_multicast_mask_installed: 3x1x1 & 5x1x1 (%zu words) x 4 schedules match GB10 SHA-256; widened-mask controls caught (3x1x1=%zu, 5x1x1=%zu)\n",
              total_words, widened_3_diffs, widened_5_diffs);
  return 0;
}
