// SPDX-License-Identifier: Apache-2.0
// Standalone CPU-first relocated acceptance fixture for portable 2x2x2 (SIZE=8) DSMEM aligned
// 16-bit (uint16_t) peer stores and loads at byte offset 2 (bytes 2..3, upper halfword of smem[0]
// in 256 B dynamic shared memory), using the lower halfword (bytes 0..1) as an intact guard, with
// whole-word write (32-bit store clobbering bytes 0..1) and wrong-peer controls across 4 schedules.
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {
constexpr uint32_t kDimX = 2u;
constexpr uint32_t kDimY = 2u;
constexpr uint32_t kDimZ = 2u;
constexpr uint32_t kRanks = kDimX * kDimY * kDimZ;
constexpr uint32_t kSmemBytes = 256u;
constexpr uint32_t kSmemWords = 64u;
constexpr uint32_t kSlotHalves = 8u;
constexpr uint32_t kGuardLowHalfIdx = 0u;  // bytes 0..1   (low halfword of smem[0], intact guard)
constexpr uint32_t kUpperHalfIdx = 1u;     // bytes 2..3   (high halfword of smem[0], exchanged)
constexpr uint32_t kStoreHalfOff = 16u;    // bytes 32..47 (smem[8..11])
constexpr uint32_t kSrcHalfOff = 32u;      // bytes 64..79 (smem[16..19])
constexpr uint32_t kLastHalfIdx = 127u;    // bytes 254..255 (high halfword of smem[63], far-end guard)
constexpr uint32_t kWordsPerBlock = 72u;

alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  const uint32_t hi = 0xEB00u | ((case_id & 0xFu) << 4) | (rank & 0xFu);
  const uint32_t lo = ((0x40u | ((case_id & 0x3u) << 4) | (rank & 0xFu)) << 8) | ((w + 0x27u) & 0xFFu);
  return lo | (hi << 16);
}

uint16_t init_upper_h16(uint32_t case_id, uint32_t rank) {
  return static_cast<uint16_t>(0x3C00u | ((case_id & 0xFu) << 4) | (rank & 0xFu));
}

uint16_t peer_upper_h16(uint32_t sender_rank) {
  return static_cast<uint16_t>(0x6E00u | ((sender_rank & 0xFu) << 4) | 0x0009u);
}

uint16_t src_h16(uint32_t case_id, uint32_t owner_rank, uint32_t i) {
  return static_cast<uint16_t>(0x5C00u | ((case_id & 0xFu) << 7) | ((owner_rank & 0xFu) << 3) | (i & 0x7u));
}

uint16_t store_h16(uint32_t sender_rank, uint32_t i) {
  return static_cast<uint16_t>(0x7C00u | ((sender_rank & 0xFu) << 4) | (i & 0xFu));
}

uint16_t lo16(uint32_t w) { return static_cast<uint16_t>(w & 0xFFFFu); }
uint16_t hi16(uint32_t w) { return static_cast<uint16_t>(w >> 16); }

std::vector<uint32_t> ref_packed16_upper_half_store_2x2x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  for (uint32_t rz = 0u; rz < kDimZ; ++rz) {
    for (uint32_t ry = 0u; ry < kDimY; ++ry) {
      for (uint32_t rx = 0u; rx < kDimX; ++rx) {
        const uint32_t rank = rx + kDimX * (ry + kDimY * rz);
        const uint32_t peer = (rank + 1u) & 7u;
        const uint32_t sender = (rank + 7u) & 7u;
        uint32_t* const dst = out.data() + rank * kWordsPerBlock;
        dst[0] = rank;
        dst[1] = rx | (ry << 4) | (rz << 8);
        dst[2] = peer;
        dst[3] = peer;
        dst[4] = 1u;
        dst[5] = 1u;
        dst[6] = static_cast<uint32_t>(lo16(guard_word(0u, peer, 0u))) |
                 (static_cast<uint32_t>(hi16(guard_word(0u, peer, 63u))) << 16);
        dst[7] = guard_word(0u, peer, 1u);
        for (uint32_t w = 0u; w < kSmemWords; ++w) {
          if (w == 0u) {
            dst[8u + w] = (guard_word(0u, rank, 0u) & 0x0000FFFFu) |
                          (static_cast<uint32_t>(peer_upper_h16(sender)) << 16);
          } else if (w >= kStoreHalfOff / 2u && w < (kStoreHalfOff + kSlotHalves) / 2u) {
            const uint32_t i = (w - kStoreHalfOff / 2u) * 2u;
            dst[8u + w] = static_cast<uint32_t>(store_h16(sender, i)) |
                          (static_cast<uint32_t>(store_h16(sender, i + 1u)) << 16);
          } else if (w >= kSrcHalfOff / 2u && w < (kSrcHalfOff + kSlotHalves) / 2u) {
            const uint32_t i = (w - kSrcHalfOff / 2u) * 2u;
            dst[8u + w] = static_cast<uint32_t>(src_h16(0u, rank, i)) |
                          (static_cast<uint32_t>(src_h16(0u, rank, i + 1u)) << 16);
          } else {
            dst[8u + w] = guard_word(0u, rank, w);
          }
        }
      }
    }
  }
  return out;
}

std::vector<uint32_t> ref_packed16_upper_half_load_2x2x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  for (uint32_t rz = 0u; rz < kDimZ; ++rz) {
    for (uint32_t ry = 0u; ry < kDimY; ++ry) {
      for (uint32_t rx = 0u; rx < kDimX; ++rx) {
        const uint32_t rank = rx + kDimX * (ry + kDimY * rz);
        const uint32_t peer = (rank + 7u) & 7u;
        uint32_t* const dst = out.data() + rank * kWordsPerBlock;
        dst[0] = rank;
        dst[1] = rx | (ry << 4) | (rz << 8);
        dst[2] = peer;
        dst[3] = peer;
        dst[4] = 1u;
        dst[5] = 1u;
        dst[6] = (guard_word(1u, peer, 0u) & 0x0000FFFFu) |
                 (static_cast<uint32_t>(init_upper_h16(1u, peer)) << 16);
        dst[7] = static_cast<uint32_t>(hi16(guard_word(1u, peer, 63u))) |
                 ((guard_word(1u, peer, 1u) & 0xFFFFu) << 16);
        for (uint32_t i = 0u; i < 4u; ++i) {
          dst[8u + i] = static_cast<uint32_t>(src_h16(1u, peer, i * 2u)) |
                        (static_cast<uint32_t>(src_h16(1u, peer, i * 2u + 1u)) << 16);
        }
        for (uint32_t w = 4u; w < kSmemWords; ++w) {
          if (w >= kSrcHalfOff / 2u && w < (kSrcHalfOff + kSlotHalves) / 2u) {
            const uint32_t i = (w - kSrcHalfOff / 2u) * 2u;
            dst[8u + w] = static_cast<uint32_t>(src_h16(1u, rank, i)) |
                          (static_cast<uint32_t>(src_h16(1u, rank, i + 1u)) << 16);
          } else {
            dst[8u + w] = guard_word(1u, rank, w);
          }
        }
      }
    }
  }
  return out;
}

std::vector<uint32_t> run_emu_store(bool whole_word_control, bool wrong_peer_control) {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(
      dim3(kDimX, kDimY, kDimZ), dim3(32u, 1u, 1u), dim3(kDimX, kDimY, kDimZ), kSmemBytes,
      [&]() {
        const uint32_t rank = __clusterRelativeBlockRank();
        const dim3 rel = __clusterRelativeBlockIdx();
        const uint32_t peer = (rank + 1u) & 7u;
        const uint32_t target_peer = wrong_peer_control ? ((rank + 2u) & 7u) : peer;
        uint16_t* const smem16 = reinterpret_cast<uint16_t*>(smem);

        if (threadIdx.x == 0u) {
          for (uint32_t w = 0u; w < kSmemWords; ++w) {
            smem[w] = guard_word(0u, rank, w);
          }
          smem16[kUpperHalfIdx] = init_upper_h16(0u, rank);
          for (uint32_t i = 0u; i < kSlotHalves; ++i) {
            smem16[kSrcHalfOff + i] = src_h16(0u, rank, i);
          }
        }
        __cluster_barrier_arrive();
        __cluster_barrier_wait();

        uint32_t id[8] = {};
        if (threadIdx.x == 0u) {
          uint16_t* const self_h0 = smem16 + kGuardLowHalfIdx;
          uint16_t* const self_h1 = smem16 + kUpperHalfIdx;
          uint16_t* const self_h127 = smem16 + kLastHalfIdx;
          uint16_t* const peer_h0 = static_cast<uint16_t*>(__cluster_map_shared_rank(self_h0, peer));
          uint16_t* const peer_h1 = static_cast<uint16_t*>(__cluster_map_shared_rank(self_h1, target_peer));
          uint16_t* const peer_h127 = static_cast<uint16_t*>(__cluster_map_shared_rank(self_h127, peer));
          uint32_t* const peer_w0 = static_cast<uint32_t*>(__cluster_map_shared_rank(smem, target_peer));
          uint32_t* const peer_w1 = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + 1u, peer));
          uint16_t* const peer_slot = static_cast<uint16_t*>(__cluster_map_shared_rank(smem16 + kStoreHalfOff, peer));
          id[0] = rank;
          id[1] = rel.x | (rel.y << 4) | (rel.z << 8);
          id[2] = peer;
          id[3] = __cluster_query_shared_rank(peer_h1);
          id[4] = (__isClusterShared(peer_h0) && !__isCtaShared(peer_h0) &&
                   __isClusterShared(peer_h1) && !__isCtaShared(peer_h1) &&
                   __isClusterShared(peer_h127) && !__isCtaShared(peer_h127)) ? 1u : 0u;
          id[5] = (__cluster_map_shared_rank(peer_h1, rank) == self_h1 &&
                   __cluster_map_shared_rank(peer_h0, rank) == self_h0) ? 1u : 0u;
          id[6] = static_cast<uint32_t>(*peer_h0) | (static_cast<uint32_t>(*peer_h127) << 16);
          id[7] = *peer_w1;
          if (whole_word_control) {
            // Deliberately wrong whole-word write: 32-bit store to smem[0] clobbers lower-halfword guard bytes 0..1.
            *peer_w0 = static_cast<uint32_t>(peer_upper_h16(rank)) << 16;
          } else {
            *peer_h1 = peer_upper_h16(rank);
          }
          for (uint32_t i = 0u; i < kSlotHalves; ++i) {
            peer_slot[i] = store_h16(rank, i);
          }
        }
        __cluster_barrier_arrive();
        __cluster_barrier_wait();

        if (threadIdx.x == 0u) {
          uint32_t* const dst = out.data() + rank * kWordsPerBlock;
          for (uint32_t i = 0u; i < 8u; ++i) dst[i] = id[i];
          for (uint32_t w = 0u; w < kSmemWords; ++w) dst[8u + w] = smem[w];
        }
      });
  return out;
}

std::vector<uint32_t> run_emu_load() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(
      dim3(kDimX, kDimY, kDimZ), dim3(32u, 1u, 1u), dim3(kDimX, kDimY, kDimZ), kSmemBytes,
      [&]() {
        const uint32_t rank = __clusterRelativeBlockRank();
        const dim3 rel = __clusterRelativeBlockIdx();
        const uint32_t peer = (rank + 7u) & 7u;
        uint16_t* const smem16 = reinterpret_cast<uint16_t*>(smem);

        if (threadIdx.x == 0u) {
          for (uint32_t w = 0u; w < kSmemWords; ++w) {
            smem[w] = guard_word(1u, rank, w);
          }
          smem16[kUpperHalfIdx] = init_upper_h16(1u, rank);
          for (uint32_t i = 0u; i < kSlotHalves; ++i) {
            smem16[kSrcHalfOff + i] = src_h16(1u, rank, i);
          }
        }
        __cluster_barrier_arrive();
        __cluster_barrier_wait();

        if (threadIdx.x == 0u) {
          uint16_t* const self_h0 = smem16 + kGuardLowHalfIdx;
          uint16_t* const self_h1 = smem16 + kUpperHalfIdx;
          uint16_t* const self_h127 = smem16 + kLastHalfIdx;
          uint16_t* const peer_h0 = static_cast<uint16_t*>(__cluster_map_shared_rank(self_h0, peer));
          uint16_t* const peer_h1 = static_cast<uint16_t*>(__cluster_map_shared_rank(self_h1, peer));
          uint16_t* const peer_h127 = static_cast<uint16_t*>(__cluster_map_shared_rank(self_h127, peer));
          uint32_t* const peer_w1 = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + 1u, peer));
          uint16_t* const peer_src = static_cast<uint16_t*>(__cluster_map_shared_rank(smem16 + kSrcHalfOff, peer));
          uint32_t* const dst = out.data() + rank * kWordsPerBlock;
          dst[0] = rank;
          dst[1] = rel.x | (rel.y << 4) | (rel.z << 8);
          dst[2] = peer;
          dst[3] = __cluster_query_shared_rank(peer_h1);
          dst[4] = (__isClusterShared(peer_h0) && !__isCtaShared(peer_h0) &&
                    __isClusterShared(peer_h1) && !__isCtaShared(peer_h1)) ? 1u : 0u;
          dst[5] = (__cluster_map_shared_rank(peer_h1, rank) == self_h1 &&
                    __cluster_map_shared_rank(peer_h0, rank) == self_h0) ? 1u : 0u;
          dst[6] = static_cast<uint32_t>(*peer_h0) | (static_cast<uint32_t>(*peer_h1) << 16);
          dst[7] = static_cast<uint32_t>(*peer_h127) | ((*peer_w1 & 0xFFFFu) << 16);
          for (uint32_t i = 0u; i < 4u; ++i) {
            dst[8u + i] = static_cast<uint32_t>(peer_src[i * 2u]) |
                          (static_cast<uint32_t>(peer_src[i * 2u + 1u]) << 16);
          }
          for (uint32_t w = 4u; w < kSmemWords; ++w) {
            dst[8u + w] = smem[w];
          }
        }
        __cluster_barrier_arrive();
        __cluster_barrier_wait();
      });
  return out;
}

struct Capture {
  std::vector<uint32_t> store;
  std::vector<uint32_t> load;
};

Capture load_capture(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    std::fprintf(stderr, "FAIL: cannot open reference file %s\n", path.c_str());
    std::exit(1);
  }
  Capture cap;
  std::string tok;
  while (in >> tok) {
    if (tok != "CASE") {
      std::fprintf(stderr, "FAIL: expected CASE token, got %s\n", tok.c_str());
      std::exit(1);
    }
    std::string name;
    size_t count = 0;
    if (!(in >> name >> count)) {
      std::fprintf(stderr, "FAIL: malformed CASE header\n");
      std::exit(1);
    }
    std::vector<uint32_t> vals(count);
    for (size_t i = 0; i < count; ++i) {
      std::string hex;
      if (!(in >> hex)) {
        std::fprintf(stderr, "FAIL: truncated words in %s\n", name.c_str());
        std::exit(1);
      }
      vals[i] = static_cast<uint32_t>(std::stoul(hex, nullptr, 16));
    }
    if (name == "packed16_upper_half_store_2x2x2") cap.store = std::move(vals);
    else if (name == "packed16_upper_half_load_2x2x2") cap.load = std::move(vals);
    else {
      std::fprintf(stderr, "FAIL: unexpected CASE %s\n", name.c_str());
      std::exit(1);
    }
  }
  if (cap.store.size() != kRanks * kWordsPerBlock || cap.load.size() != kRanks * kWordsPerBlock) {
    std::fprintf(stderr, "FAIL: missing or wrong-sized cases in %s\n", path.c_str());
    std::exit(1);
  }
  return cap;
}

size_t diff_count(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  size_t diffs = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) ++diffs;
  }
  return diffs;
}

void write_reference(const std::string& path) {
  const auto store = ref_packed16_upper_half_store_2x2x2();
  const auto load = ref_packed16_upper_half_load_2x2x2();
  std::ofstream out(path);
  auto dump = [&](const char* name, const std::vector<uint32_t>& v) {
    out << "CASE " << name << " " << v.size() << "\n";
    for (size_t i = 0; i < v.size(); ++i) {
      char buf[16];
      std::snprintf(buf, sizeof buf, "%08x", v[i]);
      out << buf << (((i + 1u) % 8u == 0u || i + 1u == v.size()) ? '\n' : ' ');
    }
  };
  dump("packed16_upper_half_store_2x2x2", store);
  dump("packed16_upper_half_load_2x2x2", load);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "--write-ref") {
    write_reference(argv[2]);
    return 0;
  }
  if (argc != 2) {
    std::fprintf(stderr, "Usage: %s <reference.txt>\n", argv[0]);
    return 2;
  }

  const Capture ref = load_capture(argv[1]);
  const auto expected_store = ref_packed16_upper_half_store_2x2x2();
  const auto expected_load = ref_packed16_upper_half_load_2x2x2();
  if (diff_count(ref.store, expected_store) != 0 || diff_count(ref.load, expected_load) != 0) {
    std::fprintf(stderr, "FAIL: reference file %s disagrees with deterministic reference\n", argv[1]);
    return 1;
  }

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

  for (const auto& s : schedules) {
    setenv("CUDA_EMU_BLOCK_ORDER", s.blocks, 1);
    setenv("CUDA_EMU_WARP_ORDER", s.warps, 1);

    const auto got_store = run_emu_store(false, false);
    const size_t store_diffs = diff_count(got_store, ref.store);
    if (store_diffs != 0) {
      std::fprintf(stderr, "FAIL: store schedule %s/%s had %zu diffs\n", s.blocks, s.warps, store_diffs);
      return 1;
    }

    const auto got_load = run_emu_load();
    const size_t load_diffs = diff_count(got_load, ref.load);
    if (load_diffs != 0) {
      std::fprintf(stderr, "FAIL: load schedule %s/%s had %zu diffs\n", s.blocks, s.warps, load_diffs);
      return 1;
    }

    const auto whole_word = run_emu_store(true, false);
    const size_t ww_diffs = diff_count(whole_word, ref.store);
    if (ww_diffs != kRanks) {
      std::fprintf(stderr, "FAIL: whole-word control schedule %s/%s expected %u diffs, got %zu\n",
                   s.blocks, s.warps, kRanks, ww_diffs);
      return 1;
    }

    const auto wrong_peer = run_emu_store(false, true);
    const size_t wp_diffs = diff_count(wrong_peer, ref.store);
    if (wp_diffs != kRanks * 2u) {
      // On each rank: id[3] (__cluster_query_shared_rank) and smem[0] (upper halfword smem16[1]) differ.
      std::fprintf(stderr, "FAIL: wrong-peer control schedule %s/%s expected %u diffs, got %zu\n",
                   s.blocks, s.warps, kRanks * 2u, wp_diffs);
      return 1;
    }
  }

  std::printf("PASS cluster_dsmem_packed16_upper_2x2x2: 1152/1152 words x 4 schedules; whole-word(8) & wrong-peer(16) controls caught\n");
  return 0;
}
