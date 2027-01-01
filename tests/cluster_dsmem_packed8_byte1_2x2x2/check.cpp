// SPDX-License-Identifier: Apache-2.0
// Standalone CPU-first relocated acceptance fixture for portable 2x2x2 (SIZE=8) DSMEM byte-width
// (uint8_t) peer stores and loads at byte offset 1 (middle byte of smem[0] in 256 B dynamic shared
// memory), preserving all adjacent bytes (0, 2, 3) of smem[0] as intact guards, with whole-word
// write and wrong-offset (byte 2 instead of byte 1) controls across 4 schedules.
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
constexpr uint32_t kSlotBytes = 8u;
constexpr uint32_t kGuardB0 = 0u;        // byte 0 of smem[0] (guard)
constexpr uint32_t kByte1Idx = 1u;       // byte 1 of smem[0] (exchanged)
constexpr uint32_t kGuardB2 = 2u;        // byte 2 of smem[0] (guard)
constexpr uint32_t kGuardB3 = 3u;        // byte 3 of smem[0] (guard)
constexpr uint32_t kStoreByteOff = 32u;  // bytes 32..39 (smem[8..9])
constexpr uint32_t kSrcByteOff = 64u;    // bytes 64..71 (smem[16..17])
constexpr uint32_t kLastByteIdx = 255u;  // byte 255 of smem[63] (far-end guard)
constexpr uint32_t kWordsPerBlock = 72u;

alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  const uint32_t b3 = 0xEDu;
  const uint32_t b2 = 0x80u | ((case_id & 0x7u) << 4) | (rank & 0xFu);
  const uint32_t b1 = (w + 0x41u) & 0xFFu;
  const uint32_t b0 = (w + 0x19u) & 0xFFu;
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

uint8_t init_b1(uint32_t case_id, uint32_t rank) {
  return static_cast<uint8_t>(0x34u | ((case_id & 0x3u) << 3) | (rank & 0x7u));
}

uint8_t peer_b1(uint32_t sender_rank) {
  return static_cast<uint8_t>(0x64u | ((sender_rank & 0x7u) << 1) | 0x01u);
}

uint8_t src_b8(uint32_t case_id, uint32_t owner_rank, uint32_t i) {
  return static_cast<uint8_t>(0x54u + (case_id * 64u) + (owner_rank * 8u) + i);
}

uint8_t store_b8(uint32_t sender_rank, uint32_t i) {
  return static_cast<uint8_t>(0xA4u + (sender_rank * 8u) + i);
}

uint32_t pack4(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
  return static_cast<uint32_t>(b0) |
         (static_cast<uint32_t>(b1) << 8) |
         (static_cast<uint32_t>(b2) << 16) |
         (static_cast<uint32_t>(b3) << 24);
}

std::vector<uint32_t> ref_packed8_byte1_store_2x2x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  for (uint32_t rz = 0u; rz < kDimZ; ++rz) {
    for (uint32_t ry = 0u; ry < kDimY; ++ry) {
      for (uint32_t rx = 0u; rx < kDimX; ++rx) {
        const uint32_t rank = rx + kDimX * (ry + kDimY * rz);
        const uint32_t peer = (rank + 1u) & 7u;
        const uint32_t sender = (rank + 7u) & 7u;
        const uint32_t peer_g0 = guard_word(0u, peer, 0u);
        const uint32_t peer_g63 = guard_word(0u, peer, 63u);
        uint32_t* const dst = out.data() + rank * kWordsPerBlock;
        dst[0] = rank;
        dst[1] = rx | (ry << 4) | (rz << 8);
        dst[2] = peer;
        dst[3] = peer;
        dst[4] = 1u;
        dst[5] = 1u;
        dst[6] = (peer_g0 & 0x000000FFu) |
                 (((peer_g0 >> 16) & 0xFFu) << 8) |
                 (((peer_g0 >> 24) & 0xFFu) << 16) |
                 (peer_g63 & 0xFF000000u);
        dst[7] = guard_word(0u, peer, 1u);
        for (uint32_t w = 0u; w < kSmemWords; ++w) {
          if (w == 0u) {
            dst[8u + w] = (guard_word(0u, rank, 0u) & 0xFFFF00FFu) |
                          (static_cast<uint32_t>(peer_b1(sender)) << 8);
          } else if (w >= kStoreByteOff / 4u && w < (kStoreByteOff + kSlotBytes) / 4u) {
            const uint32_t i = (w - kStoreByteOff / 4u) * 4u;
            dst[8u + w] = pack4(store_b8(sender, i), store_b8(sender, i + 1u),
                                store_b8(sender, i + 2u), store_b8(sender, i + 3u));
          } else if (w >= kSrcByteOff / 4u && w < (kSrcByteOff + kSlotBytes) / 4u) {
            const uint32_t i = (w - kSrcByteOff / 4u) * 4u;
            dst[8u + w] = pack4(src_b8(0u, rank, i), src_b8(0u, rank, i + 1u),
                                src_b8(0u, rank, i + 2u), src_b8(0u, rank, i + 3u));
          } else {
            dst[8u + w] = guard_word(0u, rank, w);
          }
        }
      }
    }
  }
  return out;
}

std::vector<uint32_t> ref_packed8_byte1_load_2x2x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  for (uint32_t rz = 0u; rz < kDimZ; ++rz) {
    for (uint32_t ry = 0u; ry < kDimY; ++ry) {
      for (uint32_t rx = 0u; rx < kDimX; ++rx) {
        const uint32_t rank = rx + kDimX * (ry + kDimY * rz);
        const uint32_t peer = (rank + 7u) & 7u;
        const uint32_t peer_g0 = guard_word(1u, peer, 0u);
        const uint32_t peer_g63 = guard_word(1u, peer, 63u);
        uint32_t* const dst = out.data() + rank * kWordsPerBlock;
        dst[0] = rank;
        dst[1] = rx | (ry << 4) | (rz << 8);
        dst[2] = peer;
        dst[3] = peer;
        dst[4] = 1u;
        dst[5] = 1u;
        dst[6] = (peer_g0 & 0xFFFF00FFu) | (static_cast<uint32_t>(init_b1(1u, peer)) << 8);
        dst[7] = (peer_g63 >> 24) | ((guard_word(1u, peer, 1u) & 0x00FFFFFFu) << 8);
        for (uint32_t i = 0u; i < 2u; ++i) {
          dst[8u + i] = pack4(src_b8(1u, peer, i * 4u + 0u), src_b8(1u, peer, i * 4u + 1u),
                              src_b8(1u, peer, i * 4u + 2u), src_b8(1u, peer, i * 4u + 3u));
        }
        for (uint32_t w = 2u; w < kSmemWords; ++w) {
          if (w >= kSrcByteOff / 4u && w < (kSrcByteOff + kSlotBytes) / 4u) {
            const uint32_t i = (w - kSrcByteOff / 4u) * 4u;
            dst[8u + w] = pack4(src_b8(1u, rank, i), src_b8(1u, rank, i + 1u),
                                src_b8(1u, rank, i + 2u), src_b8(1u, rank, i + 3u));
          } else {
            dst[8u + w] = guard_word(1u, rank, w);
          }
        }
      }
    }
  }
  return out;
}

std::vector<uint32_t> run_emu_store(bool whole_word_control, bool wrong_offset_control) {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(
      dim3(kDimX, kDimY, kDimZ), dim3(32u, 1u, 1u), dim3(kDimX, kDimY, kDimZ), kSmemBytes,
      [&]() {
        const uint32_t rank = __clusterRelativeBlockRank();
        const dim3 rel = __clusterRelativeBlockIdx();
        const uint32_t peer = (rank + 1u) & 7u;
        uint8_t* const smem8 = reinterpret_cast<uint8_t*>(smem);

        if (threadIdx.x == 0u) {
          for (uint32_t w = 0u; w < kSmemWords; ++w) {
            smem[w] = guard_word(0u, rank, w);
          }
          smem8[kByte1Idx] = init_b1(0u, rank);
          for (uint32_t i = 0u; i < kSlotBytes; ++i) {
            smem8[kSrcByteOff + i] = src_b8(0u, rank, i);
          }
        }
        __cluster_barrier_arrive();
        __cluster_barrier_wait();

        uint32_t id[8] = {};
        if (threadIdx.x == 0u) {
          uint8_t* const self_b0 = smem8 + kGuardB0;
          uint8_t* const self_b1 = smem8 + kByte1Idx;
          uint8_t* const self_b2 = smem8 + kGuardB2;
          uint8_t* const self_b3 = smem8 + kGuardB3;
          uint8_t* const self_b255 = smem8 + kLastByteIdx;
          uint8_t* const peer_b0 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b0, peer));
          uint8_t* const peer_byte1 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b1, peer));
          uint8_t* const peer_b2 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b2, peer));
          uint8_t* const peer_b3 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b3, peer));
          uint8_t* const peer_b255 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b255, peer));
          uint32_t* const peer_w0 = static_cast<uint32_t*>(__cluster_map_shared_rank(smem, peer));
          uint32_t* const peer_w1 = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + 1u, peer));
          uint8_t* const peer_slot = static_cast<uint8_t*>(__cluster_map_shared_rank(smem8 + kStoreByteOff, peer));
          id[0] = rank;
          id[1] = rel.x | (rel.y << 4) | (rel.z << 8);
          id[2] = peer;
          id[3] = __cluster_query_shared_rank(peer_byte1);
          id[4] = (__isClusterShared(peer_b0) && !__isCtaShared(peer_b0) &&
                   __isClusterShared(peer_byte1) && !__isCtaShared(peer_byte1) &&
                   __isClusterShared(peer_b2) && !__isCtaShared(peer_b2) &&
                   __isClusterShared(peer_b3) && !__isCtaShared(peer_b3)) ? 1u : 0u;
          id[5] = (__cluster_map_shared_rank(peer_byte1, rank) == self_b1 &&
                   __cluster_map_shared_rank(peer_b0, rank) == self_b0 &&
                   __cluster_map_shared_rank(peer_b2, rank) == self_b2) ? 1u : 0u;
          id[6] = (static_cast<uint32_t>(*peer_b0)) |
                  (static_cast<uint32_t>(*peer_b2) << 8) |
                  (static_cast<uint32_t>(*peer_b3) << 16) |
                  (static_cast<uint32_t>(*peer_b255) << 24);
          id[7] = *peer_w1;
          if (whole_word_control) {
            // Deliberately wrong whole-word write: 32-bit store to smem[0] clobbers adjacent guard bytes 0, 2, 3.
            *peer_w0 = static_cast<uint32_t>(peer_b1(rank)) << 8;
          } else if (wrong_offset_control) {
            // Deliberately wrong offset: store to byte offset 2 leaves byte 1 stale and clobbers guard byte 2.
            *peer_b2 = peer_b1(rank);
          } else {
            *peer_byte1 = peer_b1(rank);
          }
          for (uint32_t i = 0u; i < kSlotBytes; ++i) {
            peer_slot[i] = store_b8(rank, i);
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
        uint8_t* const smem8 = reinterpret_cast<uint8_t*>(smem);

        if (threadIdx.x == 0u) {
          for (uint32_t w = 0u; w < kSmemWords; ++w) {
            smem[w] = guard_word(1u, rank, w);
          }
          smem8[kByte1Idx] = init_b1(1u, rank);
          for (uint32_t i = 0u; i < kSlotBytes; ++i) {
            smem8[kSrcByteOff + i] = src_b8(1u, rank, i);
          }
        }
        __cluster_barrier_arrive();
        __cluster_barrier_wait();

        if (threadIdx.x == 0u) {
          uint8_t* const self_b0 = smem8 + kGuardB0;
          uint8_t* const self_b1 = smem8 + kByte1Idx;
          uint8_t* const self_b2 = smem8 + kGuardB2;
          uint8_t* const self_b3 = smem8 + kGuardB3;
          uint8_t* const self_b255 = smem8 + kLastByteIdx;
          uint8_t* const peer_b0 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b0, peer));
          uint8_t* const peer_byte1 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b1, peer));
          uint8_t* const peer_b2 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b2, peer));
          uint8_t* const peer_b3 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b3, peer));
          uint8_t* const peer_b255 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b255, peer));
          uint32_t* const peer_w1 = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + 1u, peer));
          uint8_t* const peer_src = static_cast<uint8_t*>(__cluster_map_shared_rank(smem8 + kSrcByteOff, peer));
          uint32_t* const dst = out.data() + rank * kWordsPerBlock;
          dst[0] = rank;
          dst[1] = rel.x | (rel.y << 4) | (rel.z << 8);
          dst[2] = peer;
          dst[3] = __cluster_query_shared_rank(peer_byte1);
          dst[4] = (__isClusterShared(peer_b0) && !__isCtaShared(peer_b0) &&
                    __isClusterShared(peer_byte1) && !__isCtaShared(peer_byte1) &&
                    __isClusterShared(peer_b2) && !__isCtaShared(peer_b2) &&
                    __isClusterShared(peer_b3) && !__isCtaShared(peer_b3)) ? 1u : 0u;
          dst[5] = (__cluster_map_shared_rank(peer_byte1, rank) == self_b1 &&
                    __cluster_map_shared_rank(peer_b0, rank) == self_b0 &&
                    __cluster_map_shared_rank(peer_b2, rank) == self_b2) ? 1u : 0u;
          dst[6] = (static_cast<uint32_t>(*peer_b0)) |
                   (static_cast<uint32_t>(*peer_byte1) << 8) |
                   (static_cast<uint32_t>(*peer_b2) << 16) |
                   (static_cast<uint32_t>(*peer_b3) << 24);
          dst[7] = (static_cast<uint32_t>(*peer_b255)) | ((*peer_w1 & 0x00FFFFFFu) << 8);
          for (uint32_t i = 0u; i < 2u; ++i) {
            dst[8u + i] = static_cast<uint32_t>(peer_src[i * 4u + 0u]) |
                          (static_cast<uint32_t>(peer_src[i * 4u + 1u]) << 8) |
                          (static_cast<uint32_t>(peer_src[i * 4u + 2u]) << 16) |
                          (static_cast<uint32_t>(peer_src[i * 4u + 3u]) << 24);
          }
          for (uint32_t w = 2u; w < kSmemWords; ++w) {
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
    if (name == "packed8_byte1_store_2x2x2") cap.store = std::move(vals);
    else if (name == "packed8_byte1_load_2x2x2") cap.load = std::move(vals);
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
  const auto store = ref_packed8_byte1_store_2x2x2();
  const auto load = ref_packed8_byte1_load_2x2x2();
  std::ofstream out(path);
  auto dump = [&](const char* name, const std::vector<uint32_t>& v) {
    out << "CASE " << name << " " << v.size() << "\n";
    for (size_t i = 0; i < v.size(); ++i) {
      char buf[16];
      std::snprintf(buf, sizeof buf, "%08x", v[i]);
      out << buf << (((i + 1u) % 8u == 0u || i + 1u == v.size()) ? '\n' : ' ');
    }
  };
  dump("packed8_byte1_store_2x2x2", store);
  dump("packed8_byte1_load_2x2x2", load);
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
  const auto expected_store = ref_packed8_byte1_store_2x2x2();
  const auto expected_load = ref_packed8_byte1_load_2x2x2();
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

    const auto wrong_offset = run_emu_store(false, true);
    const size_t wo_diffs = diff_count(wrong_offset, ref.store);
    if (wo_diffs != kRanks) {
      // On each rank: smem[0] differs (byte 1 stale, guard byte 2 clobbered).
      std::fprintf(stderr, "FAIL: wrong-offset control schedule %s/%s expected %u diffs, got %zu\n",
                   s.blocks, s.warps, kRanks, wo_diffs);
      return 1;
    }
  }

  std::printf("PASS cluster_dsmem_packed8_byte1_2x2x2: 1152/1152 words x 4 schedules; whole-word(8) & wrong-offset(8) controls caught\n");
  return 0;
}
