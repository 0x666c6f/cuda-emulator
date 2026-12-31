// SPDX-License-Identifier: Apache-2.0
// Standalone CPU-first relocated acceptance fixture for portable 2x2x2 (SIZE=8) DSMEM aligned
// 16-bit (uint16_t) near-boundary peer loads and stores at byte offsets 2..3 and 252..253
// (in 256 B dynamic shared memory), with untouched adjacent-byte guards (bytes 0..1 and 254..255)
// and a wrong-width (32-bit overrun at offset 252) negative control across all 4 schedules.
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {
constexpr uint32_t kDimX = 2u;
constexpr uint32_t kDimY = 2u;
constexpr uint32_t kDimZ = 2u;
constexpr uint32_t kRanks = kDimX * kDimY * kDimZ;  // portable 2x2x2 cluster (SIZE=8)
constexpr uint32_t kSmemBytes = 256u;
constexpr uint32_t kSmemWords = 64u;
constexpr uint32_t kSlotHalfs = 8u;
constexpr uint32_t kStoreWordOff = 8u;   // smem[8..11] = smem16[16..23]
constexpr uint32_t kSrcWordOff = 16u;    // smem[16..19] = smem16[32..39]
constexpr uint32_t kLoHalfIdx = 1u;      // byte offsets 2..3 (upper half of smem[0]; guard at bytes 0..1)
constexpr uint32_t kHiHalfIdx = 126u;    // byte offsets 252..253 (lower half of smem[63]; guard at bytes 254..255)
constexpr uint32_t kWordsPerBlock = 72u;

alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  return 0xE4000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (w & 0xFFFFu);
}

uint16_t lo_guard_h16(uint32_t case_id, uint32_t rank) {
  return static_cast<uint16_t>(0xA100u | ((case_id & 0xFu) << 4) | (rank & 0xFu));
}

uint16_t lo_val_h16(uint32_t case_id, uint32_t rank) {
  return static_cast<uint16_t>(0x3100u | ((case_id & 0xFu) << 4) | ((rank * 13u + 5u) & 0xFFu));
}

uint16_t hi_val_h16(uint32_t case_id, uint32_t rank) {
  return static_cast<uint16_t>(0x4200u | ((case_id & 0xFu) << 4) | ((rank * 19u + 7u) & 0xFFu));
}

uint16_t hi_guard_h16(uint32_t case_id, uint32_t rank) {
  return static_cast<uint16_t>(0xB900u | ((case_id & 0xFu) << 4) | (rank & 0xFu));
}

uint16_t peer_hi_tag_h16(uint32_t sender_rank) {
  return static_cast<uint16_t>(0x6D00u | ((sender_rank * 23u + 11u) & 0xFFu));
}

uint16_t src_h16(uint32_t case_id, uint32_t owner_rank, uint32_t i) {
  return static_cast<uint16_t>(0x5000u | ((case_id & 0x1u) << 11) | ((owner_rank & 0x7u) << 8) | ((i * 29u + 3u) & 0xFFu));
}

uint16_t store_h16(uint32_t sender_rank, uint32_t i) {
  return static_cast<uint16_t>(0x7000u | ((sender_rank & 0x7u) << 8) | ((i * 31u + 9u) & 0xFFu));
}

uint32_t pack16(uint16_t lo, uint16_t hi) {
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

std::vector<uint32_t> ref_packed16_boundary_store_2x2x2() {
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
        dst[6] = kHiHalfIdx * 2u;  // byte offset 252
        dst[7] = static_cast<uint32_t>(lo_val_h16(0u, peer));
        for (uint32_t w = 0u; w < kSmemWords; ++w) {
          if (w == 0u) {
            dst[8u + w] = pack16(lo_guard_h16(0u, rank), lo_val_h16(0u, rank));
          } else if (w >= kStoreWordOff && w < kStoreWordOff + kSlotHalfs / 2u) {
            const uint32_t idx = (w - kStoreWordOff) * 2u;
            dst[8u + w] = pack16(store_h16(sender, idx), store_h16(sender, idx + 1u));
          } else if (w >= kSrcWordOff && w < kSrcWordOff + kSlotHalfs / 2u) {
            const uint32_t idx = (w - kSrcWordOff) * 2u;
            dst[8u + w] = pack16(src_h16(0u, rank, idx), src_h16(0u, rank, idx + 1u));
          } else if (w == kSmemWords - 1u) {
            // Bytes 252..253 updated by peer 16-bit store; adjacent guard bytes 254..255 untouched!
            dst[8u + w] = pack16(peer_hi_tag_h16(sender), hi_guard_h16(0u, rank));
          } else {
            dst[8u + w] = guard_word(0u, rank, w);
          }
        }
      }
    }
  }
  return out;
}

std::vector<uint32_t> ref_packed16_boundary_load_2x2x2() {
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
        dst[6] = kHiHalfIdx * 2u;
        dst[7] = pack16(lo_val_h16(1u, peer), hi_val_h16(1u, peer));
        for (uint32_t i = 0u; i < kSlotHalfs / 2u; ++i) {
          dst[8u + i] = pack16(src_h16(1u, peer, 2u * i), src_h16(1u, peer, 2u * i + 1u));
        }
        uint32_t pos = 12u;
        for (uint32_t w = 0u; w < kSmemWords; ++w) {
          if (w >= kSrcWordOff && w < kSrcWordOff + kSlotHalfs / 2u) continue;
          if (w == 0u) dst[pos++] = pack16(lo_guard_h16(1u, rank), lo_val_h16(1u, rank));
          else if (w == kSmemWords - 1u) dst[pos++] = pack16(hi_val_h16(1u, rank), hi_guard_h16(1u, rank));
          else dst[pos++] = guard_word(1u, rank, w);
        }
      }
    }
  }
  return out;
}

std::vector<uint32_t> emu_packed16_boundary_store_2x2x2(bool wrong_width) {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(kDimX, kDimY, kDimZ), dim3(32u, 1u, 1u), dim3(kDimX, kDimY, kDimZ), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    const dim3 rel = __clusterRelativeBlockIdx();
    const uint32_t peer = (rank + 1u) & 7u;

    if (threadIdx.x == 0u) {
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        if (w == 0u) {
          smem[w] = pack16(lo_guard_h16(0u, rank), lo_val_h16(0u, rank));
        } else if (w >= kSrcWordOff && w < kSrcWordOff + kSlotHalfs / 2u) {
          const uint32_t idx = (w - kSrcWordOff) * 2u;
          smem[w] = pack16(src_h16(0u, rank, idx), src_h16(0u, rank, idx + 1u));
        } else if (w == kSmemWords - 1u) {
          smem[w] = pack16(hi_val_h16(0u, rank), hi_guard_h16(0u, rank));
        } else {
          smem[w] = guard_word(0u, rank, w);
        }
      }
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    uint32_t id[8] = {};
    if (threadIdx.x == 0u) {
      uint16_t* const smem16 = reinterpret_cast<uint16_t*>(smem);
      uint16_t* const self_lo16 = smem16 + kLoHalfIdx;
      uint16_t* const self_hi16 = smem16 + kHiHalfIdx;
      uint16_t* const peer_lo16 = static_cast<uint16_t*>(__cluster_map_shared_rank(self_lo16, peer));
      uint16_t* const peer_hi16 = static_cast<uint16_t*>(__cluster_map_shared_rank(self_hi16, peer));
      uint16_t* const peer_slot16 = static_cast<uint16_t*>(__cluster_map_shared_rank(smem16 + kStoreWordOff * 2u, peer));
      id[0] = rank;
      id[1] = rel.x | (rel.y << 4) | (rel.z << 8);
      id[2] = peer;
      id[3] = __cluster_query_shared_rank(peer_hi16);
      id[4] = (__isClusterShared(peer_lo16) && !__isCtaShared(peer_lo16) &&
               __isClusterShared(peer_hi16) && !__isCtaShared(peer_hi16)) ? 1u : 0u;
      id[5] = (__cluster_map_shared_rank(peer_lo16, rank) == self_lo16 &&
               __cluster_map_shared_rank(peer_hi16, rank) == self_hi16) ? 1u : 0u;
      id[6] = kHiHalfIdx * 2u;
      id[7] = static_cast<uint32_t>(*peer_lo16);
      for (uint32_t i = 0u; i < kSlotHalfs; ++i) peer_slot16[i] = store_h16(rank, i);
      if (wrong_width) {
        // Wrong-width negative control: 32-bit store at byte offset 252 clobbers adjacent guard at bytes 254..255.
        *reinterpret_cast<uint32_t*>(peer_hi16) = static_cast<uint32_t>(peer_hi_tag_h16(rank));
      } else {
        *peer_hi16 = peer_hi_tag_h16(rank);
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

std::vector<uint32_t> emu_packed16_boundary_load_2x2x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(kDimX, kDimY, kDimZ), dim3(32u, 1u, 1u), dim3(kDimX, kDimY, kDimZ), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    const dim3 rel = __clusterRelativeBlockIdx();
    const uint32_t peer = (rank + 7u) & 7u;

    if (threadIdx.x == 0u) {
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        if (w == 0u) {
          smem[w] = pack16(lo_guard_h16(1u, rank), lo_val_h16(1u, rank));
        } else if (w >= kSrcWordOff && w < kSrcWordOff + kSlotHalfs / 2u) {
          const uint32_t idx = (w - kSrcWordOff) * 2u;
          smem[w] = pack16(src_h16(1u, rank, idx), src_h16(1u, rank, idx + 1u));
        } else if (w == kSmemWords - 1u) {
          smem[w] = pack16(hi_val_h16(1u, rank), hi_guard_h16(1u, rank));
        } else {
          smem[w] = guard_word(1u, rank, w);
        }
      }
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    if (threadIdx.x == 0u) {
      uint16_t* const smem16 = reinterpret_cast<uint16_t*>(smem);
      uint16_t* const self_lo16 = smem16 + kLoHalfIdx;
      uint16_t* const self_hi16 = smem16 + kHiHalfIdx;
      uint16_t* const peer_lo16 = static_cast<uint16_t*>(__cluster_map_shared_rank(self_lo16, peer));
      uint16_t* const peer_hi16 = static_cast<uint16_t*>(__cluster_map_shared_rank(self_hi16, peer));
      uint16_t* const peer_src16 = static_cast<uint16_t*>(__cluster_map_shared_rank(smem16 + kSrcWordOff * 2u, peer));
      uint32_t* const dst = out.data() + rank * kWordsPerBlock;
      dst[0] = rank;
      dst[1] = rel.x | (rel.y << 4) | (rel.z << 8);
      dst[2] = peer;
      dst[3] = __cluster_query_shared_rank(peer_hi16);
      dst[4] = (__isClusterShared(peer_lo16) && !__isCtaShared(peer_lo16) &&
                __isClusterShared(peer_hi16) && !__isCtaShared(peer_hi16)) ? 1u : 0u;
      dst[5] = (__cluster_map_shared_rank(peer_lo16, rank) == self_lo16 &&
                __cluster_map_shared_rank(peer_hi16, rank) == self_hi16) ? 1u : 0u;
      dst[6] = kHiHalfIdx * 2u;
      dst[7] = pack16(*peer_lo16, *peer_hi16);
      for (uint32_t i = 0u; i < kSlotHalfs / 2u; ++i) {
        dst[8u + i] = pack16(peer_src16[2u * i], peer_src16[2u * i + 1u]);
      }
      uint32_t pos = 12u;
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        if (w >= kSrcWordOff && w < kSrcWordOff + kSlotHalfs / 2u) continue;
        dst[pos++] = smem[w];
      }
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();
  });
  return out;
}

struct CaseRecord {
  std::string name;
  std::vector<uint32_t> words;
};

bool load_ref(const char* path, std::vector<CaseRecord>& out) {
  std::ifstream in(path);
  if (!in) {
    std::fprintf(stderr, "cluster_dsmem_packed16_2x2x2: cannot open %s\n", path);
    return false;
  }
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ss(line);
    std::string tag, name, cnt;
    if (!(ss >> tag >> name >> cnt) || tag != "case" || cnt.rfind("count=", 0) != 0) continue;
    const size_t n = std::stoull(cnt.substr(6));
    CaseRecord rec{name, {}};
    rec.words.reserve(n);
    std::string hex;
    while (ss >> hex) rec.words.push_back(static_cast<uint32_t>(std::stoul(hex, nullptr, 16)));
    if (rec.words.size() != n) {
      std::fprintf(stderr, "cluster_dsmem_packed16_2x2x2: case %s truncated (%zu/%zu)\n",
                   name.c_str(), rec.words.size(), n);
      return false;
    }
    out.push_back(std::move(rec));
  }
  return out.size() == 2u;
}

const std::vector<uint32_t>* find_case(const std::vector<CaseRecord>& recs, const char* name) {
  for (const auto& r : recs) {
    if (r.name == name) return &r.words;
  }
  return nullptr;
}

size_t diff_words(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  if (a.size() != b.size()) return a.size() + b.size();
  size_t diffs = 0u;
  for (size_t i = 0u; i < a.size(); ++i) {
    if (a[i] != b[i]) ++diffs;
  }
  return diffs;
}

void dump_case(const char* name, const std::vector<uint32_t>& words) {
  std::printf("case %s count=%zu", name, words.size());
  for (uint32_t w : words) std::printf(" %08x", w);
  std::printf("\n");
}
}  // namespace

int main(int argc, char** argv) {
  const auto r_store = ref_packed16_boundary_store_2x2x2();
  const auto r_load = ref_packed16_boundary_load_2x2x2();

  if (argc >= 2 && std::string(argv[1]) == "--dump-ref") {
    dump_case("packed16_boundary_store_2x2x2", r_store);
    dump_case("packed16_boundary_load_2x2x2", r_load);
    return 0;
  }

  std::vector<CaseRecord> frozen;
  const bool have_file = (argc >= 2);
  if (have_file && !load_ref(argv[1], frozen)) return 1;

  auto check_against_file = [&](const char* name, const std::vector<uint32_t>& got) -> bool {
    if (!have_file) return true;
    const auto* exp = find_case(frozen, name);
    if (!exp) {
      std::fprintf(stderr, "cluster_dsmem_packed16_2x2x2: missing case %s in %s\n", name, argv[1]);
      return false;
    }
    const size_t d = diff_words(got, *exp);
    if (d != 0u) {
      std::fprintf(stderr, "cluster_dsmem_packed16_2x2x2: %s mismatched %zu words vs %s\n", name, d, argv[1]);
      return false;
    }
    return true;
  };

  struct Sched {
    const char* blocks;
    const char* warps;
  };
  const Sched scheds[] = {
      {"ascending", "legacy"},
      {"descending", "ascending"},
      {"seeded:7", "descending"},
      {"seeded:11", "interleaved:6"},
  };

  int launches = 0;
  int control_checks = 0;
  for (const auto& s : scheds) {
    setenv("CUDA_EMU_BLOCK_ORDER", s.blocks, 1);
    setenv("CUDA_EMU_WARP_ORDER", s.warps, 1);
    const auto got_store = emu_packed16_boundary_store_2x2x2(/*wrong_width=*/false);
    const auto got_load = emu_packed16_boundary_load_2x2x2();
    launches += 2;

    if (diff_words(got_store, r_store) != 0u || !check_against_file("packed16_boundary_store_2x2x2", got_store)) {
      std::fprintf(stderr, "cluster_dsmem_packed16_2x2x2: packed16_boundary_store_2x2x2 failed under %s/%s\n",
                   s.blocks, s.warps);
      return 1;
    }
    if (diff_words(got_load, r_load) != 0u || !check_against_file("packed16_boundary_load_2x2x2", got_load)) {
      std::fprintf(stderr, "cluster_dsmem_packed16_2x2x2: packed16_boundary_load_2x2x2 failed under %s/%s\n",
                   s.blocks, s.warps);
      return 1;
    }

    // Wrong-width negative control across every schedule: 32-bit store at byte offset 252
    // clobbers adjacent guard bytes 254..255 on all 8 ranks = 8 diffs.
    const auto bad = emu_packed16_boundary_store_2x2x2(/*wrong_width=*/true);
    const size_t bad_diffs = diff_words(bad, r_store);
    if (bad_diffs != 8u) {
      std::fprintf(stderr, "cluster_dsmem_packed16_2x2x2: wrong-width control under %s/%s expected 8 diffs, got %zu\n",
                   s.blocks, s.warps, bad_diffs);
      return 1;
    }
    ++control_checks;
  }

  std::printf(
      "cluster_dsmem_packed16_2x2x2: %d launches (1152 words/schedule, 4 schedules) exact vs CPU ref%s; "
      "wrong-width control detected across all %d schedules (8 diffs each)\n",
      launches, have_file ? " and frozen ref" : "", control_checks);
  return 0;
}
