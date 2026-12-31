// SPDX-License-Identifier: Apache-2.0
// Standalone CPU-first relocated acceptance fixture for portable 2x2x2 (SIZE=8) DSMEM byte-width
// (uint8_t) peer stores and loads at the last in-range byte (offset 255 in 256 B dynamic shared
// memory) and offset 0, with untouched adjacent-byte guards (bytes 1..3 and 252..254) and a
// wrong-width (16-bit store at byte 254 clobbering adjacent guard byte 254) control across all 4 schedules.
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
constexpr uint32_t kSlotBytes = 8u;
constexpr uint32_t kStoreWordOff = 8u;   // smem[8..9]  = smem8[32..39]
constexpr uint32_t kSrcWordOff = 16u;    // smem[16..17] = smem8[64..71]
constexpr uint32_t kFirstByteOff = 0u;
constexpr uint32_t kAdjByteOff = kSmemBytes - 2u;   // byte 254 (adjacent guard)
constexpr uint32_t kLastByteOff = kSmemBytes - 1u;  // byte 255 (last in-range byte)
constexpr uint32_t kWordsPerBlock = 72u;

alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  return 0xE5000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (w & 0xFFFFu);
}

uint32_t pack4(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
  return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
         (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
}

uint8_t first_b8(uint32_t case_id, uint32_t rank) {
  return static_cast<uint8_t>((0x21u + 29u * case_id + 17u * rank) & 0xFFu);
}

uint8_t adj_guard_b8(uint32_t case_id, uint32_t rank) {
  return static_cast<uint8_t>((0x93u + 11u * case_id + 13u * rank) & 0xFFu);
}

uint8_t init_last_b8(uint32_t case_id, uint32_t rank) {
  return static_cast<uint8_t>((0xC1u + 23u * case_id + 19u * rank) & 0xFFu);
}

uint8_t peer_last_b8(uint32_t sender_rank) {
  return static_cast<uint8_t>((0xE7u + 13u * sender_rank) & 0xFFu);
}

uint8_t src_b8(uint32_t case_id, uint32_t owner_rank, uint32_t i) {
  return static_cast<uint8_t>((0x40u + 31u * case_id + 19u * owner_rank + 7u * i) & 0xFFu);
}

uint8_t store_b8(uint32_t sender_rank, uint32_t i) {
  return static_cast<uint8_t>((0x70u + 23u * sender_rank + 11u * i) & 0xFFu);
}

uint32_t word0_val(uint32_t case_id, uint32_t rank) {
  return (guard_word(case_id, rank, 0u) & 0xFFFFFF00u) | first_b8(case_id, rank);
}

uint32_t word63_val(uint32_t case_id, uint32_t rank, uint8_t b255) {
  return pack4(static_cast<uint8_t>(0x3Fu), static_cast<uint8_t>((rank & 0xFu) | 0xA0u),
               adj_guard_b8(case_id, rank), b255);
}

std::vector<uint32_t> ref_packed8_boundary_store_2x2x2() {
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
        dst[6] = kLastByteOff;
        dst[7] = static_cast<uint32_t>(first_b8(0u, peer)) | (static_cast<uint32_t>(adj_guard_b8(0u, peer)) << 8);
        for (uint32_t w = 0u; w < kSmemWords; ++w) {
          if (w == 0u) {
            dst[8u + w] = word0_val(0u, rank);
          } else if (w >= kStoreWordOff && w < kStoreWordOff + kSlotBytes / 4u) {
            const uint32_t idx = (w - kStoreWordOff) * 4u;
            dst[8u + w] = pack4(store_b8(sender, idx), store_b8(sender, idx + 1u),
                                store_b8(sender, idx + 2u), store_b8(sender, idx + 3u));
          } else if (w >= kSrcWordOff && w < kSrcWordOff + kSlotBytes / 4u) {
            const uint32_t idx = (w - kSrcWordOff) * 4u;
            dst[8u + w] = pack4(src_b8(0u, rank, idx), src_b8(0u, rank, idx + 1u),
                                src_b8(0u, rank, idx + 2u), src_b8(0u, rank, idx + 3u));
          } else if (w == kSmemWords - 1u) {
            dst[8u + w] = word63_val(0u, rank, peer_last_b8(sender));
          } else {
            dst[8u + w] = guard_word(0u, rank, w);
          }
        }
      }
    }
  }
  return out;
}

std::vector<uint32_t> ref_packed8_boundary_load_2x2x2() {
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
        dst[6] = kLastByteOff;
        dst[7] = static_cast<uint32_t>(first_b8(1u, peer)) |
                 (static_cast<uint32_t>(adj_guard_b8(1u, peer)) << 8) |
                 (static_cast<uint32_t>(init_last_b8(1u, peer)) << 16);
        for (uint32_t i = 0u; i < kSlotBytes / 4u; ++i) {
          dst[8u + i] = pack4(src_b8(1u, peer, 4u * i), src_b8(1u, peer, 4u * i + 1u),
                              src_b8(1u, peer, 4u * i + 2u), src_b8(1u, peer, 4u * i + 3u));
        }
        uint32_t pos = 10u;
        for (uint32_t w = 0u; w < kSmemWords; ++w) {
          if (w >= kSrcWordOff && w < kSrcWordOff + kSlotBytes / 4u) continue;
          if (w == 0u) dst[pos++] = word0_val(1u, rank);
          else if (w == kSmemWords - 1u) dst[pos++] = word63_val(1u, rank, init_last_b8(1u, rank));
          else dst[pos++] = guard_word(1u, rank, w);
        }
      }
    }
  }
  return out;
}

std::vector<uint32_t> emu_packed8_boundary_store_2x2x2(bool wrong_width) {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(kDimX, kDimY, kDimZ), dim3(32u, 1u, 1u), dim3(kDimX, kDimY, kDimZ), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    const dim3 rel = __clusterRelativeBlockIdx();
    const uint32_t peer = (rank + 1u) & 7u;

    if (threadIdx.x == 0u) {
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        if (w == 0u) {
          smem[w] = word0_val(0u, rank);
        } else if (w >= kSrcWordOff && w < kSrcWordOff + kSlotBytes / 4u) {
          const uint32_t idx = (w - kSrcWordOff) * 4u;
          smem[w] = pack4(src_b8(0u, rank, idx), src_b8(0u, rank, idx + 1u),
                          src_b8(0u, rank, idx + 2u), src_b8(0u, rank, idx + 3u));
        } else if (w == kSmemWords - 1u) {
          smem[w] = word63_val(0u, rank, init_last_b8(0u, rank));
        } else {
          smem[w] = guard_word(0u, rank, w);
        }
      }
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    uint32_t id[8] = {};
    if (threadIdx.x == 0u) {
      uint8_t* const smem8 = reinterpret_cast<uint8_t*>(smem);
      uint8_t* const self_b0 = smem8 + kFirstByteOff;
      uint8_t* const self_b254 = smem8 + kAdjByteOff;
      uint8_t* const self_b255 = smem8 + kLastByteOff;
      uint8_t* const peer_b0 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b0, peer));
      uint8_t* const peer_b254 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b254, peer));
      uint8_t* const peer_b255 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b255, peer));
      uint8_t* const peer_slot8 = static_cast<uint8_t*>(__cluster_map_shared_rank(smem8 + kStoreWordOff * 4u, peer));
      id[0] = rank;
      id[1] = rel.x | (rel.y << 4) | (rel.z << 8);
      id[2] = peer;
      id[3] = __cluster_query_shared_rank(peer_b255);
      id[4] = (__isClusterShared(peer_b0) && !__isCtaShared(peer_b0) &&
               __isClusterShared(peer_b255) && !__isCtaShared(peer_b255)) ? 1u : 0u;
      id[5] = (__cluster_map_shared_rank(peer_b0, rank) == self_b0 &&
               __cluster_map_shared_rank(peer_b255, rank) == self_b255) ? 1u : 0u;
      id[6] = kLastByteOff;
      id[7] = static_cast<uint32_t>(*peer_b0) | (static_cast<uint32_t>(*peer_b254) << 8);
      for (uint32_t i = 0u; i < kSlotBytes; ++i) peer_slot8[i] = store_b8(rank, i);
      if (wrong_width) {
        // Wrong-width negative control: 16-bit store at byte 254 clobbers adjacent guard byte 254 with 0x00.
        *reinterpret_cast<uint16_t*>(peer_b254) = static_cast<uint16_t>(static_cast<uint16_t>(peer_last_b8(rank)) << 8);
      } else {
        *peer_b255 = peer_last_b8(rank);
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

std::vector<uint32_t> emu_packed8_boundary_load_2x2x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(kDimX, kDimY, kDimZ), dim3(32u, 1u, 1u), dim3(kDimX, kDimY, kDimZ), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    const dim3 rel = __clusterRelativeBlockIdx();
    const uint32_t peer = (rank + 7u) & 7u;

    if (threadIdx.x == 0u) {
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        if (w == 0u) {
          smem[w] = word0_val(1u, rank);
        } else if (w >= kSrcWordOff && w < kSrcWordOff + kSlotBytes / 4u) {
          const uint32_t idx = (w - kSrcWordOff) * 4u;
          smem[w] = pack4(src_b8(1u, rank, idx), src_b8(1u, rank, idx + 1u),
                          src_b8(1u, rank, idx + 2u), src_b8(1u, rank, idx + 3u));
        } else if (w == kSmemWords - 1u) {
          smem[w] = word63_val(1u, rank, init_last_b8(1u, rank));
        } else {
          smem[w] = guard_word(1u, rank, w);
        }
      }
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    if (threadIdx.x == 0u) {
      uint8_t* const smem8 = reinterpret_cast<uint8_t*>(smem);
      uint8_t* const self_b0 = smem8 + kFirstByteOff;
      uint8_t* const self_b254 = smem8 + kAdjByteOff;
      uint8_t* const self_b255 = smem8 + kLastByteOff;
      uint8_t* const peer_b0 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b0, peer));
      uint8_t* const peer_b254 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b254, peer));
      uint8_t* const peer_b255 = static_cast<uint8_t*>(__cluster_map_shared_rank(self_b255, peer));
      uint8_t* const peer_src8 = static_cast<uint8_t*>(__cluster_map_shared_rank(smem8 + kSrcWordOff * 4u, peer));
      uint32_t* const dst = out.data() + rank * kWordsPerBlock;
      dst[0] = rank;
      dst[1] = rel.x | (rel.y << 4) | (rel.z << 8);
      dst[2] = peer;
      dst[3] = __cluster_query_shared_rank(peer_b255);
      dst[4] = (__isClusterShared(peer_b0) && !__isCtaShared(peer_b0) &&
                __isClusterShared(peer_b255) && !__isCtaShared(peer_b255)) ? 1u : 0u;
      dst[5] = (__cluster_map_shared_rank(peer_b0, rank) == self_b0 &&
                __cluster_map_shared_rank(peer_b255, rank) == self_b255) ? 1u : 0u;
      dst[6] = kLastByteOff;
      dst[7] = static_cast<uint32_t>(*peer_b0) | (static_cast<uint32_t>(*peer_b254) << 8) |
               (static_cast<uint32_t>(*peer_b255) << 16);
      for (uint32_t i = 0u; i < kSlotBytes / 4u; ++i) {
        dst[8u + i] = pack4(peer_src8[4u * i], peer_src8[4u * i + 1u],
                            peer_src8[4u * i + 2u], peer_src8[4u * i + 3u]);
      }
      uint32_t pos = 10u;
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        if (w >= kSrcWordOff && w < kSrcWordOff + kSlotBytes / 4u) continue;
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
    std::fprintf(stderr, "cluster_dsmem_packed8_2x2x2: cannot open %s\n", path);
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
      std::fprintf(stderr, "cluster_dsmem_packed8_2x2x2: case %s truncated (%zu/%zu)\n",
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
  const auto r_store = ref_packed8_boundary_store_2x2x2();
  const auto r_load = ref_packed8_boundary_load_2x2x2();

  if (argc >= 2 && std::string(argv[1]) == "--dump-ref") {
    dump_case("packed8_boundary_store_2x2x2", r_store);
    dump_case("packed8_boundary_load_2x2x2", r_load);
    return 0;
  }

  std::vector<CaseRecord> frozen;
  const bool have_file = (argc >= 2);
  if (have_file && !load_ref(argv[1], frozen)) return 1;

  auto check_against_file = [&](const char* name, const std::vector<uint32_t>& got) -> bool {
    if (!have_file) return true;
    const auto* exp = find_case(frozen, name);
    if (!exp) {
      std::fprintf(stderr, "cluster_dsmem_packed8_2x2x2: missing case %s in %s\n", name, argv[1]);
      return false;
    }
    const size_t d = diff_words(got, *exp);
    if (d != 0u) {
      std::fprintf(stderr, "cluster_dsmem_packed8_2x2x2: %s mismatched %zu words vs %s\n", name, d, argv[1]);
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
    const auto got_store = emu_packed8_boundary_store_2x2x2(/*wrong_width=*/false);
    const auto got_load = emu_packed8_boundary_load_2x2x2();
    launches += 2;

    if (diff_words(got_store, r_store) != 0u || !check_against_file("packed8_boundary_store_2x2x2", got_store)) {
      std::fprintf(stderr, "cluster_dsmem_packed8_2x2x2: packed8_boundary_store_2x2x2 failed under %s/%s\n",
                   s.blocks, s.warps);
      return 1;
    }
    if (diff_words(got_load, r_load) != 0u || !check_against_file("packed8_boundary_load_2x2x2", got_load)) {
      std::fprintf(stderr, "cluster_dsmem_packed8_2x2x2: packed8_boundary_load_2x2x2 failed under %s/%s\n",
                   s.blocks, s.warps);
      return 1;
    }

    // Wrong-width negative control across every schedule: 16-bit store at byte 254 clobbers
    // adjacent guard byte 254 on all 8 ranks = 8 diffs.
    const auto bad = emu_packed8_boundary_store_2x2x2(/*wrong_width=*/true);
    const size_t bad_diffs = diff_words(bad, r_store);
    if (bad_diffs != 8u) {
      std::fprintf(stderr, "cluster_dsmem_packed8_2x2x2: wrong-width control under %s/%s expected 8 diffs, got %zu\n",
                   s.blocks, s.warps, bad_diffs);
      return 1;
    }
    ++control_checks;
  }

  std::printf(
      "cluster_dsmem_packed8_2x2x2: %d launches (1152 words/schedule, 4 schedules) exact vs CPU ref%s; "
      "wrong-width control detected across all %d schedules (8 diffs each)\n",
      launches, have_file ? " and frozen ref" : "", control_checks);
  return 0;
}
