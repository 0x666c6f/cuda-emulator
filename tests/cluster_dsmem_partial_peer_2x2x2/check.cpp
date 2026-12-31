// SPDX-License-Identifier: Apache-2.0
// Standalone CPU-first acceptance fixture for portable 2x2x2 DSMEM partial peer-subset mapping
// after cluster synchronization: strict 4-of-8 active subset {0, 3, 5, 6} exchanges boundary
// bytes (offsets 0 and 255 in 256 B dynamic shared memory) and payload words while inactive
// peers {1, 2, 4, 7} remain untouched with intact guards, rejecting a wrong-peer control
// (mapping inactive peers) across all 4 schedules.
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
constexpr uint32_t kRanks = kDimX * kDimY * kDimZ;
constexpr uint32_t kSmemBytes = 256u;
constexpr uint32_t kSmemWords = 64u;
constexpr uint32_t kSlotWords = 8u;
constexpr uint32_t kStoreOff = 8u;
constexpr uint32_t kSrcOff = 16u;
constexpr uint32_t kFirstByteOff = 0u;
constexpr uint32_t kLastByteOff = kSmemBytes - 1u;  // byte 255
constexpr uint32_t kWordsPerBlock = 72u;
constexpr uint32_t kInactiveSentinel = 0xFFFFFFFFu;

alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

bool is_active(uint32_t rx, uint32_t ry, uint32_t rz) {
  return ((rx ^ ry ^ rz) & 1u) == 0u;
}

uint32_t active_store_peer(uint32_t rank) {
  switch (rank) {
    case 0u: return 3u;
    case 3u: return 5u;
    case 5u: return 6u;
    case 6u: return 0u;
    default: return kInactiveSentinel;
  }
}

uint32_t active_store_sender(uint32_t rank) {
  switch (rank) {
    case 3u: return 0u;
    case 5u: return 3u;
    case 6u: return 5u;
    case 0u: return 6u;
    default: return kInactiveSentinel;
  }
}

uint32_t active_load_peer(uint32_t rank) {
  return active_store_sender(rank);
}

uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  return 0xEF000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (w & 0xFFFFu);
}

uint32_t src_word(uint32_t case_id, uint32_t owner_rank, uint32_t i) {
  return 0x5F000000u | ((case_id & 0xFu) << 20) | ((owner_rank & 0xFu) << 16) | (0x0D00u * (i + 1u)) | (i & 0xFFu);
}

uint32_t store_word(uint32_t sender_rank, uint32_t i) {
  return 0x7F000000u | ((sender_rank & 0xFu) << 16) | (0x0B00u * (i + 1u)) | (i & 0xFFu);
}

uint32_t first_byte_val(uint32_t case_id, uint32_t rank) {
  return (0x35u + 29u * case_id + 17u * rank) & 0xFFu;
}

uint32_t last_byte_val(uint32_t case_id, uint32_t rank) {
  return (0xC3u + 23u * case_id + 19u * rank) & 0xFFu;
}

uint32_t peer_last_tag(uint32_t sender_rank) {
  return (0xDDu + 13u * sender_rank) & 0xFFu;
}

uint32_t first_guard_word(uint32_t case_id, uint32_t rank) {
  return (guard_word(case_id, rank, 0u) & 0xFFFFFF00u) | first_byte_val(case_id, rank);
}

uint32_t last_guard_word(uint32_t case_id, uint32_t rank) {
  return (guard_word(case_id, rank, kSmemWords - 1u) & 0x00FFFFFFu) | (last_byte_val(case_id, rank) << 24);
}

std::vector<uint32_t> ref_partial_subset_store_2x2x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  for (uint32_t rz = 0u; rz < kDimZ; ++rz) {
    for (uint32_t ry = 0u; ry < kDimY; ++ry) {
      for (uint32_t rx = 0u; rx < kDimX; ++rx) {
        const uint32_t rank = rx + kDimX * (ry + kDimY * rz);
        const bool active = is_active(rx, ry, rz);
        uint32_t* const dst = out.data() + rank * kWordsPerBlock;
        dst[0] = rank;
        dst[1] = rx | (ry << 4) | (rz << 8);
        dst[2] = active ? 1u : 0u;
        if (active) {
          const uint32_t peer = active_store_peer(rank);
          const uint32_t sender = active_store_sender(rank);
          dst[3] = peer;
          dst[4] = peer;
          dst[5] = 1u;
          dst[6] = 1u;
          dst[7] = first_byte_val(0u, peer);
          for (uint32_t w = 0u; w < kSmemWords; ++w) {
            if (w == 0u) dst[8u + w] = first_guard_word(0u, rank);
            else if (w >= kStoreOff && w < kStoreOff + kSlotWords) dst[8u + w] = store_word(sender, w - kStoreOff);
            else if (w >= kSrcOff && w < kSrcOff + kSlotWords) dst[8u + w] = src_word(0u, rank, w - kSrcOff);
            else if (w == kSmemWords - 1u)
              dst[8u + w] = (guard_word(0u, rank, w) & 0x00FFFFFFu) | (peer_last_tag(sender) << 24);
            else dst[8u + w] = guard_word(0u, rank, w);
          }
        } else {
          dst[3] = kInactiveSentinel;
          dst[4] = rank;
          dst[5] = 1u;
          dst[6] = 1u;
          dst[7] = first_byte_val(0u, rank) | (last_byte_val(0u, rank) << 8);
          for (uint32_t w = 0u; w < kSmemWords; ++w) {
            if (w == 0u) dst[8u + w] = first_guard_word(0u, rank);
            else if (w >= kSrcOff && w < kSrcOff + kSlotWords) dst[8u + w] = src_word(0u, rank, w - kSrcOff);
            else if (w == kSmemWords - 1u) dst[8u + w] = last_guard_word(0u, rank);
            else dst[8u + w] = guard_word(0u, rank, w);
          }
        }
      }
    }
  }
  return out;
}

std::vector<uint32_t> ref_partial_subset_load_2x2x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  for (uint32_t rz = 0u; rz < kDimZ; ++rz) {
    for (uint32_t ry = 0u; ry < kDimY; ++ry) {
      for (uint32_t rx = 0u; rx < kDimX; ++rx) {
        const uint32_t rank = rx + kDimX * (ry + kDimY * rz);
        const bool active = is_active(rx, ry, rz);
        uint32_t* const dst = out.data() + rank * kWordsPerBlock;
        dst[0] = rank;
        dst[1] = rx | (ry << 4) | (rz << 8);
        dst[2] = active ? 1u : 0u;
        if (active) {
          const uint32_t peer = active_load_peer(rank);
          dst[3] = peer;
          dst[4] = peer;
          dst[5] = 1u;
          dst[6] = 1u;
          dst[7] = first_byte_val(1u, peer) | (last_byte_val(1u, peer) << 8);
          for (uint32_t i = 0u; i < kSlotWords; ++i) dst[8u + i] = src_word(1u, peer, i);
        } else {
          dst[3] = kInactiveSentinel;
          dst[4] = rank;
          dst[5] = 1u;
          dst[6] = 1u;
          dst[7] = first_byte_val(1u, rank) | (last_byte_val(1u, rank) << 8);
          for (uint32_t i = 0u; i < kSlotWords; ++i) dst[8u + i] = src_word(1u, rank, i);
        }
        uint32_t pos = 16u;
        for (uint32_t w = 0u; w < kSmemWords; ++w) {
          if (w >= kSrcOff && w < kSrcOff + kSlotWords) continue;
          if (w == 0u) dst[pos++] = first_guard_word(1u, rank);
          else if (w == kSmemWords - 1u) dst[pos++] = last_guard_word(1u, rank);
          else dst[pos++] = guard_word(1u, rank, w);
        }
      }
    }
  }
  return out;
}

std::vector<uint32_t> emu_partial_subset_store_2x2x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(kDimX, kDimY, kDimZ), dim3(32u, 1u, 1u), dim3(kDimX, kDimY, kDimZ), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    const dim3 rel = __clusterRelativeBlockIdx();
    const bool active = is_active(rel.x, rel.y, rel.z);

    if (threadIdx.x == 0u) {
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        if (w == 0u) smem[w] = first_guard_word(0u, rank);
        else if (w >= kSrcOff && w < kSrcOff + kSlotWords) smem[w] = src_word(0u, rank, w - kSrcOff);
        else if (w == kSmemWords - 1u) smem[w] = last_guard_word(0u, rank);
        else smem[w] = guard_word(0u, rank, w);
      }
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    uint32_t id[8] = {};
    if (threadIdx.x == 0u) {
      uint8_t* const self_first = reinterpret_cast<uint8_t*>(smem) + kFirstByteOff;
      uint8_t* const self_last = reinterpret_cast<uint8_t*>(smem) + kLastByteOff;
      id[0] = rank;
      id[1] = rel.x | (rel.y << 4) | (rel.z << 8);
      id[2] = active ? 1u : 0u;
      if (active) {
        const uint32_t peer = active_store_peer(rank);
        uint8_t* const peer_first = static_cast<uint8_t*>(__cluster_map_shared_rank(self_first, peer));
        uint8_t* const peer_last = static_cast<uint8_t*>(__cluster_map_shared_rank(self_last, peer));
        uint32_t* const peer_dst = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kStoreOff, peer));
        id[3] = peer;
        id[4] = __cluster_query_shared_rank(peer_last);
        id[5] = (__isClusterShared(peer_first) && !__isCtaShared(peer_first) &&
                 __isClusterShared(peer_last) && !__isCtaShared(peer_last)) ? 1u : 0u;
        id[6] = (__cluster_map_shared_rank(peer_first, rank) == self_first &&
                 __cluster_map_shared_rank(peer_last, rank) == self_last) ? 1u : 0u;
        id[7] = uint32_t(*peer_first);
        for (uint32_t i = 0u; i < kSlotWords; ++i) peer_dst[i] = store_word(rank, i);
        *peer_last = static_cast<uint8_t>(peer_last_tag(rank));
      } else {
        id[3] = kInactiveSentinel;
        id[4] = __cluster_query_shared_rank(self_last);
        id[5] = (__isCtaShared(self_first) && __isClusterShared(self_first) &&
                 __isCtaShared(self_last) && __isClusterShared(self_last)) ? 1u : 0u;
        id[6] = 1u;
        id[7] = uint32_t(*self_first) | (uint32_t(*self_last) << 8);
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

std::vector<uint32_t> emu_partial_subset_load_2x2x2(bool wrong_peer) {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(kDimX, kDimY, kDimZ), dim3(32u, 1u, 1u), dim3(kDimX, kDimY, kDimZ), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    const dim3 rel = __clusterRelativeBlockIdx();
    const bool active = is_active(rel.x, rel.y, rel.z);

    if (threadIdx.x == 0u) {
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        if (w == 0u) smem[w] = first_guard_word(1u, rank);
        else if (w >= kSrcOff && w < kSrcOff + kSlotWords) smem[w] = src_word(1u, rank, w - kSrcOff);
        else if (w == kSmemWords - 1u) smem[w] = last_guard_word(1u, rank);
        else smem[w] = guard_word(1u, rank, w);
      }
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    if (threadIdx.x == 0u) {
      uint8_t* const self_first = reinterpret_cast<uint8_t*>(smem) + kFirstByteOff;
      uint8_t* const self_last = reinterpret_cast<uint8_t*>(smem) + kLastByteOff;
      uint32_t* const dst = out.data() + rank * kWordsPerBlock;
      dst[0] = rank;
      dst[1] = rel.x | (rel.y << 4) | (rel.z << 8);
      dst[2] = active ? 1u : 0u;
      if (active) {
        const uint32_t want_peer = active_load_peer(rank);
        const uint32_t target_peer = wrong_peer ? (rank ^ 1u) : want_peer;
        uint8_t* const peer_first = static_cast<uint8_t*>(__cluster_map_shared_rank(self_first, target_peer));
        uint8_t* const peer_last = static_cast<uint8_t*>(__cluster_map_shared_rank(self_last, target_peer));
        uint32_t* const peer_src = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kSrcOff, target_peer));
        dst[3] = want_peer;
        dst[4] = __cluster_query_shared_rank(peer_last);
        dst[5] = (__isClusterShared(peer_first) && !__isCtaShared(peer_first) &&
                  __isClusterShared(peer_last) && !__isCtaShared(peer_last)) ? 1u : 0u;
        dst[6] = (__cluster_map_shared_rank(peer_first, rank) == self_first &&
                  __cluster_map_shared_rank(peer_last, rank) == self_last) ? 1u : 0u;
        dst[7] = uint32_t(*peer_first) | (uint32_t(*peer_last) << 8);
        for (uint32_t i = 0u; i < kSlotWords; ++i) dst[8u + i] = peer_src[i];
      } else {
        dst[3] = kInactiveSentinel;
        dst[4] = __cluster_query_shared_rank(self_last);
        dst[5] = (__isCtaShared(self_first) && __isClusterShared(self_first) &&
                  __isCtaShared(self_last) && __isClusterShared(self_last)) ? 1u : 0u;
        dst[6] = 1u;
        dst[7] = uint32_t(*self_first) | (uint32_t(*self_last) << 8);
        for (uint32_t i = 0u; i < kSlotWords; ++i) dst[8u + i] = smem[kSrcOff + i];
      }
      uint32_t pos = 16u;
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        if (w >= kSrcOff && w < kSrcOff + kSlotWords) continue;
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
    std::fprintf(stderr, "cluster_dsmem_partial_peer_2x2x2: cannot open %s\n", path);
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
      std::fprintf(stderr, "cluster_dsmem_partial_peer_2x2x2: case %s truncated (%zu/%zu)\n",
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
  const auto r_store = ref_partial_subset_store_2x2x2();
  const auto r_load = ref_partial_subset_load_2x2x2();

  if (argc >= 2 && std::string(argv[1]) == "--dump-ref") {
    dump_case("partial_subset_store_2x2x2", r_store);
    dump_case("partial_subset_load_2x2x2", r_load);
    return 0;
  }

  std::vector<CaseRecord> frozen;
  const bool have_file = (argc >= 2);
  if (have_file && !load_ref(argv[1], frozen)) return 1;

  auto check_against_file = [&](const char* name, const std::vector<uint32_t>& got) -> bool {
    if (!have_file) return true;
    const auto* exp = find_case(frozen, name);
    if (!exp) {
      std::fprintf(stderr, "cluster_dsmem_partial_peer_2x2x2: missing case %s in %s\n", name, argv[1]);
      return false;
    }
    const size_t d = diff_words(got, *exp);
    if (d != 0u) {
      std::fprintf(stderr, "cluster_dsmem_partial_peer_2x2x2: %s mismatched %zu words vs %s\n", name, d, argv[1]);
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
    const auto got_store = emu_partial_subset_store_2x2x2();
    const auto got_load = emu_partial_subset_load_2x2x2(/*wrong_peer=*/false);
    launches += 2;

    if (diff_words(got_store, r_store) != 0u || !check_against_file("partial_subset_store_2x2x2", got_store)) {
      std::fprintf(stderr, "cluster_dsmem_partial_peer_2x2x2: partial_subset_store_2x2x2 failed under %s/%s\n", s.blocks, s.warps);
      return 1;
    }
    if (diff_words(got_load, r_load) != 0u || !check_against_file("partial_subset_load_2x2x2", got_load)) {
      std::fprintf(stderr, "cluster_dsmem_partial_peer_2x2x2: partial_subset_load_2x2x2 failed under %s/%s\n", s.blocks, s.warps);
      return 1;
    }

    // Wrong-peer control across every schedule: active subset {0,3,5,6} maps inactive peer (rank^1)
    // instead of active subset peer, corrupting 10 words on all 4 active ranks = 40 diffs.
    const auto bad_peer = emu_partial_subset_load_2x2x2(/*wrong_peer=*/true);
    const size_t bad_diffs = diff_words(bad_peer, r_load);
    if (bad_diffs != 40u) {
      std::fprintf(stderr, "cluster_dsmem_partial_peer_2x2x2: wrong-peer control under %s/%s expected 40 diffs, got %zu\n",
                   s.blocks, s.warps, bad_diffs);
      return 1;
    }
    ++control_checks;
  }

  std::printf(
      "cluster_dsmem_partial_peer_2x2x2: %d launches (1152 words/schedule, 4 schedules) exact vs CPU ref%s; "
      "wrong-peer control detected across all %d schedules (40 diffs each)\n",
      launches, have_file ? " and frozen ref" : "", control_checks);
  return 0;
}
