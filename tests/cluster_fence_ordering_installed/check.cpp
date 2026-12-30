// SPDX-License-Identifier: Apache-2.0
// Standalone CPU-first relocated acceptance fixture for isolated __threadfence_cluster()
// DSMEM producer-consumer ordering in a portable 4x1x1 cluster (SIZE=4):
//   Active producer: rank 0, active consumer: rank 2, inactive guarded ranks: {1, 3}.
//   Case 0 (fence_flag_handoff_4x1x1): producer writes 8 exact payload words + byte 255
//     into consumer DSMEM, calls __threadfence_cluster(), signals ready flag via atomicAdd
//     (zero intervening barriers); consumer polls flag + __threadfence_cluster() and verifies
//     exact payload, boundary bytes, and guards while inactive ranks {1, 3} stay untouched.
//   Case 1 (fence_relaxed_split_4x1x1): __threadfence_cluster() paired with
//     __cluster_barrier_arrive_relaxed() + __cluster_barrier_wait() + __threadfence_cluster();
//     consumer maps producer DSMEM, loads boundary bytes 0 & 255 + 8 exact payload words;
//     inactive ranks {1, 3} stay untouched. Wrong-peer control (consumer maps inactive rank 1)
//     detected across all 4 schedules (10 diffs each).
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMIC_ADD_U32
#include "cuda_builtins.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {
constexpr uint32_t kRanks = 4u;  // portable 4x1x1 cluster
constexpr uint32_t kProducerRank = 0u;
constexpr uint32_t kConsumerRank = 2u;
constexpr uint32_t kWrongPeerRank = 1u;  // inactive rank used by wrong-peer control
constexpr uint32_t kSmemBytes = 256u;
constexpr uint32_t kSmemWords = 64u;
constexpr uint32_t kSlotWords = 8u;
constexpr uint32_t kFlagOff = 1u;
constexpr uint32_t kStoreOff = 8u;
constexpr uint32_t kSrcOff = 16u;
constexpr uint32_t kFirstByteOff = 0u;
constexpr uint32_t kLastByteOff = kSmemBytes - 1u;  // byte 255
constexpr uint32_t kWordsPerBlock = 72u;
constexpr uint32_t kInactiveSentinel = 0xFFFFFFFFu;

alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  return 0xE6000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (w & 0xFFFFu);
}

uint32_t src_word(uint32_t case_id, uint32_t owner_rank, uint32_t i) {
  return 0x56000000u | ((case_id & 0xFu) << 20) | ((owner_rank & 0xFu) << 16) | (0x0D00u * (i + 1u)) | (i & 0xFFu);
}

uint32_t store_word(uint32_t sender_rank, uint32_t i) {
  return 0x76000000u | ((sender_rank & 0xFu) << 16) | (0x0B00u * (i + 1u)) | (i & 0xFFu);
}

uint32_t first_byte_val(uint32_t case_id, uint32_t rank) {
  return (0x41u + 29u * case_id + 17u * rank) & 0xFFu;
}

uint32_t last_byte_val(uint32_t case_id, uint32_t rank) {
  return (0xCDu + 23u * case_id + 19u * rank) & 0xFFu;
}

uint32_t peer_last_tag(uint32_t sender_rank) {
  return (0xE5u + 13u * sender_rank) & 0xFFu;
}

uint32_t first_guard_word(uint32_t case_id, uint32_t rank) {
  return (guard_word(case_id, rank, 0u) & 0xFFFFFF00u) | first_byte_val(case_id, rank);
}

uint32_t last_guard_word(uint32_t case_id, uint32_t rank) {
  return (guard_word(case_id, rank, kSmemWords - 1u) & 0x00FFFFFFu) | (last_byte_val(case_id, rank) << 24);
}

std::vector<uint32_t> ref_fence_flag_handoff_4x1x1() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  for (uint32_t rank = 0u; rank < kRanks; ++rank) {
    uint32_t* const dst = out.data() + rank * kWordsPerBlock;
    dst[0] = rank;
    dst[1] = kRanks;
    if (rank == kProducerRank) {
      dst[2] = 1u;  // producer
      dst[3] = kConsumerRank;
      dst[4] = kConsumerRank;
      dst[5] = 1u;
      dst[6] = 1u;
      dst[7] = first_byte_val(0u, kConsumerRank);
    } else if (rank == kConsumerRank) {
      dst[2] = 2u;  // consumer
      dst[3] = kProducerRank;
      dst[4] = kConsumerRank;
      dst[5] = 1u;
      dst[6] = 1u;
      dst[7] = first_byte_val(0u, kConsumerRank) | (peer_last_tag(kProducerRank) << 8);
    } else {
      dst[2] = 0u;  // inactive guarded rank
      dst[3] = kInactiveSentinel;
      dst[4] = rank;
      dst[5] = 1u;
      dst[6] = 1u;
      dst[7] = first_byte_val(0u, rank) | (last_byte_val(0u, rank) << 8);
    }
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      if (w == 0u) dst[8u + w] = first_guard_word(0u, rank);
      else if (w == kFlagOff) dst[8u + w] = (rank == kConsumerRank) ? 1u : 0u;
      else if (rank == kConsumerRank && w >= kStoreOff && w < kStoreOff + kSlotWords)
        dst[8u + w] = store_word(kProducerRank, w - kStoreOff);
      else if (w >= kSrcOff && w < kSrcOff + kSlotWords) dst[8u + w] = src_word(0u, rank, w - kSrcOff);
      else if (w == kSmemWords - 1u) {
        if (rank == kConsumerRank)
          dst[8u + w] = (guard_word(0u, rank, w) & 0x00FFFFFFu) | (peer_last_tag(kProducerRank) << 24);
        else
          dst[8u + w] = last_guard_word(0u, rank);
      } else {
        dst[8u + w] = guard_word(0u, rank, w);
      }
    }
  }
  return out;
}

std::vector<uint32_t> ref_fence_relaxed_split_4x1x1() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  for (uint32_t rank = 0u; rank < kRanks; ++rank) {
    uint32_t* const dst = out.data() + rank * kWordsPerBlock;
    dst[0] = rank;
    dst[1] = kRanks;
    if (rank == kConsumerRank) {
      dst[2] = 2u;  // consumer
      dst[3] = kProducerRank;
      dst[4] = kProducerRank;
      dst[5] = 1u;
      dst[6] = 1u;
      dst[7] = first_byte_val(1u, kProducerRank) | (last_byte_val(1u, kProducerRank) << 8);
      for (uint32_t i = 0u; i < kSlotWords; ++i) dst[8u + i] = src_word(1u, kProducerRank, i);
    } else {
      dst[2] = (rank == kProducerRank) ? 1u : 0u;
      dst[3] = (rank == kProducerRank) ? kConsumerRank : kInactiveSentinel;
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
  return out;
}

std::vector<uint32_t> emu_fence_flag_handoff_4x1x1() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(kRanks, 1u, 1u), dim3(32u, 1u, 1u), dim3(kRanks, 1u, 1u), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    if (threadIdx.x == 0u) {
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        if (w == 0u) smem[w] = first_guard_word(0u, rank);
        else if (w == kFlagOff) smem[w] = 0u;
        else if (w >= kSrcOff && w < kSrcOff + kSlotWords) smem[w] = src_word(0u, rank, w - kSrcOff);
        else if (w == kSmemWords - 1u) smem[w] = last_guard_word(0u, rank);
        else smem[w] = guard_word(0u, rank, w);
      }
    }
    // Initial setup barrier only: ensures flags and guards are initialized before producer starts.
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    uint32_t id[8] = {};
    if (threadIdx.x == 0u) {
      uint8_t* const self_first = reinterpret_cast<uint8_t*>(smem) + kFirstByteOff;
      uint8_t* const self_last = reinterpret_cast<uint8_t*>(smem) + kLastByteOff;
      id[0] = rank;
      id[1] = __clusterSizeInBlocks();
      if (rank == kProducerRank) {
        uint8_t* const peer_first = static_cast<uint8_t*>(__cluster_map_shared_rank(self_first, kConsumerRank));
        uint8_t* const peer_last = static_cast<uint8_t*>(__cluster_map_shared_rank(self_last, kConsumerRank));
        uint32_t* const peer_dst = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kStoreOff, kConsumerRank));
        uint32_t* const peer_flag = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kFlagOff, kConsumerRank));
        id[2] = 1u;
        id[3] = kConsumerRank;
        id[4] = __cluster_query_shared_rank(peer_last);
        id[5] = (__isClusterShared(peer_first) && !__isCtaShared(peer_first) &&
                 __isClusterShared(peer_last) && !__isCtaShared(peer_last)) ? 1u : 0u;
        id[6] = (__cluster_map_shared_rank(peer_first, rank) == self_first &&
                 __cluster_map_shared_rank(peer_last, rank) == self_last) ? 1u : 0u;
        id[7] = uint32_t(*peer_first);
        for (uint32_t i = 0u; i < kSlotWords; ++i) peer_dst[i] = store_word(kProducerRank, i);
        *peer_last = static_cast<uint8_t>(peer_last_tag(kProducerRank));
        __threadfence_cluster();
        atomicAdd(peer_flag, 1u);
      } else if (rank == kConsumerRank) {
        while (*(volatile uint32_t*)(smem + kFlagOff) == 0u) __threadfence_cluster();
        __threadfence_cluster();
        id[2] = 2u;
        id[3] = kProducerRank;
        id[4] = __cluster_query_shared_rank(self_last);
        id[5] = (__isCtaShared(self_first) && __isClusterShared(self_first) &&
                 __isCtaShared(self_last) && __isClusterShared(self_last)) ? 1u : 0u;
        id[6] = 1u;
        id[7] = uint32_t(*self_first) | (uint32_t(*self_last) << 8);
      } else {
        id[2] = 0u;
        id[3] = kInactiveSentinel;
        id[4] = __cluster_query_shared_rank(self_last);
        id[5] = (__isCtaShared(self_first) && __isClusterShared(self_first) &&
                 __isCtaShared(self_last) && __isClusterShared(self_last)) ? 1u : 0u;
        id[6] = 1u;
        id[7] = uint32_t(*self_first) | (uint32_t(*self_last) << 8);
      }
      uint32_t* const dst = out.data() + rank * kWordsPerBlock;
      for (uint32_t i = 0u; i < 8u; ++i) dst[i] = id[i];
      for (uint32_t w = 0u; w < kSmemWords; ++w) dst[8u + w] = smem[w];
    }
    // Teardown barrier only: keeps peer DSMEM valid until all blocks exit.
    __cluster_barrier_arrive();
    __cluster_barrier_wait();
  });
  return out;
}

std::vector<uint32_t> emu_fence_relaxed_split_4x1x1(bool wrong_peer) {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(kRanks, 1u, 1u), dim3(32u, 1u, 1u), dim3(kRanks, 1u, 1u), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    if (threadIdx.x == 0u) {
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        if (w == 0u) smem[w] = first_guard_word(1u, rank);
        else if (w >= kSrcOff && w < kSrcOff + kSlotWords) smem[w] = src_word(1u, rank, w - kSrcOff);
        else if (w == kSmemWords - 1u) smem[w] = last_guard_word(1u, rank);
        else smem[w] = guard_word(1u, rank, w);
      }
    }
    __syncthreads();
    __threadfence_cluster();
    __cluster_barrier_arrive_relaxed();
    __cluster_barrier_wait();
    __threadfence_cluster();

    if (threadIdx.x == 0u) {
      uint8_t* const self_first = reinterpret_cast<uint8_t*>(smem) + kFirstByteOff;
      uint8_t* const self_last = reinterpret_cast<uint8_t*>(smem) + kLastByteOff;
      uint32_t* const dst = out.data() + rank * kWordsPerBlock;
      dst[0] = rank;
      dst[1] = __clusterSizeInBlocks();
      if (rank == kConsumerRank) {
        const uint32_t target_peer = wrong_peer ? kWrongPeerRank : kProducerRank;
        uint8_t* const peer_first = static_cast<uint8_t*>(__cluster_map_shared_rank(self_first, target_peer));
        uint8_t* const peer_last = static_cast<uint8_t*>(__cluster_map_shared_rank(self_last, target_peer));
        uint32_t* const peer_src = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kSrcOff, target_peer));
        dst[2] = 2u;
        dst[3] = kProducerRank;
        dst[4] = __cluster_query_shared_rank(peer_last);
        dst[5] = (__isClusterShared(peer_first) && !__isCtaShared(peer_first) &&
                  __isClusterShared(peer_last) && !__isCtaShared(peer_last)) ? 1u : 0u;
        dst[6] = (__cluster_map_shared_rank(peer_first, rank) == self_first &&
                  __cluster_map_shared_rank(peer_last, rank) == self_last) ? 1u : 0u;
        dst[7] = uint32_t(*peer_first) | (uint32_t(*peer_last) << 8);
        for (uint32_t i = 0u; i < kSlotWords; ++i) dst[8u + i] = peer_src[i];
      } else {
        dst[2] = (rank == kProducerRank) ? 1u : 0u;
        dst[3] = (rank == kProducerRank) ? kConsumerRank : kInactiveSentinel;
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
    std::fprintf(stderr, "cluster_fence_ordering_installed: cannot open %s\n", path);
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
      std::fprintf(stderr, "cluster_fence_ordering_installed: case %s truncated (%zu/%zu)\n",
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
  const auto r_handoff = ref_fence_flag_handoff_4x1x1();
  const auto r_split = ref_fence_relaxed_split_4x1x1();

  if (argc >= 2 && std::string(argv[1]) == "--dump-ref") {
    dump_case("fence_flag_handoff_4x1x1", r_handoff);
    dump_case("fence_relaxed_split_4x1x1", r_split);
    return 0;
  }

  std::vector<CaseRecord> frozen;
  const bool have_file = (argc >= 2);
  if (have_file && !load_ref(argv[1], frozen)) return 1;

  auto check_against_file = [&](const char* name, const std::vector<uint32_t>& got) -> bool {
    if (!have_file) return true;
    const auto* exp = find_case(frozen, name);
    if (!exp) {
      std::fprintf(stderr, "cluster_fence_ordering_installed: missing case %s in %s\n", name, argv[1]);
      return false;
    }
    const size_t d = diff_words(got, *exp);
    if (d != 0u) {
      std::fprintf(stderr, "cluster_fence_ordering_installed: %s mismatched %zu words vs %s\n", name, d, argv[1]);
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
    const auto got_handoff = emu_fence_flag_handoff_4x1x1();
    const auto got_split = emu_fence_relaxed_split_4x1x1(/*wrong_peer=*/false);
    launches += 2;

    if (diff_words(got_handoff, r_handoff) != 0u || !check_against_file("fence_flag_handoff_4x1x1", got_handoff)) {
      std::fprintf(stderr, "cluster_fence_ordering_installed: fence_flag_handoff_4x1x1 failed under %s/%s\n",
                   s.blocks, s.warps);
      return 1;
    }
    if (diff_words(got_split, r_split) != 0u || !check_against_file("fence_relaxed_split_4x1x1", got_split)) {
      std::fprintf(stderr, "cluster_fence_ordering_installed: fence_relaxed_split_4x1x1 failed under %s/%s\n",
                   s.blocks, s.warps);
      return 1;
    }

    // Wrong-peer negative control across every schedule: consumer (rank 2) maps inactive rank 1
    // instead of producer rank 0, corrupting 10 words on rank 2 (query_rank + boundary bytes + 8 payload words).
    const auto bad = emu_fence_relaxed_split_4x1x1(/*wrong_peer=*/true);
    const size_t bad_diffs = diff_words(bad, r_split);
    if (bad_diffs != 10u) {
      std::fprintf(stderr, "cluster_fence_ordering_installed: wrong-peer control under %s/%s expected 10 diffs, got %zu\n",
                   s.blocks, s.warps, bad_diffs);
      return 1;
    }
    ++control_checks;
  }

  std::printf(
      "cluster_fence_ordering_installed: %d launches (576 words/schedule, 4 schedules) exact vs CPU ref%s; "
      "wrong-peer control detected across all %d schedules (10 diffs each)\n",
      launches, have_file ? " and frozen ref" : "", control_checks);
  return 0;
}
