// SPDX-License-Identifier: Apache-2.0
// Standalone CPU reference and emulator replay fixture for portable depth-two 4x1x2 DSMEM split-barrier
// boundary and distinct peer-rank operations.
// Covers both __cluster_barrier_arrive()/__cluster_barrier_wait() and
// __threadfence_cluster() + __cluster_barrier_arrive_relaxed()/__cluster_barrier_wait() with independent
// local work between arrive and wait, exact last-valid-byte (byte 255) DSMEM peer mapping, untouched
// per-block guards across 4 schedules, frozen CPU reference replay, and a wrong-peer control.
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
constexpr uint32_t kRanks = 8u;
constexpr uint32_t kSmemBytes = 256u;
constexpr uint32_t kSmemWords = 64u;
constexpr uint32_t kSlotWords = 8u;
constexpr uint32_t kStoreOff = 8u;
constexpr uint32_t kSrcOff = 16u;
constexpr uint32_t kLastByteOff = kSmemBytes - 1u;  // byte 255
constexpr uint32_t kWordsPerBlock = 72u;

alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  return 0xC4000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (w & 0xFFFFu);
}

uint32_t src_word(uint32_t case_id, uint32_t owner_rank, uint32_t i) {
  return 0x5E000000u | ((case_id & 0xFu) << 20) | ((owner_rank & 0xFu) << 16) | (0x0B00u * (i + 1u)) | (i & 0xFFu);
}

uint32_t store_word(uint32_t sender_rank, uint32_t i) {
  return 0x7A000000u | ((sender_rank & 0xFu) << 16) | (0x0D00u * (i + 1u)) | (i & 0xFFu);
}

uint32_t last_byte_val(uint32_t case_id, uint32_t rank) {
  return (0xA0u + 17u * case_id + 13u * rank) & 0xFFu;
}

uint32_t last_guard_word(uint32_t case_id, uint32_t rank) {
  return (guard_word(case_id, rank, kSmemWords - 1u) & 0x00FFFFFFu) | (last_byte_val(case_id, rank) << 24);
}

uint32_t local_work(uint32_t phase, uint32_t rank) {
  uint32_t acc = 0x13579BDFu ^ (phase * 0x01010101u) ^ (rank * 0x00010001u);
  for (uint32_t step = 0u; step < 16u; ++step) {
    acc = (acc * 1664525u) + 1013904223u + (step ^ rank);
    acc ^= (acc >> 13);
  }
  return acc;
}

std::vector<uint32_t> ref_split_release_4x1x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  for (uint32_t rank = 0u; rank < kRanks; ++rank) {
    const uint32_t rx = rank % 4u, rz = rank / 4u;
    const uint32_t peer = ((rx + 3u) % 4u) + 4u * (rz ^ 1u);
    const uint32_t work = local_work(0u, rank);
    uint32_t* const dst = out.data() + rank * kWordsPerBlock;
    dst[0] = rank;
    dst[1] = rx;
    dst[2] = rz;
    dst[3] = peer;
    dst[4] = peer;
    dst[5] = 1u;
    dst[6] = 1u;
    dst[7] = last_byte_val(0u, peer) | (work << 8);
    for (uint32_t i = 0u; i < kSlotWords; ++i) dst[8u + i] = src_word(0u, peer, i) ^ (work + i);
    uint32_t pos = 16u;
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      if (w >= kSrcOff && w < kSrcOff + kSlotWords) continue;
      dst[pos++] = (w == kSmemWords - 1u) ? last_guard_word(0u, rank) : guard_word(0u, rank, w);
    }
  }
  return out;
}

std::vector<uint32_t> ref_split_relaxed_4x1x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  for (uint32_t rank = 0u; rank < kRanks; ++rank) {
    const uint32_t rx = rank % 4u, rz = rank / 4u;
    const uint32_t peer = ((rx + 1u) % 4u) + 4u * (rz ^ 1u);
    const uint32_t sender = ((rx + 3u) % 4u) + 4u * (rz ^ 1u);
    const uint32_t sender_work = local_work(1u, sender);
    const uint32_t work2 = local_work(2u, rank);
    uint32_t* const dst = out.data() + rank * kWordsPerBlock;
    dst[0] = rank;
    dst[1] = rx;
    dst[2] = rz;
    dst[3] = peer;
    dst[4] = peer;
    dst[5] = 1u;
    dst[6] = 1u;
    dst[7] = last_byte_val(1u, peer) | (work2 << 8);
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      if (w >= kStoreOff && w < kStoreOff + kSlotWords) dst[8u + w] = store_word(sender, w - kStoreOff) ^ sender_work;
      else if (w >= kSrcOff && w < kSrcOff + kSlotWords) dst[8u + w] = src_word(1u, rank, w - kSrcOff);
      else if (w == kSmemWords - 1u) dst[8u + w] = last_guard_word(1u, rank);
      else dst[8u + w] = guard_word(1u, rank, w);
    }
  }
  return out;
}

std::vector<uint32_t> emu_split_release_4x1x2(bool wrong_peer) {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(4u, 1u, 2u), dim3(32u, 1u, 1u), dim3(4u, 1u, 2u), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    const dim3 rel = __clusterRelativeBlockIdx();
    const uint32_t want_peer = ((rel.x + 3u) % 4u) + 4u * (rel.z ^ 1u);
    const uint32_t target_peer = wrong_peer ? (((rel.x + 3u) % 4u) + 4u * rel.z) : want_peer;

    if (threadIdx.x == 0u) {
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        if (w >= kSrcOff && w < kSrcOff + kSlotWords) smem[w] = src_word(0u, rank, w - kSrcOff);
        else if (w == kSmemWords - 1u) smem[w] = last_guard_word(0u, rank);
        else smem[w] = guard_word(0u, rank, w);
      }
    }
    __cluster_barrier_arrive();
    const uint32_t work = local_work(0u, rank);
    __cluster_barrier_wait();

    if (threadIdx.x == 0u) {
      uint8_t* const self_last = reinterpret_cast<uint8_t*>(smem) + kLastByteOff;
      uint8_t* const peer_last = static_cast<uint8_t*>(__cluster_map_shared_rank(self_last, target_peer));
      uint32_t* const peer_src = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kSrcOff, target_peer));
      uint32_t* const dst = out.data() + rank * kWordsPerBlock;
      dst[0] = rank;
      dst[1] = rel.x;
      dst[2] = rel.z;
      dst[3] = want_peer;
      dst[4] = __cluster_query_shared_rank(peer_last);
      dst[5] = (__isClusterShared(peer_last) && !__isCtaShared(peer_last)) ? 1u : 0u;
      dst[6] = (__cluster_map_shared_rank(peer_last, rank) == self_last) ? 1u : 0u;
      dst[7] = uint32_t(*peer_last) | (work << 8);
      for (uint32_t i = 0u; i < kSlotWords; ++i) dst[8u + i] = peer_src[i] ^ (work + i);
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

std::vector<uint32_t> emu_split_relaxed_4x1x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(4u, 1u, 2u), dim3(32u, 1u, 1u), dim3(4u, 1u, 2u), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    const dim3 rel = __clusterRelativeBlockIdx();
    const uint32_t peer = ((rel.x + 1u) % 4u) + 4u * (rel.z ^ 1u);

    if (threadIdx.x == 0u) {
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        if (w >= kSrcOff && w < kSrcOff + kSlotWords) smem[w] = src_word(1u, rank, w - kSrcOff);
        else if (w == kSmemWords - 1u) smem[w] = last_guard_word(1u, rank);
        else smem[w] = guard_word(1u, rank, w);
      }
    }
    __threadfence_cluster();
    __cluster_barrier_arrive_relaxed();
    const uint32_t work1 = local_work(1u, rank);
    __cluster_barrier_wait();
    __threadfence_cluster();

    uint32_t id[8] = {};
    if (threadIdx.x == 0u) {
      uint8_t* const self_last = reinterpret_cast<uint8_t*>(smem) + kLastByteOff;
      uint8_t* const peer_last = static_cast<uint8_t*>(__cluster_map_shared_rank(self_last, peer));
      uint32_t* const peer_dst = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kStoreOff, peer));
      id[0] = rank;
      id[1] = rel.x;
      id[2] = rel.z;
      id[3] = peer;
      id[4] = __cluster_query_shared_rank(peer_last);
      id[5] = (__isClusterShared(peer_last) && !__isCtaShared(peer_last)) ? 1u : 0u;
      id[6] = (__cluster_map_shared_rank(peer_last, rank) == self_last) ? 1u : 0u;
      id[7] = uint32_t(*peer_last);
      for (uint32_t i = 0u; i < kSlotWords; ++i) peer_dst[i] = store_word(rank, i) ^ work1;
    }
    __threadfence_cluster();
    __cluster_barrier_arrive_relaxed();
    const uint32_t work2 = local_work(2u, rank);
    __cluster_barrier_wait();
    __threadfence_cluster();

    if (threadIdx.x == 0u) {
      uint32_t* const dst = out.data() + rank * kWordsPerBlock;
      for (uint32_t i = 0u; i < 7u; ++i) dst[i] = id[i];
      dst[7] = id[7] | (work2 << 8);
      for (uint32_t w = 0u; w < kSmemWords; ++w) dst[8u + w] = smem[w];
    }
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
    std::fprintf(stderr, "cluster_dsmem_4x1x2_split: cannot open %s\n", path);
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
      std::fprintf(stderr, "cluster_dsmem_4x1x2_split: case %s truncated (%zu/%zu)\n",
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
  const auto r_rel = ref_split_release_4x1x2();
  const auto r_rlx = ref_split_relaxed_4x1x2();

  if (argc >= 2 && std::string(argv[1]) == "--dump-ref") {
    dump_case("split_release_4x1x2", r_rel);
    dump_case("split_relaxed_4x1x2", r_rlx);
    return 0;
  }

  std::vector<CaseRecord> frozen;
  const bool have_file = (argc >= 2);
  if (have_file && !load_ref(argv[1], frozen)) return 1;

  auto check_against_file = [&](const char* name, const std::vector<uint32_t>& got) -> bool {
    if (!have_file) return true;
    const auto* exp = find_case(frozen, name);
    if (!exp) {
      std::fprintf(stderr, "cluster_dsmem_4x1x2_split: missing case %s in %s\n", name, argv[1]);
      return false;
    }
    const size_t d = diff_words(got, *exp);
    if (d != 0u) {
      std::fprintf(stderr, "cluster_dsmem_4x1x2_split: %s mismatched %zu words vs %s\n", name, d, argv[1]);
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
  for (const auto& s : scheds) {
    setenv("CUDA_EMU_BLOCK_ORDER", s.blocks, 1);
    setenv("CUDA_EMU_WARP_ORDER", s.warps, 1);
    const auto got_rel = emu_split_release_4x1x2(/*wrong_peer=*/false);
    const auto got_rlx = emu_split_relaxed_4x1x2();
    launches += 2;

    if (diff_words(got_rel, r_rel) != 0u || !check_against_file("split_release_4x1x2", got_rel)) {
      std::fprintf(stderr, "cluster_dsmem_4x1x2_split: split_release_4x1x2 failed under %s/%s\n", s.blocks, s.warps);
      return 1;
    }
    if (diff_words(got_rlx, r_rlx) != 0u || !check_against_file("split_relaxed_4x1x2", got_rlx)) {
      std::fprintf(stderr, "cluster_dsmem_4x1x2_split: split_relaxed_4x1x2 failed under %s/%s\n", s.blocks, s.warps);
      return 1;
    }
  }

  // Wrong-peer control: flattening the z flip in split_release_4x1x2 must corrupt query_rank (1),
  // last-byte read (1), and all 8 folded payload words on all 8 ranks = 80 mismatched words.
  setenv("CUDA_EMU_BLOCK_ORDER", "ascending", 1);
  setenv("CUDA_EMU_WARP_ORDER", "legacy", 1);
  const auto bad = emu_split_release_4x1x2(/*wrong_peer=*/true);
  const size_t bad_diffs = diff_words(bad, r_rel);
  if (bad_diffs != 80u) {
    std::fprintf(stderr, "cluster_dsmem_4x1x2_split: wrong-peer control expected 80 diffs, got %zu\n", bad_diffs);
    return 1;
  }

  std::printf(
      "cluster_dsmem_4x1x2_split: %d launches (1152 words/schedule, 4 schedules) exact vs CPU ref%s; "
      "wrong-peer control detected (%zu diffs)\n",
      launches, have_file ? " and frozen ref" : "", bad_diffs);
  return 0;
}
