// SPDX-License-Identifier: Apache-2.0
// Standalone CPU reference and emulator replay fixture for portable depth-four 2x1x4 DSMEM peer-rank
// boundary access (exact byte 0 and byte 255 in 256 B dynamic shared memory).
// Verifies peer identity, untouched per-block guards across 4 schedules, frozen CPU reference replay,
// and rejects both a wrong-peer control (80 words) and a wrong-offset control (16 words).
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
constexpr uint32_t kFirstByteOff = 0u;
constexpr uint32_t kLastByteOff = kSmemBytes - 1u;  // byte 255
constexpr uint32_t kWordsPerBlock = 72u;

alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  return 0xD4000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (w & 0xFFFFu);
}

uint32_t src_word(uint32_t case_id, uint32_t owner_rank, uint32_t i) {
  return 0x5C000000u | ((case_id & 0xFu) << 20) | ((owner_rank & 0xFu) << 16) | (0x0A00u * (i + 1u)) | (i & 0xFFu);
}

uint32_t store_word(uint32_t sender_rank, uint32_t i) {
  return 0x7F000000u | ((sender_rank & 0xFu) << 16) | (0x0C00u * (i + 1u)) | (i & 0xFFu);
}

uint32_t first_byte_val(uint32_t case_id, uint32_t rank) {
  return (0x21u + 19u * case_id + 11u * rank) & 0xFFu;
}

uint32_t last_byte_val(uint32_t case_id, uint32_t rank) {
  return (0x91u + 23u * case_id + 13u * rank) & 0xFFu;
}

uint32_t peer_last_tag(uint32_t sender_rank) {
  return (0xE0u + 3u * sender_rank) & 0xFFu;
}

uint32_t first_guard_word(uint32_t case_id, uint32_t rank) {
  return (guard_word(case_id, rank, 0u) & 0xFFFFFF00u) | first_byte_val(case_id, rank);
}

uint32_t last_guard_word(uint32_t case_id, uint32_t rank) {
  return (guard_word(case_id, rank, kSmemWords - 1u) & 0x00FFFFFFu) | (last_byte_val(case_id, rank) << 24);
}

std::vector<uint32_t> ref_z4_boundary_store_2x1x4() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  for (uint32_t rank = 0u; rank < kRanks; ++rank) {
    const uint32_t rx = rank % 2u, rz = rank / 2u;
    const uint32_t peer = (rx ^ 1u) + 2u * ((rz + 1u) % 4u);
    const uint32_t sender = (rx ^ 1u) + 2u * ((rz + 3u) % 4u);
    uint32_t* const dst = out.data() + rank * kWordsPerBlock;
    dst[0] = rank;
    dst[1] = rx;
    dst[2] = rz;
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
  }
  return out;
}

std::vector<uint32_t> ref_z4_boundary_load_2x1x4() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  for (uint32_t rank = 0u; rank < kRanks; ++rank) {
    const uint32_t rx = rank % 2u, rz = rank / 2u;
    const uint32_t peer = rx + 2u * ((rz + 3u) % 4u);
    uint32_t* const dst = out.data() + rank * kWordsPerBlock;
    dst[0] = rank;
    dst[1] = rx;
    dst[2] = rz;
    dst[3] = peer;
    dst[4] = peer;
    dst[5] = 1u;
    dst[6] = 1u;
    dst[7] = first_byte_val(1u, peer) | (last_byte_val(1u, peer) << 8);
    for (uint32_t i = 0u; i < kSlotWords; ++i) dst[8u + i] = src_word(1u, peer, i);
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

std::vector<uint32_t> emu_z4_boundary_store_2x1x4() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(2u, 1u, 4u), dim3(32u, 1u, 1u), dim3(2u, 1u, 4u), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    const dim3 rel = __clusterRelativeBlockIdx();
    const uint32_t peer = (rel.x ^ 1u) + 2u * ((rel.z + 1u) % 4u);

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
      uint8_t* const peer_first = static_cast<uint8_t*>(__cluster_map_shared_rank(self_first, peer));
      uint8_t* const peer_last = static_cast<uint8_t*>(__cluster_map_shared_rank(self_last, peer));
      uint32_t* const peer_dst = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kStoreOff, peer));
      id[0] = rank;
      id[1] = rel.x;
      id[2] = rel.z;
      id[3] = peer;
      id[4] = __cluster_query_shared_rank(peer_last);
      id[5] = (__isClusterShared(peer_first) && !__isCtaShared(peer_first) &&
               __isClusterShared(peer_last) && !__isCtaShared(peer_last)) ? 1u : 0u;
      id[6] = (__cluster_map_shared_rank(peer_first, rank) == self_first &&
               __cluster_map_shared_rank(peer_last, rank) == self_last) ? 1u : 0u;
      id[7] = uint32_t(*peer_first);
      for (uint32_t i = 0u; i < kSlotWords; ++i) peer_dst[i] = store_word(rank, i);
      *peer_last = static_cast<uint8_t>(peer_last_tag(rank));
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

std::vector<uint32_t> emu_z4_boundary_load_2x1x4(bool wrong_peer, bool wrong_offset) {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(2u, 1u, 4u), dim3(32u, 1u, 1u), dim3(2u, 1u, 4u), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    const dim3 rel = __clusterRelativeBlockIdx();
    const uint32_t want_peer = rel.x + 2u * ((rel.z + 3u) % 4u);
    const uint32_t target_peer = wrong_peer ? (rel.x + 2u * ((rel.z + 2u) % 4u)) : want_peer;
    const uint32_t last_off = wrong_offset ? (kLastByteOff - 1u) : kLastByteOff;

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
      uint8_t* const map_last_src = reinterpret_cast<uint8_t*>(smem) + last_off;
      uint8_t* const peer_first = static_cast<uint8_t*>(__cluster_map_shared_rank(self_first, target_peer));
      uint8_t* const peer_last = static_cast<uint8_t*>(__cluster_map_shared_rank(map_last_src, target_peer));
      uint32_t* const peer_src = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kSrcOff, target_peer));
      uint32_t* const dst = out.data() + rank * kWordsPerBlock;
      dst[0] = rank;
      dst[1] = rel.x;
      dst[2] = rel.z;
      dst[3] = want_peer;
      dst[4] = __cluster_query_shared_rank(peer_last);
      dst[5] = (__isClusterShared(peer_first) && !__isCtaShared(peer_first) &&
                __isClusterShared(peer_last) && !__isCtaShared(peer_last)) ? 1u : 0u;
      dst[6] = (__cluster_map_shared_rank(peer_first, rank) == self_first &&
                __cluster_map_shared_rank(peer_last, rank) == self_last) ? 1u : 0u;
      dst[7] = uint32_t(*peer_first) | (uint32_t(*peer_last) << 8);
      for (uint32_t i = 0u; i < kSlotWords; ++i) dst[8u + i] = peer_src[i];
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
    std::fprintf(stderr, "cluster_dsmem_2x1x4_z4: cannot open %s\n", path);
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
      std::fprintf(stderr, "cluster_dsmem_2x1x4_z4: case %s truncated (%zu/%zu)\n",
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
  const auto r_store = ref_z4_boundary_store_2x1x4();
  const auto r_load = ref_z4_boundary_load_2x1x4();

  if (argc >= 2 && std::string(argv[1]) == "--dump-ref") {
    dump_case("z4_boundary_store_2x1x4", r_store);
    dump_case("z4_boundary_load_2x1x4", r_load);
    return 0;
  }

  std::vector<CaseRecord> frozen;
  const bool have_file = (argc >= 2);
  if (have_file && !load_ref(argv[1], frozen)) return 1;

  auto check_against_file = [&](const char* name, const std::vector<uint32_t>& got) -> bool {
    if (!have_file) return true;
    const auto* exp = find_case(frozen, name);
    if (!exp) {
      std::fprintf(stderr, "cluster_dsmem_2x1x4_z4: missing case %s in %s\n", name, argv[1]);
      return false;
    }
    const size_t d = diff_words(got, *exp);
    if (d != 0u) {
      std::fprintf(stderr, "cluster_dsmem_2x1x4_z4: %s mismatched %zu words vs %s\n", name, d, argv[1]);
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
    const auto got_store = emu_z4_boundary_store_2x1x4();
    const auto got_load = emu_z4_boundary_load_2x1x4(/*wrong_peer=*/false, /*wrong_offset=*/false);
    launches += 2;

    if (diff_words(got_store, r_store) != 0u || !check_against_file("z4_boundary_store_2x1x4", got_store)) {
      std::fprintf(stderr, "cluster_dsmem_2x1x4_z4: z4_boundary_store_2x1x4 failed under %s/%s\n", s.blocks, s.warps);
      return 1;
    }
    if (diff_words(got_load, r_load) != 0u || !check_against_file("z4_boundary_load_2x1x4", got_load)) {
      std::fprintf(stderr, "cluster_dsmem_2x1x4_z4: z4_boundary_load_2x1x4 failed under %s/%s\n", s.blocks, s.warps);
      return 1;
    }
  }

  setenv("CUDA_EMU_BLOCK_ORDER", "ascending", 1);
  setenv("CUDA_EMU_WARP_ORDER", "legacy", 1);

  // Control 1 (wrong peer): z+2 instead of z+3 corrupts query_rank (1), boundary_bytes (1), and 8 payload words
  // on all 8 ranks = 80 mismatched words.
  const auto bad_peer = emu_z4_boundary_load_2x1x4(/*wrong_peer=*/true, /*wrong_offset=*/false);
  const size_t bad_peer_diffs = diff_words(bad_peer, r_load);
  if (bad_peer_diffs != 80u) {
    std::fprintf(stderr, "cluster_dsmem_2x1x4_z4: wrong-peer control expected 80 diffs, got %zu\n", bad_peer_diffs);
    return 1;
  }

  // Control 2 (wrong offset): mapping byte 254 instead of byte 255 corrupts roundtrip_ok (1) and boundary_bytes (1)
  // on all 8 ranks = 16 mismatched words.
  const auto bad_off = emu_z4_boundary_load_2x1x4(/*wrong_peer=*/false, /*wrong_offset=*/true);
  const size_t bad_off_diffs = diff_words(bad_off, r_load);
  if (bad_off_diffs != 16u) {
    std::fprintf(stderr, "cluster_dsmem_2x1x4_z4: wrong-offset control expected 16 diffs, got %zu\n", bad_off_diffs);
    return 1;
  }

  std::printf(
      "cluster_dsmem_2x1x4_z4: %d launches (1152 words/schedule, 4 schedules) exact vs CPU ref%s; "
      "wrong-peer (%zu diffs) and wrong-offset (%zu diffs) controls detected\n",
      launches, have_file ? " and frozen ref" : "", bad_peer_diffs, bad_off_diffs);
  return 0;
}
