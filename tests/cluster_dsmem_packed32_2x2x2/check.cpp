// SPDX-License-Identifier: Apache-2.0
// Standalone CPU-first relocated acceptance fixture for portable 2x2x2 (SIZE=8) DSMEM aligned
// 32-bit (uint32_t) peer stores and loads at the last aligned 32-bit word (smem[63], bytes
// 252..255 in 256 B dynamic shared memory) and first 32-bit word (smem[0], bytes 0..3), with
// untouched neighboring guards (smem[1], smem[62]) and a half-width (16-bit store at byte 252
// leaving bytes 254..255 stale) control across all 4 schedules.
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
constexpr uint32_t kSlotWords = 8u;
constexpr uint32_t kStoreOff = 8u;
constexpr uint32_t kSrcOff = 16u;
constexpr uint32_t kFirstWordIdx = 0u;
constexpr uint32_t kAdjWordIdx = 62u;   // bytes 248..251 (neighboring guard)
constexpr uint32_t kLastWordIdx = 63u;  // bytes 252..255 (last aligned 32-bit word)
constexpr uint32_t kWordsPerBlock = 72u;

alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  return 0xE3000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (w & 0xFFFFu);
}

uint32_t first_w32(uint32_t case_id, uint32_t rank) {
  return 0x33000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | ((rank * 37u + 17u) & 0xFFFFu);
}

uint32_t init_last_w32(uint32_t case_id, uint32_t rank) {
  return 0x43000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | ((rank * 53u + 29u) & 0xFFFFu);
}

uint32_t peer_last_w32(uint32_t sender_rank) {
  return 0x6C000000u | ((sender_rank & 0xFu) << 16) | ((sender_rank * 71u + 0x1235u) & 0xFFFFu);
}

uint32_t src_w32(uint32_t case_id, uint32_t owner_rank, uint32_t i) {
  return 0x53000000u | ((case_id & 0xFu) << 20) | ((owner_rank & 0xFu) << 16) | (0x0D00u * (i + 1u)) | i;
}

uint32_t store_w32(uint32_t sender_rank, uint32_t i) {
  return 0x73000000u | ((sender_rank & 0xFu) << 16) | (0x0B00u * (i + 1u)) | i;
}

std::vector<uint32_t> ref_packed32_boundary_store_2x2x2() {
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
        dst[6] = first_w32(0u, peer);
        dst[7] = guard_word(0u, peer, kAdjWordIdx);
        for (uint32_t w = 0u; w < kSmemWords; ++w) {
          if (w == kFirstWordIdx) dst[8u + w] = first_w32(0u, rank);
          else if (w >= kStoreOff && w < kStoreOff + kSlotWords) dst[8u + w] = store_w32(sender, w - kStoreOff);
          else if (w >= kSrcOff && w < kSrcOff + kSlotWords) dst[8u + w] = src_w32(0u, rank, w - kSrcOff);
          else if (w == kLastWordIdx) dst[8u + w] = peer_last_w32(sender);
          else dst[8u + w] = guard_word(0u, rank, w);
        }
      }
    }
  }
  return out;
}

std::vector<uint32_t> ref_packed32_boundary_load_2x2x2() {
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
        dst[6] = first_w32(1u, peer);
        dst[7] = init_last_w32(1u, peer);
        for (uint32_t i = 0u; i < kSlotWords; ++i) dst[8u + i] = src_w32(1u, peer, i);
        uint32_t pos = 16u;
        for (uint32_t w = 0u; w < kSmemWords; ++w) {
          if (w >= kSrcOff && w < kSrcOff + kSlotWords) continue;
          if (w == kFirstWordIdx) dst[pos++] = first_w32(1u, rank);
          else if (w == kLastWordIdx) dst[pos++] = init_last_w32(1u, rank);
          else dst[pos++] = guard_word(1u, rank, w);
        }
      }
    }
  }
  return out;
}

std::vector<uint32_t> emu_packed32_boundary_store_2x2x2(bool half_width) {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(kDimX, kDimY, kDimZ), dim3(32u, 1u, 1u), dim3(kDimX, kDimY, kDimZ), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    const dim3 rel = __clusterRelativeBlockIdx();
    const uint32_t peer = (rank + 1u) & 7u;

    if (threadIdx.x == 0u) {
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        if (w == kFirstWordIdx) smem[w] = first_w32(0u, rank);
        else if (w >= kSrcOff && w < kSrcOff + kSlotWords) smem[w] = src_w32(0u, rank, w - kSrcOff);
        else if (w == kLastWordIdx) smem[w] = init_last_w32(0u, rank);
        else smem[w] = guard_word(0u, rank, w);
      }
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    uint32_t id[8] = {};
    if (threadIdx.x == 0u) {
      uint32_t* const self_w0 = smem + kFirstWordIdx;
      uint32_t* const self_w62 = smem + kAdjWordIdx;
      uint32_t* const self_w63 = smem + kLastWordIdx;
      uint32_t* const peer_w0 = static_cast<uint32_t*>(__cluster_map_shared_rank(self_w0, peer));
      uint32_t* const peer_w62 = static_cast<uint32_t*>(__cluster_map_shared_rank(self_w62, peer));
      uint32_t* const peer_w63 = static_cast<uint32_t*>(__cluster_map_shared_rank(self_w63, peer));
      uint32_t* const peer_slot = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kStoreOff, peer));
      id[0] = rank;
      id[1] = rel.x | (rel.y << 4) | (rel.z << 8);
      id[2] = peer;
      id[3] = __cluster_query_shared_rank(peer_w63);
      id[4] = (__isClusterShared(peer_w0) && !__isCtaShared(peer_w0) &&
               __isClusterShared(peer_w63) && !__isCtaShared(peer_w63)) ? 1u : 0u;
      id[5] = (__cluster_map_shared_rank(peer_w0, rank) == self_w0 &&
               __cluster_map_shared_rank(peer_w63, rank) == self_w63) ? 1u : 0u;
      id[6] = *peer_w0;
      id[7] = *peer_w62;
      for (uint32_t i = 0u; i < kSlotWords; ++i) peer_slot[i] = store_w32(rank, i);
      const uint32_t last_val = peer_last_w32(rank);
      if (half_width) {
        // Half-width negative control: 16-bit store at byte 252 leaves upper 16 bits (bytes 254..255) stale.
        *reinterpret_cast<uint16_t*>(peer_w63) = static_cast<uint16_t>(last_val & 0xFFFFu);
      } else {
        *peer_w63 = last_val;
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

std::vector<uint32_t> emu_packed32_boundary_load_2x2x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(kDimX, kDimY, kDimZ), dim3(32u, 1u, 1u), dim3(kDimX, kDimY, kDimZ), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    const dim3 rel = __clusterRelativeBlockIdx();
    const uint32_t peer = (rank + 7u) & 7u;

    if (threadIdx.x == 0u) {
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        if (w == kFirstWordIdx) smem[w] = first_w32(1u, rank);
        else if (w >= kSrcOff && w < kSrcOff + kSlotWords) smem[w] = src_w32(1u, rank, w - kSrcOff);
        else if (w == kLastWordIdx) smem[w] = init_last_w32(1u, rank);
        else smem[w] = guard_word(1u, rank, w);
      }
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    if (threadIdx.x == 0u) {
      uint32_t* const self_w0 = smem + kFirstWordIdx;
      uint32_t* const self_w63 = smem + kLastWordIdx;
      uint32_t* const peer_w0 = static_cast<uint32_t*>(__cluster_map_shared_rank(self_w0, peer));
      uint32_t* const peer_w63 = static_cast<uint32_t*>(__cluster_map_shared_rank(self_w63, peer));
      uint32_t* const peer_src = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kSrcOff, peer));
      uint32_t* const dst = out.data() + rank * kWordsPerBlock;
      dst[0] = rank;
      dst[1] = rel.x | (rel.y << 4) | (rel.z << 8);
      dst[2] = peer;
      dst[3] = __cluster_query_shared_rank(peer_w63);
      dst[4] = (__isClusterShared(peer_w0) && !__isCtaShared(peer_w0) &&
                __isClusterShared(peer_w63) && !__isCtaShared(peer_w63)) ? 1u : 0u;
      dst[5] = (__cluster_map_shared_rank(peer_w0, rank) == self_w0 &&
                __cluster_map_shared_rank(peer_w63, rank) == self_w63) ? 1u : 0u;
      dst[6] = *peer_w0;
      dst[7] = *peer_w63;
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
    std::fprintf(stderr, "cluster_dsmem_packed32_2x2x2: cannot open %s\n", path);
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
      std::fprintf(stderr, "cluster_dsmem_packed32_2x2x2: case %s truncated (%zu/%zu)\n",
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
  const auto r_store = ref_packed32_boundary_store_2x2x2();
  const auto r_load = ref_packed32_boundary_load_2x2x2();

  if (argc >= 2 && std::string(argv[1]) == "--dump-ref") {
    dump_case("packed32_boundary_store_2x2x2", r_store);
    dump_case("packed32_boundary_load_2x2x2", r_load);
    return 0;
  }

  std::vector<CaseRecord> frozen;
  const bool have_file = (argc >= 2);
  if (have_file && !load_ref(argv[1], frozen)) return 1;

  auto check_against_file = [&](const char* name, const std::vector<uint32_t>& got) -> bool {
    if (!have_file) return true;
    const auto* exp = find_case(frozen, name);
    if (!exp) {
      std::fprintf(stderr, "cluster_dsmem_packed32_2x2x2: missing case %s in %s\n", name, argv[1]);
      return false;
    }
    const size_t d = diff_words(got, *exp);
    if (d != 0u) {
      std::fprintf(stderr, "cluster_dsmem_packed32_2x2x2: %s mismatched %zu words vs %s\n", name, d, argv[1]);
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
    const auto got_store = emu_packed32_boundary_store_2x2x2(/*half_width=*/false);
    const auto got_load = emu_packed32_boundary_load_2x2x2();
    launches += 2;

    if (diff_words(got_store, r_store) != 0u || !check_against_file("packed32_boundary_store_2x2x2", got_store)) {
      std::fprintf(stderr, "cluster_dsmem_packed32_2x2x2: packed32_boundary_store_2x2x2 failed under %s/%s\n",
                   s.blocks, s.warps);
      return 1;
    }
    if (diff_words(got_load, r_load) != 0u || !check_against_file("packed32_boundary_load_2x2x2", got_load)) {
      std::fprintf(stderr, "cluster_dsmem_packed32_2x2x2: packed32_boundary_load_2x2x2 failed under %s/%s\n",
                   s.blocks, s.warps);
      return 1;
    }

    // Half-width negative control across every schedule: 16-bit store at byte 252 leaves
    // upper 16 bits (bytes 254..255) of smem[63] stale on all 8 ranks = 8 diffs.
    const auto bad = emu_packed32_boundary_store_2x2x2(/*half_width=*/true);
    const size_t bad_diffs = diff_words(bad, r_store);
    if (bad_diffs != 8u) {
      std::fprintf(stderr, "cluster_dsmem_packed32_2x2x2: half-width control under %s/%s expected 8 diffs, got %zu\n",
                   s.blocks, s.warps, bad_diffs);
      return 1;
    }
    ++control_checks;
  }

  std::printf(
      "cluster_dsmem_packed32_2x2x2: %d launches (1152 words/schedule, 4 schedules) exact vs CPU ref%s; "
      "half-width control detected across all %d schedules (8 diffs each)\n",
      launches, have_file ? " and frozen ref" : "", control_checks);
  return 0;
}
