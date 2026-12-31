// SPDX-License-Identifier: Apache-2.0
// Standalone CPU-first relocated acceptance fixture for portable 2x2x2 (SIZE=8) DSMEM aligned
// 64-bit (uint64_t) peer stores and loads at the last full 64-bit word (bytes 248..255 in 256 B
// dynamic shared memory) and first 64-bit word (bytes 0..7), with untouched neighboring guards
// (bytes 8..15 and 240..247) and a half-width (32-bit store at offset 248 leaving bytes 252..255
// stale) control across all 4 schedules.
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
constexpr uint32_t kSlotQwords = 4u;
constexpr uint32_t kStoreQwordOff = 4u;   // smem64[4..7]  = smem[8..15]
constexpr uint32_t kSrcQwordOff = 8u;     // smem64[8..11] = smem[16..23]
constexpr uint32_t kFirstQwordIdx = 0u;   // bytes 0..7   (smem[0..1])
constexpr uint32_t kLastQwordIdx = 31u;   // bytes 248..255 (smem[62..63], last full 64-bit word)
constexpr uint32_t kWordsPerBlock = 72u;

alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  return 0xE7000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (w & 0xFFFFu);
}

uint64_t first_q64(uint32_t case_id, uint32_t rank) {
  const uint32_t lo = 0x31000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | 0x0011u;
  const uint32_t hi = 0x32000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | 0x0022u;
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

uint64_t init_last_q64(uint32_t case_id, uint32_t rank) {
  const uint32_t lo = 0x41000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | 0x003Eu;
  const uint32_t hi = 0x42000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | 0x003Fu;
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

uint64_t peer_last_q64(uint32_t sender_rank) {
  const uint32_t lo = 0x6A000000u | ((sender_rank & 0xFu) << 16) | 0x1357u;
  const uint32_t hi = 0x6B000000u | ((sender_rank & 0xFu) << 16) | 0x2468u;
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

uint64_t src_q64(uint32_t case_id, uint32_t owner_rank, uint32_t i) {
  const uint32_t lo = 0x51000000u | ((case_id & 0xFu) << 20) | ((owner_rank & 0xFu) << 16) | (0x0C00u * (i + 1u)) | i;
  const uint32_t hi = 0x52000000u | ((case_id & 0xFu) << 20) | ((owner_rank & 0xFu) << 16) | (0x0E00u * (i + 1u)) | (i + 0x80u);
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

uint64_t store_q64(uint32_t sender_rank, uint32_t i) {
  const uint32_t lo = 0x71000000u | ((sender_rank & 0xFu) << 16) | (0x0A00u * (i + 1u)) | i;
  const uint32_t hi = 0x72000000u | ((sender_rank & 0xFu) << 16) | (0x0B00u * (i + 1u)) | (i + 0x40u);
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

uint32_t lo32(uint64_t v) { return static_cast<uint32_t>(v & 0xFFFFFFFFu); }
uint32_t hi32(uint64_t v) { return static_cast<uint32_t>(v >> 32); }

std::vector<uint32_t> ref_packed64_boundary_store_2x2x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  for (uint32_t rz = 0u; rz < kDimZ; ++rz) {
    for (uint32_t ry = 0u; ry < kDimY; ++ry) {
      for (uint32_t rx = 0u; rx < kDimX; ++rx) {
        const uint32_t rank = rx + kDimX * (ry + kDimY * rz);
        const uint32_t peer = (rank + 1u) & 7u;
        const uint32_t sender = (rank + 7u) & 7u;
        const uint64_t peer_q0 = first_q64(0u, peer);
        const uint64_t self_q0 = first_q64(0u, rank);
        const uint64_t recv_q31 = peer_last_q64(sender);
        uint32_t* const dst = out.data() + rank * kWordsPerBlock;
        dst[0] = rank;
        dst[1] = rx | (ry << 4) | (rz << 8);
        dst[2] = peer;
        dst[3] = peer;
        dst[4] = 1u;
        dst[5] = 1u;
        dst[6] = lo32(peer_q0);
        dst[7] = hi32(peer_q0);
        for (uint32_t w = 0u; w < kSmemWords; ++w) {
          if (w == 0u) dst[8u + w] = lo32(self_q0);
          else if (w == 1u) dst[8u + w] = hi32(self_q0);
          else if (w >= kStoreQwordOff * 2u && w < (kStoreQwordOff + kSlotQwords) * 2u) {
            const uint32_t q = (w - kStoreQwordOff * 2u) / 2u;
            const uint64_t v = store_q64(sender, q);
            dst[8u + w] = ((w & 1u) == 0u) ? lo32(v) : hi32(v);
          } else if (w >= kSrcQwordOff * 2u && w < (kSrcQwordOff + kSlotQwords) * 2u) {
            const uint32_t q = (w - kSrcQwordOff * 2u) / 2u;
            const uint64_t v = src_q64(0u, rank, q);
            dst[8u + w] = ((w & 1u) == 0u) ? lo32(v) : hi32(v);
          } else if (w == 62u) dst[8u + w] = lo32(recv_q31);
          else if (w == 63u) dst[8u + w] = hi32(recv_q31);
          else dst[8u + w] = guard_word(0u, rank, w);
        }
      }
    }
  }
  return out;
}

std::vector<uint32_t> ref_packed64_boundary_load_2x2x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  for (uint32_t rz = 0u; rz < kDimZ; ++rz) {
    for (uint32_t ry = 0u; ry < kDimY; ++ry) {
      for (uint32_t rx = 0u; rx < kDimX; ++rx) {
        const uint32_t rank = rx + kDimX * (ry + kDimY * rz);
        const uint32_t peer = (rank + 7u) & 7u;
        const uint64_t peer_q31 = init_last_q64(1u, peer);
        const uint64_t self_q0 = first_q64(1u, rank);
        const uint64_t self_q31 = init_last_q64(1u, rank);
        uint32_t* const dst = out.data() + rank * kWordsPerBlock;
        dst[0] = rank;
        dst[1] = rx | (ry << 4) | (rz << 8);
        dst[2] = peer;
        dst[3] = peer;
        dst[4] = 1u;
        dst[5] = 1u;
        dst[6] = lo32(peer_q31);
        dst[7] = hi32(peer_q31);
        for (uint32_t q = 0u; q < kSlotQwords; ++q) {
          const uint64_t v = src_q64(1u, peer, q);
          dst[8u + 2u * q] = lo32(v);
          dst[8u + 2u * q + 1u] = hi32(v);
        }
        uint32_t pos = 16u;
        for (uint32_t w = 0u; w < kSmemWords; ++w) {
          if (w >= kSrcQwordOff * 2u && w < (kSrcQwordOff + kSlotQwords) * 2u) continue;
          if (w == 0u) dst[pos++] = lo32(self_q0);
          else if (w == 1u) dst[pos++] = hi32(self_q0);
          else if (w == 62u) dst[pos++] = lo32(self_q31);
          else if (w == 63u) dst[pos++] = hi32(self_q31);
          else dst[pos++] = guard_word(1u, rank, w);
        }
      }
    }
  }
  return out;
}

std::vector<uint32_t> emu_packed64_boundary_store_2x2x2(bool half_width) {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(kDimX, kDimY, kDimZ), dim3(32u, 1u, 1u), dim3(kDimX, kDimY, kDimZ), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    const dim3 rel = __clusterRelativeBlockIdx();
    const uint32_t peer = (rank + 1u) & 7u;

    if (threadIdx.x == 0u) {
      uint64_t* const smem64 = reinterpret_cast<uint64_t*>(smem);
      for (uint32_t w = 0u; w < kSmemWords; ++w) smem[w] = guard_word(0u, rank, w);
      smem64[kFirstQwordIdx] = first_q64(0u, rank);
      for (uint32_t q = 0u; q < kSlotQwords; ++q) smem64[kSrcQwordOff + q] = src_q64(0u, rank, q);
      smem64[kLastQwordIdx] = init_last_q64(0u, rank);
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    uint32_t id[8] = {};
    if (threadIdx.x == 0u) {
      uint64_t* const smem64 = reinterpret_cast<uint64_t*>(smem);
      uint64_t* const self_q0 = smem64 + kFirstQwordIdx;
      uint64_t* const self_q31 = smem64 + kLastQwordIdx;
      uint64_t* const peer_q0 = static_cast<uint64_t*>(__cluster_map_shared_rank(self_q0, peer));
      uint64_t* const peer_q31 = static_cast<uint64_t*>(__cluster_map_shared_rank(self_q31, peer));
      uint64_t* const peer_slot64 = static_cast<uint64_t*>(__cluster_map_shared_rank(smem64 + kStoreQwordOff, peer));
      const uint64_t q0_val = *peer_q0;
      id[0] = rank;
      id[1] = rel.x | (rel.y << 4) | (rel.z << 8);
      id[2] = peer;
      id[3] = __cluster_query_shared_rank(peer_q31);
      id[4] = (__isClusterShared(peer_q0) && !__isCtaShared(peer_q0) &&
               __isClusterShared(peer_q31) && !__isCtaShared(peer_q31)) ? 1u : 0u;
      id[5] = (__cluster_map_shared_rank(peer_q0, rank) == self_q0 &&
               __cluster_map_shared_rank(peer_q31, rank) == self_q31) ? 1u : 0u;
      id[6] = lo32(q0_val);
      id[7] = hi32(q0_val);
      for (uint32_t q = 0u; q < kSlotQwords; ++q) peer_slot64[q] = store_q64(rank, q);
      const uint64_t last_val = peer_last_q64(rank);
      if (half_width) {
        // Half-width negative control: 32-bit store at byte 248 leaves upper 32 bits (bytes 252..255) stale.
        *reinterpret_cast<uint32_t*>(peer_q31) = lo32(last_val);
      } else {
        *peer_q31 = last_val;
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

std::vector<uint32_t> emu_packed64_boundary_load_2x2x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(kDimX, kDimY, kDimZ), dim3(32u, 1u, 1u), dim3(kDimX, kDimY, kDimZ), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    const dim3 rel = __clusterRelativeBlockIdx();
    const uint32_t peer = (rank + 7u) & 7u;

    if (threadIdx.x == 0u) {
      uint64_t* const smem64 = reinterpret_cast<uint64_t*>(smem);
      for (uint32_t w = 0u; w < kSmemWords; ++w) smem[w] = guard_word(1u, rank, w);
      smem64[kFirstQwordIdx] = first_q64(1u, rank);
      for (uint32_t q = 0u; q < kSlotQwords; ++q) smem64[kSrcQwordOff + q] = src_q64(1u, rank, q);
      smem64[kLastQwordIdx] = init_last_q64(1u, rank);
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    if (threadIdx.x == 0u) {
      uint64_t* const smem64 = reinterpret_cast<uint64_t*>(smem);
      uint64_t* const self_q0 = smem64 + kFirstQwordIdx;
      uint64_t* const self_q31 = smem64 + kLastQwordIdx;
      uint64_t* const peer_q0 = static_cast<uint64_t*>(__cluster_map_shared_rank(self_q0, peer));
      uint64_t* const peer_q31 = static_cast<uint64_t*>(__cluster_map_shared_rank(self_q31, peer));
      uint64_t* const peer_src64 = static_cast<uint64_t*>(__cluster_map_shared_rank(smem64 + kSrcQwordOff, peer));
      const uint64_t q31_val = *peer_q31;
      uint32_t* const dst = out.data() + rank * kWordsPerBlock;
      dst[0] = rank;
      dst[1] = rel.x | (rel.y << 4) | (rel.z << 8);
      dst[2] = peer;
      dst[3] = __cluster_query_shared_rank(peer_q31);
      dst[4] = (__isClusterShared(peer_q0) && !__isCtaShared(peer_q0) &&
                __isClusterShared(peer_q31) && !__isCtaShared(peer_q31)) ? 1u : 0u;
      dst[5] = (__cluster_map_shared_rank(peer_q0, rank) == self_q0 &&
                __cluster_map_shared_rank(peer_q31, rank) == self_q31) ? 1u : 0u;
      dst[6] = lo32(q31_val);
      dst[7] = hi32(q31_val);
      for (uint32_t q = 0u; q < kSlotQwords; ++q) {
        const uint64_t v = peer_src64[q];
        dst[8u + 2u * q] = lo32(v);
        dst[8u + 2u * q + 1u] = hi32(v);
      }
      uint32_t pos = 16u;
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        if (w >= kSrcQwordOff * 2u && w < (kSrcQwordOff + kSlotQwords) * 2u) continue;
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
    std::fprintf(stderr, "cluster_dsmem_packed64_2x2x2: cannot open %s\n", path);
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
      std::fprintf(stderr, "cluster_dsmem_packed64_2x2x2: case %s truncated (%zu/%zu)\n",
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
  const auto r_store = ref_packed64_boundary_store_2x2x2();
  const auto r_load = ref_packed64_boundary_load_2x2x2();

  if (argc >= 2 && std::string(argv[1]) == "--dump-ref") {
    dump_case("packed64_boundary_store_2x2x2", r_store);
    dump_case("packed64_boundary_load_2x2x2", r_load);
    return 0;
  }

  std::vector<CaseRecord> frozen;
  const bool have_file = (argc >= 2);
  if (have_file && !load_ref(argv[1], frozen)) return 1;

  auto check_against_file = [&](const char* name, const std::vector<uint32_t>& got) -> bool {
    if (!have_file) return true;
    const auto* exp = find_case(frozen, name);
    if (!exp) {
      std::fprintf(stderr, "cluster_dsmem_packed64_2x2x2: missing case %s in %s\n", name, argv[1]);
      return false;
    }
    const size_t d = diff_words(got, *exp);
    if (d != 0u) {
      std::fprintf(stderr, "cluster_dsmem_packed64_2x2x2: %s mismatched %zu words vs %s\n", name, d, argv[1]);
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
    const auto got_store = emu_packed64_boundary_store_2x2x2(/*half_width=*/false);
    const auto got_load = emu_packed64_boundary_load_2x2x2();
    launches += 2;

    if (diff_words(got_store, r_store) != 0u || !check_against_file("packed64_boundary_store_2x2x2", got_store)) {
      std::fprintf(stderr, "cluster_dsmem_packed64_2x2x2: packed64_boundary_store_2x2x2 failed under %s/%s\n",
                   s.blocks, s.warps);
      return 1;
    }
    if (diff_words(got_load, r_load) != 0u || !check_against_file("packed64_boundary_load_2x2x2", got_load)) {
      std::fprintf(stderr, "cluster_dsmem_packed64_2x2x2: packed64_boundary_load_2x2x2 failed under %s/%s\n",
                   s.blocks, s.warps);
      return 1;
    }

    // Half-width negative control across every schedule: 32-bit store at byte 248 leaves
    // upper 32 bits (bytes 252..255) of last 64-bit word stale on all 8 ranks = 8 diffs.
    const auto bad = emu_packed64_boundary_store_2x2x2(/*half_width=*/true);
    const size_t bad_diffs = diff_words(bad, r_store);
    if (bad_diffs != 8u) {
      std::fprintf(stderr, "cluster_dsmem_packed64_2x2x2: half-width control under %s/%s expected 8 diffs, got %zu\n",
                   s.blocks, s.warps, bad_diffs);
      return 1;
    }
    ++control_checks;
  }

  std::printf(
      "cluster_dsmem_packed64_2x2x2: %d launches (1152 words/schedule, 4 schedules) exact vs CPU ref%s; "
      "half-width control detected across all %d schedules (8 diffs each)\n",
      launches, have_file ? " and frozen ref" : "", control_checks);
  return 0;
}
