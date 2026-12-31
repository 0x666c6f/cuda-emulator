// SPDX-License-Identifier: Apache-2.0
// Standalone CPU-first relocated acceptance fixture for portable 2x2x2 (SIZE=8) DSMEM two-epoch
// peer exchange reusing the same shared slot (smem[8..15] + byte 255 in 256 B dynamic shared memory)
// with cluster synchronization (__cluster_barrier_arrive/__cluster_barrier_wait) between epochs,
// distinct per-epoch sentinels, unchanged guards, and a stale-epoch negative control across all 4 schedules.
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
constexpr uint32_t kSlotOff = 8u;  // reused across Epoch 0 and Epoch 1
constexpr uint32_t kFirstByteOff = 0u;
constexpr uint32_t kLastByteOff = kSmemBytes - 1u;  // byte 255, reused across Epoch 0 and Epoch 1
constexpr uint32_t kWordsPerBlock = 72u;

alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  return 0xE2000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (w & 0xFFFFu);
}

uint32_t epoch_word(uint32_t epoch, uint32_t owner_rank, uint32_t i) {
  const uint32_t prefix = (epoch == 0u) ? 0x71000000u : 0x72000000u;
  return prefix | ((owner_rank & 0xFu) << 16) | (0x0B00u * (i + 1u)) | (i & 0xFFu);
}

uint32_t first_byte_val(uint32_t case_id, uint32_t rank) {
  return (0x43u + 29u * case_id + 17u * rank) & 0xFFu;
}

uint32_t init_last_byte_val(uint32_t case_id, uint32_t rank) {
  return (0xCFu + 23u * case_id + 19u * rank) & 0xFFu;
}

uint32_t epoch_last_tag(uint32_t epoch, uint32_t sender_rank) {
  return (epoch == 0u) ? ((0xA1u + 13u * sender_rank) & 0xFFu)
                       : ((0x53u + 17u * sender_rank) & 0xFFu);
}

uint32_t first_guard_word(uint32_t case_id, uint32_t rank) {
  return (guard_word(case_id, rank, 0u) & 0xFFFFFF00u) | first_byte_val(case_id, rank);
}

uint32_t last_guard_word_with_tag(uint32_t case_id, uint32_t rank, uint32_t tag) {
  return (guard_word(case_id, rank, kSmemWords - 1u) & 0x00FFFFFFu) | ((tag & 0xFFu) << 24);
}

std::vector<uint32_t> ref_two_epoch_store_reuse_2x2x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  for (uint32_t rz = 0u; rz < kDimZ; ++rz) {
    for (uint32_t ry = 0u; ry < kDimY; ++ry) {
      for (uint32_t rx = 0u; rx < kDimX; ++rx) {
        const uint32_t rank = rx + kDimX * (ry + kDimY * rz);
        const uint32_t p0 = rank ^ 1u;  // Epoch 0 X-peer (involution)
        const uint32_t p1 = rank ^ 4u;  // Epoch 1 Z-peer (involution)
        uint32_t* const dst = out.data() + rank * kWordsPerBlock;
        dst[0] = rank;
        dst[1] = rx | (ry << 4) | (rz << 8);
        dst[2] = p0;
        dst[3] = p1;
        dst[4] = epoch_word(0u, p0, 0u);
        dst[5] = epoch_word(0u, p0, kSlotWords - 1u);
        dst[6] = epoch_last_tag(0u, p0);
        dst[7] = first_byte_val(0u, p1) | (epoch_last_tag(1u, p1) << 8);
        for (uint32_t w = 0u; w < kSmemWords; ++w) {
          if (w == 0u) dst[8u + w] = first_guard_word(0u, rank);
          else if (w >= kSlotOff && w < kSlotOff + kSlotWords) dst[8u + w] = epoch_word(1u, p1, w - kSlotOff);
          else if (w == kSmemWords - 1u) dst[8u + w] = last_guard_word_with_tag(0u, rank, epoch_last_tag(1u, p1));
          else dst[8u + w] = guard_word(0u, rank, w);
        }
      }
    }
  }
  return out;
}

std::vector<uint32_t> ref_two_epoch_load_reuse_2x2x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  for (uint32_t rz = 0u; rz < kDimZ; ++rz) {
    for (uint32_t ry = 0u; ry < kDimY; ++ry) {
      for (uint32_t rx = 0u; rx < kDimX; ++rx) {
        const uint32_t rank = rx + kDimX * (ry + kDimY * rz);
        const uint32_t p0 = rank ^ 1u;  // Epoch 0 X-peer
        const uint32_t p1 = rank ^ 4u;  // Epoch 1 Z-peer
        uint32_t* const dst = out.data() + rank * kWordsPerBlock;
        dst[0] = rank;
        dst[1] = rx | (ry << 4) | (rz << 8);
        dst[2] = p0;
        dst[3] = p1;
        dst[4] = epoch_word(0u, p0, 0u);
        dst[5] = epoch_word(0u, p0, kSlotWords - 1u);
        dst[6] = epoch_last_tag(0u, p0);
        dst[7] = first_byte_val(1u, p1) | (epoch_last_tag(1u, p1) << 8);
        for (uint32_t i = 0u; i < kSlotWords; ++i) dst[8u + i] = epoch_word(1u, p1, i);
        uint32_t pos = 16u;
        for (uint32_t w = 0u; w < kSmemWords; ++w) {
          if (w >= kSlotOff && w < kSlotOff + kSlotWords) continue;
          if (w == 0u) dst[pos++] = first_guard_word(1u, rank);
          else if (w == kSmemWords - 1u) dst[pos++] = last_guard_word_with_tag(1u, rank, epoch_last_tag(1u, rank));
          else dst[pos++] = guard_word(1u, rank, w);
        }
      }
    }
  }
  return out;
}

std::vector<uint32_t> emu_two_epoch_store_reuse_2x2x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(kDimX, kDimY, kDimZ), dim3(32u, 1u, 1u), dim3(kDimX, kDimY, kDimZ), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    const dim3 rel = __clusterRelativeBlockIdx();
    const uint32_t p0 = rank ^ 1u;
    const uint32_t p1 = rank ^ 4u;

    if (threadIdx.x == 0u) {
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        if (w == 0u) smem[w] = first_guard_word(0u, rank);
        else if (w == kSmemWords - 1u) smem[w] = last_guard_word_with_tag(0u, rank, init_last_byte_val(0u, rank));
        else smem[w] = guard_word(0u, rank, w);
      }
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    // Epoch 0: write Epoch-0 sentinels into X-peer's smem[8..15] and byte 255.
    if (threadIdx.x == 0u) {
      uint8_t* const self_last = reinterpret_cast<uint8_t*>(smem) + kLastByteOff;
      uint32_t* const peer0_slot = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kSlotOff, p0));
      uint8_t* const peer0_last = static_cast<uint8_t*>(__cluster_map_shared_rank(self_last, p0));
      for (uint32_t i = 0u; i < kSlotWords; ++i) peer0_slot[i] = epoch_word(0u, rank, i);
      *peer0_last = static_cast<uint8_t>(epoch_last_tag(0u, rank));
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    // Snapshot Epoch-0 received sentinels before reusing the same slot in Epoch 1.
    uint32_t e0_first = 0u, e0_last_w = 0u, e0_tag = 0u;
    if (threadIdx.x == 0u) {
      const uint8_t* const self_last = reinterpret_cast<const uint8_t*>(smem) + kLastByteOff;
      e0_first = smem[kSlotOff];
      e0_last_w = smem[kSlotOff + kSlotWords - 1u];
      e0_tag = uint32_t(*self_last);
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    // Epoch 1: overwrite Z-peer's SAME slot smem[8..15] and byte 255 with Epoch-1 sentinels.
    uint32_t p1_first_byte = 0u;
    if (threadIdx.x == 0u) {
      uint8_t* const self_first = reinterpret_cast<uint8_t*>(smem) + kFirstByteOff;
      uint8_t* const self_last = reinterpret_cast<uint8_t*>(smem) + kLastByteOff;
      uint8_t* const peer1_first = static_cast<uint8_t*>(__cluster_map_shared_rank(self_first, p1));
      uint32_t* const peer1_slot = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kSlotOff, p1));
      uint8_t* const peer1_last = static_cast<uint8_t*>(__cluster_map_shared_rank(self_last, p1));
      p1_first_byte = uint32_t(*peer1_first);
      for (uint32_t i = 0u; i < kSlotWords; ++i) peer1_slot[i] = epoch_word(1u, rank, i);
      *peer1_last = static_cast<uint8_t>(epoch_last_tag(1u, rank));
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    if (threadIdx.x == 0u) {
      const uint8_t* const self_last = reinterpret_cast<const uint8_t*>(smem) + kLastByteOff;
      uint32_t* const dst = out.data() + rank * kWordsPerBlock;
      dst[0] = rank;
      dst[1] = rel.x | (rel.y << 4) | (rel.z << 8);
      dst[2] = p0;
      dst[3] = p1;
      dst[4] = e0_first;
      dst[5] = e0_last_w;
      dst[6] = e0_tag;
      dst[7] = p1_first_byte | (uint32_t(*self_last) << 8);
      for (uint32_t w = 0u; w < kSmemWords; ++w) dst[8u + w] = smem[w];
    }
  });
  return out;
}

std::vector<uint32_t> emu_two_epoch_load_reuse_2x2x2(bool stale_epoch) {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(kDimX, kDimY, kDimZ), dim3(32u, 1u, 1u), dim3(kDimX, kDimY, kDimZ), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    const dim3 rel = __clusterRelativeBlockIdx();
    const uint32_t p0 = rank ^ 1u;
    const uint32_t p1 = rank ^ 4u;

    // Epoch 0 local slot population.
    if (threadIdx.x == 0u) {
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        if (w == 0u) smem[w] = first_guard_word(1u, rank);
        else if (w >= kSlotOff && w < kSlotOff + kSlotWords) smem[w] = epoch_word(0u, rank, w - kSlotOff);
        else if (w == kSmemWords - 1u) smem[w] = last_guard_word_with_tag(1u, rank, epoch_last_tag(0u, rank));
        else smem[w] = guard_word(1u, rank, w);
      }
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    // Epoch 0: load Epoch-0 sentinels from X-peer p0.
    uint32_t e0_first = 0u, e0_last_w = 0u, e0_tag = 0u;
    if (threadIdx.x == 0u) {
      uint8_t* const self_last = reinterpret_cast<uint8_t*>(smem) + kLastByteOff;
      uint32_t* const peer0_slot = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kSlotOff, p0));
      uint8_t* const peer0_last = static_cast<uint8_t*>(__cluster_map_shared_rank(self_last, p0));
      e0_first = peer0_slot[0];
      e0_last_w = peer0_slot[kSlotWords - 1u];
      e0_tag = uint32_t(*peer0_last);
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    // Epoch 1: overwrite SAME local slot smem[8..15] and byte 255 in place (unless stale_epoch control).
    if (threadIdx.x == 0u && !stale_epoch) {
      uint8_t* const self_last = reinterpret_cast<uint8_t*>(smem) + kLastByteOff;
      for (uint32_t i = 0u; i < kSlotWords; ++i) smem[kSlotOff + i] = epoch_word(1u, rank, i);
      *self_last = static_cast<uint8_t>(epoch_last_tag(1u, rank));
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    // Epoch 1: load Epoch-1 sentinels from Z-peer p1 and dump all 56 untouched guard words.
    if (threadIdx.x == 0u) {
      uint8_t* const self_first = reinterpret_cast<uint8_t*>(smem) + kFirstByteOff;
      uint8_t* const self_last = reinterpret_cast<uint8_t*>(smem) + kLastByteOff;
      uint8_t* const peer1_first = static_cast<uint8_t*>(__cluster_map_shared_rank(self_first, p1));
      uint8_t* const peer1_last = static_cast<uint8_t*>(__cluster_map_shared_rank(self_last, p1));
      uint32_t* const peer1_slot = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kSlotOff, p1));
      uint32_t* const dst = out.data() + rank * kWordsPerBlock;
      dst[0] = rank;
      dst[1] = rel.x | (rel.y << 4) | (rel.z << 8);
      dst[2] = p0;
      dst[3] = p1;
      dst[4] = e0_first;
      dst[5] = e0_last_w;
      dst[6] = e0_tag;
      dst[7] = uint32_t(*peer1_first) | (uint32_t(*peer1_last) << 8);
      for (uint32_t i = 0u; i < kSlotWords; ++i) dst[8u + i] = peer1_slot[i];
      uint32_t pos = 16u;
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        if (w >= kSlotOff && w < kSlotOff + kSlotWords) continue;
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
    std::fprintf(stderr, "cluster_dsmem_two_epoch_2x2x2: cannot open %s\n", path);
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
      std::fprintf(stderr, "cluster_dsmem_two_epoch_2x2x2: case %s truncated (%zu/%zu)\n",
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
  const auto r_store = ref_two_epoch_store_reuse_2x2x2();
  const auto r_load = ref_two_epoch_load_reuse_2x2x2();

  if (argc >= 2 && std::string(argv[1]) == "--dump-ref") {
    dump_case("two_epoch_store_reuse_2x2x2", r_store);
    dump_case("two_epoch_load_reuse_2x2x2", r_load);
    return 0;
  }

  std::vector<CaseRecord> frozen;
  const bool have_file = (argc >= 2);
  if (have_file && !load_ref(argv[1], frozen)) return 1;

  auto check_against_file = [&](const char* name, const std::vector<uint32_t>& got) -> bool {
    if (!have_file) return true;
    const auto* exp = find_case(frozen, name);
    if (!exp) {
      std::fprintf(stderr, "cluster_dsmem_two_epoch_2x2x2: missing case %s in %s\n", name, argv[1]);
      return false;
    }
    const size_t d = diff_words(got, *exp);
    if (d != 0u) {
      std::fprintf(stderr, "cluster_dsmem_two_epoch_2x2x2: %s mismatched %zu words vs %s\n", name, d, argv[1]);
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
    const auto got_store = emu_two_epoch_store_reuse_2x2x2();
    const auto got_load = emu_two_epoch_load_reuse_2x2x2(/*stale_epoch=*/false);
    launches += 2;

    if (diff_words(got_store, r_store) != 0u || !check_against_file("two_epoch_store_reuse_2x2x2", got_store)) {
      std::fprintf(stderr, "cluster_dsmem_two_epoch_2x2x2: two_epoch_store_reuse_2x2x2 failed under %s/%s\n",
                   s.blocks, s.warps);
      return 1;
    }
    if (diff_words(got_load, r_load) != 0u || !check_against_file("two_epoch_load_reuse_2x2x2", got_load)) {
      std::fprintf(stderr, "cluster_dsmem_two_epoch_2x2x2: two_epoch_load_reuse_2x2x2 failed under %s/%s\n",
                   s.blocks, s.warps);
      return 1;
    }

    // Stale-epoch negative control across every schedule: omitting Epoch-1 slot overwrite leaves stale
    // Epoch-0 sentinels in smem[8..15] and byte 255, corrupting 10 words on all 8 ranks = 80 diffs.
    const auto bad = emu_two_epoch_load_reuse_2x2x2(/*stale_epoch=*/true);
    const size_t bad_diffs = diff_words(bad, r_load);
    if (bad_diffs != 80u) {
      std::fprintf(stderr, "cluster_dsmem_two_epoch_2x2x2: stale-epoch control under %s/%s expected 80 diffs, got %zu\n",
                   s.blocks, s.warps, bad_diffs);
      return 1;
    }
    ++control_checks;
  }

  std::printf(
      "cluster_dsmem_two_epoch_2x2x2: %d launches (1152 words/schedule, 4 schedules) exact vs CPU ref%s; "
      "stale-epoch control detected across all %d schedules (80 diffs each)\n",
      launches, have_file ? " and frozen ref" : "", control_checks);
  return 0;
}
