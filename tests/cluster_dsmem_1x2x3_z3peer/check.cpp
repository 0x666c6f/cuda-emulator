// SPDX-License-Identifier: Apache-2.0
// Standalone CPU reference & emulator replay for portable depth-three 1x2x3 DSMEM boundary
// peer-rank reads and writes (distinct from 1x3x2 and 3x1x2), with a wrong-rank control.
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
constexpr uint32_t kRanks = 6u;
constexpr uint32_t kSmemBytes = 256u;
constexpr uint32_t kSmemWords = 64u;
constexpr uint32_t kSlotWords = 8u;
constexpr uint32_t kStoreOff = 8u;
constexpr uint32_t kSrcOff = 16u;
constexpr uint32_t kWordsPerBlock = 72u;

alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  return 0xF3000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (w & 0xFFFFu);
}

uint32_t store_word(uint32_t sender_rank, uint32_t i) {
  return 0x9D000000u | ((sender_rank & 0xFu) << 16) | (0x0B00u * (i + 1u)) | (i & 0xFFu);
}

uint32_t src_word(uint32_t owner_rank, uint32_t i) {
  return 0x4E000000u | ((owner_rank & 0xFu) << 16) | (0x0600u * (i + 1u)) | (i & 0xFFu);
}

std::vector<uint32_t> ref_store_1x2x3() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  for (uint32_t rank = 0u; rank < kRanks; ++rank) {
    const uint32_t ry = rank % 2u, rz = rank / 2u;
    const uint32_t peer = (ry ^ 1u) + 2u * ((rz + 1u) % 3u);
    const uint32_t sender = (ry ^ 1u) + 2u * ((rz + 2u) % 3u);
    uint32_t* const dst = out.data() + rank * kWordsPerBlock;
    dst[0] = rank;
    dst[1] = ry;
    dst[2] = rz;
    dst[3] = peer;
    dst[4] = peer;
    dst[5] = 1u;
    dst[6] = 0u;
    dst[7] = 1u;
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      if (w >= kStoreOff && w < kStoreOff + kSlotWords) dst[8u + w] = store_word(sender, w - kStoreOff);
      else if (w >= kSrcOff && w < kSrcOff + kSlotWords) dst[8u + w] = src_word(rank, w - kSrcOff);
      else dst[8u + w] = guard_word(0u, rank, w);
    }
    // Last valid byte (byte 255 = high byte of smem[63]) written by sender.
    dst[8u + 63u] = (dst[8u + 63u] & 0x00FFFFFFu) | (uint32_t(0xA0u + sender) << 24);
  }
  return out;
}

std::vector<uint32_t> ref_load_1x2x3() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  for (uint32_t rank = 0u; rank < kRanks; ++rank) {
    const uint32_t ry = rank % 2u, rz = rank / 2u;
    const uint32_t load_peer = ry + 2u * ((rz + 2u) % 3u);
    uint32_t* const dst = out.data() + rank * kWordsPerBlock;
    dst[0] = rank;
    dst[1] = ry;
    dst[2] = rz;
    dst[3] = load_peer;
    dst[4] = load_peer;
    dst[5] = 1u;
    dst[6] = 0u;
    dst[7] = 1u;
    for (uint32_t i = 0u; i < kSlotWords; ++i) dst[8u + i] = src_word(load_peer, i);
    uint32_t pos = 16u;
    for (uint32_t w = 0u; w < kSmemWords; ++w) {
      if (w >= kSrcOff && w < kSrcOff + kSlotWords) continue;
      dst[pos++] = guard_word(1u, rank, w);
    }
  }
  return out;
}

std::vector<uint32_t> emu_store_1x2x3(bool wrong_rank) {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(1u, 2u, 3u), dim3(32u, 1u, 1u), dim3(1u, 2u, 3u), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    const dim3 rel = __clusterRelativeBlockIdx();
    const uint32_t want_peer = (rel.y ^ 1u) + 2u * ((rel.z + 1u) % 3u);
    // Wrong-rank control shifts z by +2 instead of +1 across all 3 z planes.
    const uint32_t target_peer = wrong_rank ? ((rel.y ^ 1u) + 2u * ((rel.z + 2u) % 3u)) : want_peer;

    if (threadIdx.x == 0u) {
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        smem[w] = (w >= kSrcOff && w < kSrcOff + kSlotWords) ? src_word(rank, w - kSrcOff) : guard_word(0u, rank, w);
      }
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    uint32_t id[8] = {};
    if (threadIdx.x == 0u) {
      uint32_t* const peer_base = static_cast<uint32_t*>(__cluster_map_shared_rank(smem, target_peer));
      uint8_t* const peer_last = static_cast<uint8_t*>(
          __cluster_map_shared_rank(reinterpret_cast<uint8_t*>(smem) + (kSmemBytes - 1u), target_peer));
      id[0] = rank;
      id[1] = rel.y;
      id[2] = rel.z;
      id[3] = want_peer;
      id[4] = __cluster_query_shared_rank(peer_last);
      id[5] = __isClusterShared(peer_last);
      id[6] = __isCtaShared(peer_last);
      id[7] = (__cluster_map_shared_rank(peer_last, rank) == (reinterpret_cast<uint8_t*>(smem) + (kSmemBytes - 1u))) ? 1u : 0u;
      for (uint32_t i = 0u; i < kSlotWords; ++i) peer_base[kStoreOff + i] = store_word(rank, i);
      *peer_last = static_cast<uint8_t>(0xA0u + rank);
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

std::vector<uint32_t> emu_load_1x2x3() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(1u, 2u, 3u), dim3(32u, 1u, 1u), dim3(1u, 2u, 3u), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    const dim3 rel = __clusterRelativeBlockIdx();
    const uint32_t load_peer = rel.y + 2u * ((rel.z + 2u) % 3u);

    if (threadIdx.x == 0u) {
      for (uint32_t w = 0u; w < kSmemWords; ++w) {
        smem[w] = (w >= kSrcOff && w < kSrcOff + kSlotWords) ? src_word(rank, w - kSrcOff) : guard_word(1u, rank, w);
      }
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    if (threadIdx.x == 0u) {
      uint32_t* const peer_src = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kSrcOff, load_peer));
      uint32_t* const dst = out.data() + rank * kWordsPerBlock;
      dst[0] = rank;
      dst[1] = rel.y;
      dst[2] = rel.z;
      dst[3] = load_peer;
      dst[4] = __cluster_query_shared_rank(peer_src);
      dst[5] = __isClusterShared(peer_src);
      dst[6] = __isCtaShared(peer_src);
      dst[7] = (__cluster_map_shared_rank(peer_src, rank) == (smem + kSrcOff)) ? 1u : 0u;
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

struct ParsedCase {
  std::string name;
  std::vector<uint32_t> words;
};

std::vector<ParsedCase> load_cases(const char* path) {
  std::ifstream in(path);
  if (!in) {
    std::fprintf(stderr, "cannot open %s\n", path);
    std::exit(1);
  }
  std::vector<ParsedCase> out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ss(line);
    std::string tag, name, ctok;
    if (!(ss >> tag >> name >> ctok) || tag != "case") {
      std::fprintf(stderr, "bad line in %s: %s\n", path, line.c_str());
      std::exit(1);
    }
    ParsedCase c;
    c.name = name;
    const size_t count = size_t(std::stoull(ctok.substr(6)));
    uint32_t w = 0u;
    while (ss >> std::hex >> w) c.words.push_back(w);
    if (c.words.size() != count) {
      std::fprintf(stderr, "word count mismatch for %s: got %zu want %zu\n", name.c_str(), c.words.size(), count);
      std::exit(1);
    }
    out.push_back(std::move(c));
  }
  return out;
}

size_t diff_words(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  if (a.size() != b.size()) return a.size() + b.size();
  size_t d = 0u;
  for (size_t i = 0u; i < a.size(); ++i)
    if (a[i] != b[i]) ++d;
  return d;
}
}  // namespace

int main(int argc, char** argv) {
  region();
  if (argc == 2 && std::string(argv[1]) == "--dump-ref") {
    const auto print_case = [](const char* name, const std::vector<uint32_t>& w) {
      std::printf("case %s count=%zu", name, w.size());
      for (uint32_t v : w) std::printf(" %08x", v);
      std::printf("\n");
    };
    print_case("z3peer_store_1x2x3", ref_store_1x2x3());
    print_case("z3peer_load_1x2x3", ref_load_1x2x3());
    return 0;
  }
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <frozen_ref.txt | --dump-ref>\n", argv[0]);
    return 2;
  }

  const std::vector<ParsedCase> frozen = load_cases(argv[1]);
  if (frozen.size() != 2u) {
    std::fprintf(stderr, "expected 2 cases, got %zu\n", frozen.size());
    return 1;
  }

  const std::vector<std::vector<uint32_t>> refs = {ref_store_1x2x3(), ref_load_1x2x3()};
  const char* const names[2] = {"z3peer_store_1x2x3", "z3peer_load_1x2x3"};
  for (size_t i = 0u; i < 2u; ++i) {
    if (frozen[i].name != names[i] || diff_words(frozen[i].words, refs[i]) != 0u) {
      std::fprintf(stderr, "frozen reference mismatch on case %s\n", names[i]);
      return 1;
    }
  }

  struct Schedule {
    const char* block_order;
    const char* warp_order;
  };
  const Schedule schedules[] = {
      {"ascending", "legacy"},
      {"descending", "ascending"},
      {"seeded:7", "descending"},
      {"seeded:11", "interleaved:6"},
  };
  size_t total_launches = 0u, total_words = 0u;
  for (const Schedule& s : schedules) {
    setenv("CUDA_EMU_BLOCK_ORDER", s.block_order, 1);
    setenv("CUDA_EMU_WARP_ORDER", s.warp_order, 1);
    const std::vector<std::vector<uint32_t>> got = {emu_store_1x2x3(false), emu_load_1x2x3()};
    for (size_t i = 0u; i < 2u; ++i) {
      const size_t d = diff_words(got[i], frozen[i].words);
      if (d != 0u) {
        std::fprintf(stderr, "FAIL %s (%s/%s): %zu word mismatches\n", names[i], s.block_order, s.warp_order, d);
        return 1;
      }
      ++total_launches;
      total_words += got[i].size();
    }
  }

  // Wrong-rank control: shifting z by +2 instead of +1 corrupts query_rank, 8 stored words, and last-byte smem[63]
  // on all 6 blocks (6 * 10 = 60 words).
  setenv("CUDA_EMU_BLOCK_ORDER", "ascending", 1);
  setenv("CUDA_EMU_WARP_ORDER", "legacy", 1);
  const size_t wrong_diffs = diff_words(emu_store_1x2x3(true), frozen[0].words);
  if (wrong_diffs != 60u) {
    std::fprintf(stderr, "FAIL wrong-rank control: got %zu word diffs, expected 60\n", wrong_diffs);
    return 1;
  }

  std::printf("OK: %zu launches (%zu words) match frozen 1x2x3 depth-three boundary reference (CPU-only); wrong-rank control caught %zu words\n",
              total_launches, total_words, wrong_diffs);
  return 0;
}
