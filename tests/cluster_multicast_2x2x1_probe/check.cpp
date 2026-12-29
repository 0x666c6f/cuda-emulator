// SPDX-License-Identifier: Apache-2.0
// Standalone CPU reference & emulator replay for the portable 2x2x1 multicast boundary probe.
// Matches tests/cluster_multicast_2x2x1_probe/probe.cu bit-for-bit across 4 emulator schedules
// and checks against frozen_ref.txt plus a wrong-mask untouched-peer guard fault control.
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMIC_ADD_U32
#define CUDA_EMU_THREADFENCE
#include "cuda_builtins.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {
constexpr uint32_t kRanks = 4u;
constexpr uint32_t kSmemBytes = 256u;
constexpr uint32_t kSmemWords = 64u;
constexpr uint32_t kFirstDataWord = 4u;
constexpr uint32_t kDumpWords = kSmemWords - kFirstDataWord;  // 60 words/block
constexpr uint32_t kPayloadWords = 8u;
constexpr uint32_t kEncodeWordsPerBlock = 40u;
constexpr uint32_t kDynamicBase = 0x400u;
constexpr uint32_t kBlockStride = 1u << 24;

alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t word_idx) {
  return 0xC3000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (word_idx & 0xFFFFu);
}

uint32_t payload_word(uint32_t case_id, uint32_t i) {
  return 0x4A000000u | ((case_id & 0xFu) << 16) | (0x1100u * (i + 1u)) | (i & 0xFFu);
}

std::vector<uint32_t> ref_encode_2x2x1() {
  std::vector<uint32_t> out(kRanks * kEncodeWordsPerBlock, 0u);
  for (uint32_t rank = 0u; rank < kRanks; ++rank) {
    const uint32_t peer = (rank + 1u) % kRanks;
    const uint32_t src_ranks[5] = {rank, rank, rank, peer, peer};
    const uint32_t byte_offs[5] = {0u, 32u, kSmemBytes - 1u, 0u, kSmemBytes - 1u};
    const uint32_t masks[4] = {1u << rank, 0x5u, 0xAu, 0xFu};
    uint32_t idx = rank * kEncodeWordsPerBlock;
    for (int pi = 0; pi < 5; ++pi) {
      for (int mi = 0; mi < 4; ++mi) {
        out[idx++] = src_ranks[pi] * kBlockStride + kDynamicBase + byte_offs[pi];
        out[idx++] = masks[mi];
      }
    }
  }
  return out;
}

std::vector<uint32_t> ref_delivery_2x2x1(uint32_t case_id, uint32_t dest_mask, uint32_t slot_word_off) {
  std::vector<uint32_t> out(kRanks * kDumpWords, 0u);
  for (uint32_t rank = 0u; rank < kRanks; ++rank) {
    const bool is_dest = ((dest_mask >> rank) & 1u) != 0u;
    for (uint32_t i = 0u; i < kDumpWords; ++i) {
      const uint32_t w = kFirstDataWord + i;
      if (is_dest && w >= slot_word_off && w < slot_word_off + kPayloadWords) {
        out[rank * kDumpWords + i] = payload_word(case_id, w - slot_word_off);
      } else {
        out[rank * kDumpWords + i] = guard_word(case_id, rank, w);
      }
    }
  }
  return out;
}

std::vector<uint32_t> emu_encode_2x2x1() {
  std::vector<uint32_t> out(kRanks * kEncodeWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(2u, 2u, 1u), dim3(32u, 1u, 1u), dim3(2u, 2u, 1u), kSmemBytes, [&] {
    if (threadIdx.x != 0u) return;
    const uint32_t rank = __clusterRelativeBlockRank();
    const uint32_t peer = (rank + 1u) % __clusterSizeInBlocks();
    uint8_t* const base = reinterpret_cast<uint8_t*>(smem);
    const void* ptrs[5] = {
        base + 0u,
        base + 32u,
        base + (kSmemBytes - 1u),
        __cluster_map_shared_rank(base + 0u, peer),
        __cluster_map_shared_rank(base + (kSmemBytes - 1u), peer),
    };
    const uint32_t masks[4] = {1u << rank, 0x5u, 0xAu, 0xFu};
    uint32_t idx = rank * kEncodeWordsPerBlock;
    for (int pi = 0; pi < 5; ++pi) {
      for (int mi = 0; mi < 4; ++mi) {
        const uint2 m = __cluster_map_shared_multicast(ptrs[pi], masks[mi]);
        out[idx++] = m.x;
        out[idx++] = m.y;
      }
    }
  });
  return out;
}

std::vector<uint32_t> emu_delivery_2x2x1(uint32_t case_id, uint32_t sender_rank, uint32_t dest_mask,
                                         uint32_t slot_word_off, uint32_t actual_send_mask) {
  std::vector<uint32_t> out(kRanks * kDumpWords, 0u);
  uint32_t payload[kPayloadWords];
  for (uint32_t i = 0u; i < kPayloadWords; ++i) payload[i] = payload_word(case_id, i);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(2u, 2u, 1u), dim3(32u, 1u, 1u), dim3(2u, 2u, 1u), kSmemBytes, [&] {
    const uint32_t rank = __clusterRelativeBlockRank();
    const bool is_dest = ((dest_mask >> rank) & 1u) != 0u;
    if (threadIdx.x == 0u) {
      for (uint32_t w = kFirstDataWord; w < kSmemWords; ++w) smem[w] = guard_word(case_id, rank, w);
      if (is_dest) smem[0] = kPayloadWords * sizeof(uint32_t);
    }
    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    if (rank == sender_rank && threadIdx.x == 5u) {
      const uint2 a = __cluster_map_shared_multicast(smem + slot_word_off, actual_send_mask);
      const uint2 b = __cluster_map_shared_multicast(smem, dest_mask);
      for (uint32_t r = 0u; r < kRanks; ++r) {
        if (void* const dst = emu::cluster_multicast_target(a, r)) {
          std::memcpy(dst, payload, sizeof payload);
          __threadfence_cluster();
        }
        if (void* const bar = emu::cluster_multicast_target(b, r)) {
          atomicAdd(static_cast<uint32_t*>(bar), uint32_t(-int32_t(sizeof payload)));
        }
      }
    }
    __syncwarp();
    if (is_dest && threadIdx.x == 0u) {
      while (*(volatile uint32_t*)smem) __threadfence_cluster();
      __threadfence_cluster();
    }

    __cluster_barrier_arrive();
    __cluster_barrier_wait();

    if (threadIdx.x == 0u) {
      for (uint32_t i = 0u; i < kDumpWords; ++i) out[rank * kDumpWords + i] = smem[kFirstDataWord + i];
    }
  });
  return out;
}

struct ParsedCase {
  std::string name;
  int launch = -1, sync = -1;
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
    std::string tag, name, ltok, stok, ctok;
    if (!(ss >> tag >> name >> ltok >> stok >> ctok) || tag != "case") {
      std::fprintf(stderr, "bad line in %s: %s\n", path, line.c_str());
      std::exit(1);
    }
    ParsedCase c;
    c.name = name;
    c.launch = std::stoi(ltok.substr(7));
    c.sync = std::stoi(stok.substr(5));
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
      std::printf("case %s launch=0 sync=0 count=%zu", name, w.size());
      for (uint32_t v : w) std::printf(" %08x", v);
      std::printf("\n");
    };
    print_case("encode_2x2x1", ref_encode_2x2x1());
    print_case("sparse_0x5", ref_delivery_2x2x1(0u, 0x5u, 8u));
    print_case("sparse_0xA", ref_delivery_2x2x1(1u, 0xAu, 16u));
    print_case("full_0xF", ref_delivery_2x2x1(2u, 0xFu, 24u));
    return 0;
  }
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <frozen_ref.txt | --dump-ref>\n", argv[0]);
    return 2;
  }

  const std::vector<ParsedCase> frozen = load_cases(argv[1]);
  if (frozen.size() != 4u) {
    std::fprintf(stderr, "expected 4 frozen cases, got %zu\n", frozen.size());
    return 1;
  }

  const std::vector<std::vector<uint32_t>> refs = {
      ref_encode_2x2x1(),
      ref_delivery_2x2x1(0u, 0x5u, 8u),
      ref_delivery_2x2x1(1u, 0xAu, 16u),
      ref_delivery_2x2x1(2u, 0xFu, 24u),
  };
  const char* const names[4] = {"encode_2x2x1", "sparse_0x5", "sparse_0xA", "full_0xF"};
  for (size_t i = 0u; i < 4u; ++i) {
    if (frozen[i].name != names[i] || frozen[i].launch != 0 || frozen[i].sync != 0 ||
        diff_words(frozen[i].words, refs[i]) != 0u) {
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
    const std::vector<std::vector<uint32_t>> got = {
        emu_encode_2x2x1(),
        emu_delivery_2x2x1(0u, 0u, 0x5u, 8u, 0x5u),
        emu_delivery_2x2x1(1u, 2u, 0xAu, 16u, 0xAu),
        emu_delivery_2x2x1(2u, 3u, 0xFu, 24u, 0xFu),
    };
    for (size_t i = 0u; i < 4u; ++i) {
      const size_t d = diff_words(got[i], frozen[i].words);
      if (d != 0u) {
        std::fprintf(stderr, "FAIL %s (%s/%s): %zu word mismatches\n", names[i], s.block_order, s.warp_order, d);
        return 1;
      }
      ++total_launches;
      total_words += got[i].size();
    }
  }

  // Wrong-mask fault control: corrupt sparse_0x5 by setting bit 1 (0x5 -> 0x7), which overwrites
  // rank 1's 8 untouched-peer guard words (32 bytes).
  setenv("CUDA_EMU_BLOCK_ORDER", "ascending", 1);
  setenv("CUDA_EMU_WARP_ORDER", "legacy", 1);
  const std::vector<uint32_t> wrong = emu_delivery_2x2x1(0u, 0u, 0x5u, 8u, 0x5u ^ (1u << 1));
  const size_t wrong_diffs = diff_words(wrong, frozen[1].words);
  if (wrong_diffs != kPayloadWords) {
    std::fprintf(stderr, "FAIL wrong-mask control: got %zu word diffs, expected %u\n", wrong_diffs, kPayloadWords);
    return 1;
  }

  std::printf("OK: %zu launches (%zu words) match frozen 2x2x1 multicast reference; wrong-mask control caught %zu untouched-peer guard words (%zu bytes)\n",
              total_launches, total_words, wrong_diffs, wrong_diffs * sizeof(uint32_t));
  return 0;
}
