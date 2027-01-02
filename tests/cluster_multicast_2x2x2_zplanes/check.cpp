// SPDX-License-Identifier: Apache-2.0
// CPU-first standalone multicast rank-encoding fixture for a portable 2x2x2 cluster
// with sparse masks (0x5A and 0xA5) selecting peers across both z=0 and z=1 planes.
// Freezes source markers and every touched and untouched peer, verifies 4 emulator
// schedules bit-for-bit, and rejects z-flattening controls in both encoding and delivery.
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
constexpr uint32_t kRanks = 8u;          // portable 2x2x2 cluster
constexpr uint32_t kSmemBytes = 256u;    // 64 uint32_t words, strictly in-range [0, 256)
constexpr uint32_t kSmemWords = 64u;
constexpr uint32_t kFirstDataWord = 4u;  // words [0..3] reserved for completion counter + 16B alignment
constexpr uint32_t kDumpWords = kSmemWords - kFirstDataWord;  // 60 words/block
constexpr uint32_t kPayloadWords = 8u;   // 32 bytes
constexpr uint32_t kEncodeWordsPerBlock = 20u;  // 4 source markers + 4 ptrs * 2 masks * 2 words
constexpr uint32_t kDynamicBase = 0x400u;
constexpr uint32_t kBlockStride = 1u << 24;

alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t word_idx) {
  const uint32_t rx = rank & 1u, ry = (rank >> 1) & 1u, rz = (rank >> 2) & 1u;
  return 0xC5000000u | ((case_id & 0xFu) << 20) | ((rz & 1u) << 19) | ((ry & 1u) << 18) | ((rx & 1u) << 17) |
         ((rank & 0x7u) << 12) | (word_idx & 0xFFFu);
}

uint32_t payload_word(uint32_t case_id, uint32_t sender_rank, uint32_t i) {
  return 0x6B000000u | ((case_id & 0xFu) << 20) | ((sender_rank & 0xFu) << 16) | (0x1300u * (i + 1u)) | (i & 0xFFu);
}

uint32_t flatten_z_mask(uint32_t mask) {
  // Projects z=1 bits [4..7] onto z=0 bits [0..3], flattening the z coordinate to 0.
  return (mask & 0xFu) | ((mask >> 4) & 0xFu);
}

std::vector<uint32_t> ref_encode_2x2x2(bool flatten_z) {
  std::vector<uint32_t> out(kRanks * kEncodeWordsPerBlock, 0u);
  const uint32_t masks[2] = {0x5Au, 0xA5u};
  for (uint32_t rank = 0u; rank < kRanks; ++rank) {
    const uint32_t rx = rank & 1u, ry = (rank >> 1) & 1u, rz = (rank >> 2) & 1u;
    const uint32_t own_enc_rank = flatten_z ? (rx + 2u * ry) : rank;
    const uint32_t peer_enc_rank = flatten_z ? (rx + 2u * ry) : (rank ^ 4u);
    const uint32_t src_ranks[4] = {own_enc_rank, own_enc_rank, peer_enc_rank, peer_enc_rank};
    const uint32_t byte_offs[4] = {0u, kSmemBytes - 1u, 0u, kSmemBytes - 1u};
    uint32_t idx = rank * kEncodeWordsPerBlock;
    out[idx++] = rank;
    out[idx++] = rx;
    out[idx++] = ry;
    out[idx++] = rz;
    for (int pi = 0; pi < 4; ++pi) {
      for (int mi = 0; mi < 2; ++mi) {
        out[idx++] = src_ranks[pi] * kBlockStride + kDynamicBase + byte_offs[pi];
        out[idx++] = masks[mi];
      }
    }
  }
  return out;
}

std::vector<uint32_t> ref_delivery_2x2x2(uint32_t case_id, uint32_t sender_rank, uint32_t dest_mask,
                                         uint32_t slot_word_off) {
  std::vector<uint32_t> out(kRanks * kDumpWords, 0u);
  for (uint32_t rank = 0u; rank < kRanks; ++rank) {
    const bool is_dest = ((dest_mask >> rank) & 1u) != 0u;
    for (uint32_t i = 0u; i < kDumpWords; ++i) {
      const uint32_t w = kFirstDataWord + i;
      if (is_dest && w >= slot_word_off && w < slot_word_off + kPayloadWords) {
        out[rank * kDumpWords + i] = payload_word(case_id, sender_rank, w - slot_word_off);
      } else {
        out[rank * kDumpWords + i] = guard_word(case_id, rank, w);
      }
    }
  }
  return out;
}

std::vector<uint32_t> emu_encode_2x2x2() {
  std::vector<uint32_t> out(kRanks * kEncodeWordsPerBlock, 0u);
  const uint32_t masks[2] = {0x5Au, 0xA5u};
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(2u, 2u, 2u), dim3(32u, 1u, 1u), dim3(2u, 2u, 2u), kSmemBytes, [&] {
    if (threadIdx.x != 0u) return;
    const uint32_t rank = __clusterRelativeBlockRank();
    const dim3 rel = __clusterRelativeBlockIdx();
    const uint32_t cross_z_peer = rel.x + 2u * (rel.y + 2u * (rel.z ^ 1u));
    uint8_t* const base = reinterpret_cast<uint8_t*>(smem);
    const void* ptrs[4] = {
        base + 0u,
        base + (kSmemBytes - 1u),
        __cluster_map_shared_rank(base + 0u, cross_z_peer),
        __cluster_map_shared_rank(base + (kSmemBytes - 1u), cross_z_peer),
    };
    uint32_t idx = rank * kEncodeWordsPerBlock;
    out[idx++] = rank;
    out[idx++] = rel.x;
    out[idx++] = rel.y;
    out[idx++] = rel.z;
    for (int pi = 0; pi < 4; ++pi) {
      for (int mi = 0; mi < 2; ++mi) {
        const uint2 m = __cluster_map_shared_multicast(ptrs[pi], masks[mi]);
        out[idx++] = m.x;
        out[idx++] = m.y;
      }
    }
  });
  return out;
}

std::vector<uint32_t> emu_delivery_2x2x2(uint32_t case_id, uint32_t sender_rank, uint32_t dest_mask,
                                         uint32_t slot_word_off, uint32_t actual_send_mask) {
  std::vector<uint32_t> out(kRanks * kDumpWords, 0u);
  uint32_t payload[kPayloadWords];
  for (uint32_t i = 0u; i < kPayloadWords; ++i) payload[i] = payload_word(case_id, sender_rank, i);
  emu::blocks_together(kRanks, region);
  emu::run_grid(dim3(2u, 2u, 2u), dim3(32u, 1u, 1u), dim3(2u, 2u, 2u), kSmemBytes, [&] {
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
    print_case("encode_2x2x2_zplanes", ref_encode_2x2x2(false));
    print_case("delivery_z_0x5A", ref_delivery_2x2x2(0u, 1u, 0x5Au, 8u));
    print_case("delivery_z_0xA5", ref_delivery_2x2x2(1u, 5u, 0xA5u, 16u));
    return 0;
  }
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <frozen_ref.txt | --dump-ref>\n", argv[0]);
    return 2;
  }

  const std::vector<ParsedCase> frozen = load_cases(argv[1]);
  if (frozen.size() != 3u) {
    std::fprintf(stderr, "expected 3 frozen cases, got %zu\n", frozen.size());
    return 1;
  }

  const std::vector<std::vector<uint32_t>> refs = {
      ref_encode_2x2x2(false),
      ref_delivery_2x2x2(0u, 1u, 0x5Au, 8u),
      ref_delivery_2x2x2(1u, 5u, 0xA5u, 16u),
  };
  const char* const names[3] = {"encode_2x2x2_zplanes", "delivery_z_0x5A", "delivery_z_0xA5"};
  for (size_t i = 0u; i < 3u; ++i) {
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
    const std::vector<std::vector<uint32_t>> got = {
        emu_encode_2x2x2(),
        emu_delivery_2x2x2(0u, 1u, 0x5Au, 8u, 0x5Au),
        emu_delivery_2x2x2(1u, 5u, 0xA5u, 16u, 0xA5u),
    };
    for (size_t i = 0u; i < 3u; ++i) {
      const size_t d = diff_words(got[i], frozen[i].words);
      if (d != 0u) {
        std::fprintf(stderr, "FAIL %s (%s/%s): %zu word mismatches\n", names[i], s.block_order, s.warp_order, d);
        return 1;
      }
      ++total_launches;
      total_words += got[i].size();
    }
  }

  // Control 1: flattening z (rz -> 0) in multicast rank encoding must be rejected (32 uint2.x words differ).
  const size_t enc_flat_diffs = diff_words(ref_encode_2x2x2(true), frozen[0].words);
  if (enc_flat_diffs != 32u) {
    std::fprintf(stderr, "FAIL encode z-flatten control: got %zu diffs, expected 32\n", enc_flat_diffs);
    return 1;
  }

  // Control 2: flattening z (rz -> 0) in sparse delivery mask 0x5A -> 0x0F corrupts z=0 untouched peers {0, 2}
  // and misses z=1 touched peers {4, 6} (4 ranks * 8 payload words = 32 words = 128 bytes).
  setenv("CUDA_EMU_BLOCK_ORDER", "ascending", 1);
  setenv("CUDA_EMU_WARP_ORDER", "legacy", 1);
  const std::vector<uint32_t> flat_delivery = emu_delivery_2x2x2(0u, 1u, 0x5Au, 8u, flatten_z_mask(0x5Au));
  const size_t del_flat_diffs = diff_words(flat_delivery, frozen[1].words);
  if (del_flat_diffs != 32u) {
    std::fprintf(stderr, "FAIL delivery z-flatten control: got %zu diffs, expected 32\n", del_flat_diffs);
    return 1;
  }

  std::printf("OK: %zu launches (%zu words) match frozen 2x2x2 cross-z reference (CPU-first); z-flatten controls caught %zu encode words and %zu delivery words (%zu bytes)\n",
              total_launches, total_words, enc_flat_diffs, del_flat_diffs, del_flat_diffs * sizeof(uint32_t));
  return 0;
}
