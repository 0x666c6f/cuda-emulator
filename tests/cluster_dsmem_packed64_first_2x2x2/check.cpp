// SPDX-License-Identifier: Apache-2.0
// Standalone CPU-first relocated acceptance fixture for portable 2x2x2 (SIZE=8) DSMEM aligned
// 64-bit (uint64_t) peer stores and loads at the first aligned 64-bit word (bytes 0..7 in 256 B
// dynamic shared memory), verifying both 32-bit words, untouched neighboring guards (bytes 8..15
// and 248..255), and half-width (32-bit store leaving bytes 4..7 stale) plus wrong-peer controls
// across all 4 schedules.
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
constexpr uint32_t kFirstQwordIdx = 0u;   // bytes 0..7   (smem[0..1], first aligned 64-bit word)
constexpr uint32_t kAdjQwordIdx = 1u;     // bytes 8..15  (smem[2..3], adjacent guard)
constexpr uint32_t kStoreQwordOff = 4u;   // bytes 32..63 (smem[8..15])
constexpr uint32_t kSrcQwordOff = 8u;     // bytes 64..95 (smem[16..23])
constexpr uint32_t kLastQwordIdx = 31u;   // bytes 248..255 (smem[62..63], last-qword guard)
constexpr uint32_t kWordsPerBlock = 72u;

alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }

uint32_t lo32(uint64_t v) { return static_cast<uint32_t>(v & 0xFFFFFFFFu); }
uint32_t hi32(uint64_t v) { return static_cast<uint32_t>(v >> 32); }

uint32_t guard_word(uint32_t case_id, uint32_t rank, uint32_t w) {
  return 0xE8000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | (w & 0xFFFFu);
}

uint64_t init_first_q64(uint32_t case_id, uint32_t rank) {
  const uint32_t lo = 0x35000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | 0x0013u;
  const uint32_t hi = 0x36000000u | ((case_id & 0xFu) << 20) | ((rank & 0xFu) << 16) | 0x0026u;
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

uint64_t peer_first_q64(uint32_t sender_rank) {
  const uint32_t lo = 0x6E000000u | ((sender_rank & 0xFu) << 16) | 0x1579u;
  const uint32_t hi = 0x6F000000u | ((sender_rank & 0xFu) << 16) | 0x268Au;
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

uint64_t src_q64(uint32_t case_id, uint32_t owner_rank, uint32_t i) {
  const uint32_t lo = 0x55000000u | ((case_id & 0xFu) << 20) | ((owner_rank & 0xFu) << 16) | (0x0C00u * (i + 1u)) | i;
  const uint32_t hi = 0x56000000u | ((case_id & 0xFu) << 20) | ((owner_rank & 0xFu) << 16) | (0x0E00u * (i + 1u)) | (i + 0x80u);
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

uint64_t store_q64(uint32_t sender_rank, uint32_t i) {
  const uint32_t lo = 0x75000000u | ((sender_rank & 0xFu) << 16) | (0x0A00u * (i + 1u)) | i;
  const uint32_t hi = 0x76000000u | ((sender_rank & 0xFu) << 16) | (0x0B00u * (i + 1u)) | (i + 0x40u);
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

std::vector<uint32_t> ref_packed64_first_word_store_2x2x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  for (uint32_t rz = 0u; rz < kDimZ; ++rz) {
    for (uint32_t ry = 0u; ry < kDimY; ++ry) {
      for (uint32_t rx = 0u; rx < kDimX; ++rx) {
        const uint32_t rank = rx + kDimX * (ry + kDimY * rz);
        const uint32_t peer = (rank + 1u) & 7u;
        const uint32_t sender = (rank + 7u) & 7u;
        const uint64_t recv_q0 = peer_first_q64(sender);
        uint32_t* const dst = out.data() + rank * kWordsPerBlock;
        dst[0] = rank;
        dst[1] = rx | (ry << 4) | (rz << 8);
        dst[2] = peer;
        dst[3] = peer;
        dst[4] = 1u;
        dst[5] = 1u;
        dst[6] = guard_word(0u, peer, 2u);
        dst[7] = guard_word(0u, peer, 3u);
        for (uint32_t w = 0u; w < kSmemWords; ++w) {
          if (w == 0u) dst[8u + w] = lo32(recv_q0);
          else if (w == 1u) dst[8u + w] = hi32(recv_q0);
          else if (w >= kStoreQwordOff * 2u && w < (kStoreQwordOff + kSlotQwords) * 2u) {
            const uint32_t q = (w - kStoreQwordOff * 2u) / 2u;
            const uint64_t v = store_q64(sender, q);
            dst[8u + w] = ((w & 1u) == 0u) ? lo32(v) : hi32(v);
          } else if (w >= kSrcQwordOff * 2u && w < (kSrcQwordOff + kSlotQwords) * 2u) {
            const uint32_t q = (w - kSrcQwordOff * 2u) / 2u;
            const uint64_t v = src_q64(0u, rank, q);
            dst[8u + w] = ((w & 1u) == 0u) ? lo32(v) : hi32(v);
          } else {
            dst[8u + w] = guard_word(0u, rank, w);
          }
        }
      }
    }
  }
  return out;
}

std::vector<uint32_t> ref_packed64_first_word_load_2x2x2() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  for (uint32_t rz = 0u; rz < kDimZ; ++rz) {
    for (uint32_t ry = 0u; ry < kDimY; ++ry) {
      for (uint32_t rx = 0u; rx < kDimX; ++rx) {
        const uint32_t rank = rx + kDimX * (ry + kDimY * rz);
        const uint32_t peer = (rank + 7u) & 7u;
        const uint64_t q0 = init_first_q64(1u, peer);
        uint32_t* const dst = out.data() + rank * kWordsPerBlock;
        dst[0] = rank;
        dst[1] = rx | (ry << 4) | (rz << 8);
        dst[2] = peer;
        dst[3] = peer;
        dst[4] = 1u;
        dst[5] = 1u;
        dst[6] = lo32(q0);
        dst[7] = hi32(q0);
        dst[8] = guard_word(1u, peer, 2u);
        dst[9] = guard_word(1u, peer, 3u);
        for (uint32_t i = 0u; i < kSlotQwords; ++i) {
          const uint64_t v = src_q64(1u, peer, i);
          dst[10u + i * 2u] = lo32(v);
          dst[11u + i * 2u] = hi32(v);
        }
        for (uint32_t w = 10u; w < kSmemWords; ++w) {
          if (w >= kSrcQwordOff * 2u && w < (kSrcQwordOff + kSlotQwords) * 2u) {
            const uint32_t q = (w - kSrcQwordOff * 2u) / 2u;
            const uint64_t v = src_q64(1u, rank, q);
            dst[8u + w] = ((w & 1u) == 0u) ? lo32(v) : hi32(v);
          } else {
            dst[8u + w] = guard_word(1u, rank, w);
          }
        }
      }
    }
  }
  return out;
}

std::vector<uint32_t> run_emu_store(bool half_width_control, bool wrong_peer_control) {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(
      dim3(kDimX, kDimY, kDimZ), dim3(32u, 1u, 1u), dim3(kDimX, kDimY, kDimZ), kSmemBytes,
      [&]() {
        const uint32_t rank = __clusterRelativeBlockRank();
        const dim3 rel = __clusterRelativeBlockIdx();
        const uint32_t peer = (rank + 1u) & 7u;
        const uint32_t target_peer = wrong_peer_control ? ((rank + 2u) & 7u) : peer;
        uint64_t* const smem64 = reinterpret_cast<uint64_t*>(smem);

        if (threadIdx.x == 0u) {
          for (uint32_t w = 0u; w < kSmemWords; ++w) {
            smem[w] = guard_word(0u, rank, w);
          }
          smem64[kFirstQwordIdx] = init_first_q64(0u, rank);
          for (uint32_t i = 0u; i < kSlotQwords; ++i) {
            smem64[kSrcQwordOff + i] = src_q64(0u, rank, i);
          }
        }
        __cluster_barrier_arrive();
        __cluster_barrier_wait();

        uint32_t id[8] = {};
        if (threadIdx.x == 0u) {
          uint64_t* const self_q0 = smem64 + kFirstQwordIdx;
          uint64_t* const self_q1 = smem64 + kAdjQwordIdx;
          uint64_t* const self_q31 = smem64 + kLastQwordIdx;
          uint64_t* const peer_q0 = static_cast<uint64_t*>(__cluster_map_shared_rank(self_q0, target_peer));
          uint64_t* const peer_q1 = static_cast<uint64_t*>(__cluster_map_shared_rank(self_q1, peer));
          uint64_t* const peer_q31 = static_cast<uint64_t*>(__cluster_map_shared_rank(self_q31, peer));
          uint64_t* const peer_slot = static_cast<uint64_t*>(__cluster_map_shared_rank(smem64 + kStoreQwordOff, peer));
          const uint64_t adj_guard = *peer_q1;
          id[0] = rank;
          id[1] = rel.x | (rel.y << 4) | (rel.z << 8);
          id[2] = peer;
          id[3] = __cluster_query_shared_rank(peer_q0);
          id[4] = (__isClusterShared(peer_q0) && !__isCtaShared(peer_q0) &&
                   __isClusterShared(peer_q1) && !__isCtaShared(peer_q1) &&
                   __isClusterShared(peer_q31) && !__isCtaShared(peer_q31)) ? 1u : 0u;
          id[5] = (__cluster_map_shared_rank(peer_q0, rank) == self_q0 &&
                   __cluster_map_shared_rank(peer_q1, rank) == self_q1) ? 1u : 0u;
          id[6] = lo32(adj_guard);
          id[7] = hi32(adj_guard);
          const uint64_t payload = peer_first_q64(rank);
          if (half_width_control) {
            // Deliberately wrong half-width control: 32-bit store at byte offset 0 leaves bytes 4..7 stale.
            *reinterpret_cast<uint32_t*>(peer_q0) = lo32(payload);
          } else {
            *peer_q0 = payload;
          }
          for (uint32_t i = 0u; i < kSlotQwords; ++i) {
            peer_slot[i] = store_q64(rank, i);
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

std::vector<uint32_t> run_emu_load() {
  std::vector<uint32_t> out(kRanks * kWordsPerBlock, 0u);
  emu::blocks_together(kRanks, region);
  emu::run_grid(
      dim3(kDimX, kDimY, kDimZ), dim3(32u, 1u, 1u), dim3(kDimX, kDimY, kDimZ), kSmemBytes,
      [&]() {
        const uint32_t rank = __clusterRelativeBlockRank();
        const dim3 rel = __clusterRelativeBlockIdx();
        const uint32_t peer = (rank + 7u) & 7u;
        uint64_t* const smem64 = reinterpret_cast<uint64_t*>(smem);

        if (threadIdx.x == 0u) {
          for (uint32_t w = 0u; w < kSmemWords; ++w) {
            smem[w] = guard_word(1u, rank, w);
          }
          smem64[kFirstQwordIdx] = init_first_q64(1u, rank);
          for (uint32_t i = 0u; i < kSlotQwords; ++i) {
            smem64[kSrcQwordOff + i] = src_q64(1u, rank, i);
          }
        }
        __cluster_barrier_arrive();
        __cluster_barrier_wait();

        if (threadIdx.x == 0u) {
          uint64_t* const self_q0 = smem64 + kFirstQwordIdx;
          uint64_t* const self_q1 = smem64 + kAdjQwordIdx;
          uint64_t* const peer_q0 = static_cast<uint64_t*>(__cluster_map_shared_rank(self_q0, peer));
          uint64_t* const peer_q1 = static_cast<uint64_t*>(__cluster_map_shared_rank(self_q1, peer));
          uint64_t* const peer_src = static_cast<uint64_t*>(__cluster_map_shared_rank(smem64 + kSrcQwordOff, peer));
          const uint64_t q0 = *peer_q0;
          const uint64_t q1 = *peer_q1;
          uint32_t* const dst = out.data() + rank * kWordsPerBlock;
          dst[0] = rank;
          dst[1] = rel.x | (rel.y << 4) | (rel.z << 8);
          dst[2] = peer;
          dst[3] = __cluster_query_shared_rank(peer_q0);
          dst[4] = (__isClusterShared(peer_q0) && !__isCtaShared(peer_q0) &&
                    __isClusterShared(peer_q1) && !__isCtaShared(peer_q1)) ? 1u : 0u;
          dst[5] = (__cluster_map_shared_rank(peer_q0, rank) == self_q0 &&
                    __cluster_map_shared_rank(peer_q1, rank) == self_q1) ? 1u : 0u;
          dst[6] = lo32(q0);
          dst[7] = hi32(q0);
          dst[8] = lo32(q1);
          dst[9] = hi32(q1);
          for (uint32_t i = 0u; i < kSlotQwords; ++i) {
            const uint64_t v = peer_src[i];
            dst[10u + i * 2u] = lo32(v);
            dst[11u + i * 2u] = hi32(v);
          }
          for (uint32_t w = 10u; w < kSmemWords; ++w) {
            dst[8u + w] = smem[w];
          }
        }
        __cluster_barrier_arrive();
        __cluster_barrier_wait();
      });
  return out;
}

struct Capture {
  std::vector<uint32_t> store;
  std::vector<uint32_t> load;
};

Capture load_capture(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    std::fprintf(stderr, "FAIL: cannot open reference file %s\n", path.c_str());
    std::exit(1);
  }
  Capture cap;
  std::string tok;
  while (in >> tok) {
    if (tok != "CASE") {
      std::fprintf(stderr, "FAIL: expected CASE token, got %s\n", tok.c_str());
      std::exit(1);
    }
    std::string name;
    size_t count = 0;
    if (!(in >> name >> count)) {
      std::fprintf(stderr, "FAIL: malformed CASE header\n");
      std::exit(1);
    }
    std::vector<uint32_t> vals(count);
    for (size_t i = 0; i < count; ++i) {
      std::string hex;
      if (!(in >> hex)) {
        std::fprintf(stderr, "FAIL: truncated words in %s\n", name.c_str());
        std::exit(1);
      }
      vals[i] = static_cast<uint32_t>(std::stoul(hex, nullptr, 16));
    }
    if (name == "packed64_first_word_store_2x2x2") cap.store = std::move(vals);
    else if (name == "packed64_first_word_load_2x2x2") cap.load = std::move(vals);
    else {
      std::fprintf(stderr, "FAIL: unexpected CASE %s\n", name.c_str());
      std::exit(1);
    }
  }
  if (cap.store.size() != kRanks * kWordsPerBlock || cap.load.size() != kRanks * kWordsPerBlock) {
    std::fprintf(stderr, "FAIL: missing or wrong-sized cases in %s\n", path.c_str());
    std::exit(1);
  }
  return cap;
}

size_t diff_count(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  size_t diffs = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) ++diffs;
  }
  return diffs;
}

void write_reference(const std::string& path) {
  const auto store = ref_packed64_first_word_store_2x2x2();
  const auto load = ref_packed64_first_word_load_2x2x2();
  std::ofstream out(path);
  auto dump = [&](const char* name, const std::vector<uint32_t>& v) {
    out << "CASE " << name << " " << v.size() << "\n";
    for (size_t i = 0; i < v.size(); ++i) {
      char buf[16];
      std::snprintf(buf, sizeof buf, "%08x", v[i]);
      out << buf << (((i + 1u) % 8u == 0u || i + 1u == v.size()) ? '\n' : ' ');
    }
  };
  dump("packed64_first_word_store_2x2x2", store);
  dump("packed64_first_word_load_2x2x2", load);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "--write-ref") {
    write_reference(argv[2]);
    return 0;
  }
  if (argc != 2) {
    std::fprintf(stderr, "Usage: %s <reference.txt>\n", argv[0]);
    return 2;
  }

  const Capture ref = load_capture(argv[1]);
  const auto expected_store = ref_packed64_first_word_store_2x2x2();
  const auto expected_load = ref_packed64_first_word_load_2x2x2();
  if (diff_count(ref.store, expected_store) != 0 || diff_count(ref.load, expected_load) != 0) {
    std::fprintf(stderr, "FAIL: reference file %s disagrees with deterministic reference\n", argv[1]);
    return 1;
  }

  struct Sched {
    const char* blocks;
    const char* warps;
  };
  const Sched schedules[] = {
      {"ascending", "legacy"},
      {"descending", "ascending"},
      {"seeded:7", "descending"},
      {"seeded:11", "interleaved:6"},
  };

  for (const auto& s : schedules) {
    setenv("CUDA_EMU_BLOCK_ORDER", s.blocks, 1);
    setenv("CUDA_EMU_WARP_ORDER", s.warps, 1);

    const auto got_store = run_emu_store(false, false);
    const size_t store_diffs = diff_count(got_store, ref.store);
    if (store_diffs != 0) {
      std::fprintf(stderr, "FAIL: store schedule %s/%s had %zu diffs\n", s.blocks, s.warps, store_diffs);
      return 1;
    }

    const auto got_load = run_emu_load();
    const size_t load_diffs = diff_count(got_load, ref.load);
    if (load_diffs != 0) {
      std::fprintf(stderr, "FAIL: load schedule %s/%s had %zu diffs\n", s.blocks, s.warps, load_diffs);
      return 1;
    }

    const auto half_width = run_emu_store(true, false);
    const size_t hw_diffs = diff_count(half_width, ref.store);
    if (hw_diffs != kRanks) {
      std::fprintf(stderr, "FAIL: half-width control schedule %s/%s expected %u diffs, got %zu\n",
                   s.blocks, s.warps, kRanks, hw_diffs);
      return 1;
    }

    const auto wrong_peer = run_emu_store(false, true);
    const size_t wp_diffs = diff_count(wrong_peer, ref.store);
    if (wp_diffs != kRanks * 3u) {
      // On each rank: id[3] (__cluster_query_shared_rank), smem[0] (lo32), and smem[1] (hi32) differ.
      std::fprintf(stderr, "FAIL: wrong-peer control schedule %s/%s expected %u diffs, got %zu\n",
                   s.blocks, s.warps, kRanks * 3u, wp_diffs);
      return 1;
    }
  }

  std::printf("PASS cluster_dsmem_packed64_first_2x2x2: 1152/1152 words x 4 schedules; half-width(8) & wrong-peer(24) controls caught\n");
  return 0;
}
