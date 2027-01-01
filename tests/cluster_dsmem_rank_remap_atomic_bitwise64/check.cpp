// SPDX-License-Identifier: Apache-2.0
// atomicAnd, atomicOr and atomicXor on another block's shared memory through __cluster_map_shared_rank, on
// unsigned int, unsigned long long and long long words. Ranks 0 and 1 of each cluster apply atomicAnd to word 0,
// atomicOr to word 1 and atomicXor to word 3 of ranks 2 and 3; word 2 is a guard. Every 64-bit operand changes
// bits in both halves, so a path that works on the low 32 bits only leaves a high half unchanged.
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMICS
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>

namespace {

constexpr unsigned slots = 4;
constexpr unsigned kinds = 3;  // unsigned int, unsigned long long, long long
constexpr unsigned ops = 3;    // and, or, xor
constexpr unsigned cluster_blocks = 4;
constexpr unsigned grid_blocks = 8;

constexpr unsigned allocation_bytes = 16 + 2 * slots * 8;
alignas(128) thread_local unsigned long long backing[1024];

struct Record {
  unsigned long long local[kinds][slots];  // the bits of each word
  unsigned long long old_value[kinds][ops];
  bool mapping_ok;
};

// Byte offset of the words of each kind: the 4-byte kind first, then the 8-byte ones.
__host__ __device__ unsigned offset_of(unsigned kind) { return kind == 0 ? 0 : 16 + (kind - 1) * slots * 8; }

__host__ __device__ unsigned slot_of(unsigned op) { return op < 2 ? op : 3; }

__host__ __device__ unsigned long long mask(unsigned kind) { return kind == 0 ? 0xFFFFFFFFull : ~0ull; }

// Bits 4-7 and 36-39 are set, bits 8-11 and 40-43 clear, so that every caller's AND clears and every OR sets a bit.
__host__ __device__ unsigned long long seed(unsigned kind, unsigned block, unsigned slot) {
  const unsigned long long b = block;
  return (0xC00000F0000000F0ull | (b << 48) | (b << 16) | (static_cast<unsigned long long>(slot) << 24) |
          (static_cast<unsigned long long>(slot) << 56)) & mask(kind);
}

__host__ __device__ unsigned long long operand(unsigned kind, unsigned op, unsigned caller) {
  const unsigned c = caller % cluster_blocks;
  unsigned long long value;
  switch (op) {
    case 0: value = ~((1ull << (4 + c)) | (1ull << (36 + c))); break;  // clears one bit in each half
    case 1: value = (1ull << (8 + c)) | (1ull << (40 + c)); break;     // sets one bit in each half
    default: value = 0x0F0F00A500F00F5Aull ^ (static_cast<unsigned long long>(caller) * 0x0001000100010001ull);
  }
  return value & mask(kind);
}

__host__ __device__ unsigned long long apply_op(unsigned op, unsigned long long old, unsigned long long value) {
  return op == 0 ? (old & value) : op == 1 ? (old | value) : (old ^ value);
}

void register_shared() {
  emu::shared_region(backing, sizeof(backing));
}

template <class T>
__device__ void work(unsigned char* bytes, unsigned kind, unsigned peer, unsigned block, Record& record) {
  using Bits = std::conditional_t<sizeof(T) == 4, unsigned, unsigned long long>;
  auto* words = reinterpret_cast<T*>(bytes + offset_of(kind));
  for (unsigned op = 0; op < ops; ++op) {
    auto* target = static_cast<T*>(__cluster_map_shared_rank(&words[slot_of(op)], peer));
    record.mapping_ok = record.mapping_ok && __isClusterShared(target) && !__isCtaShared(target) &&
                        __cluster_query_shared_rank(target) == peer;
    if (!record.mapping_ok) return;
    const T value = static_cast<T>(static_cast<Bits>(operand(kind, op, block)));
    const T old = op == 0 ? atomicAnd(target, value) : op == 1 ? atomicOr(target, value) : atomicXor(target, value);
    record.old_value[kind][op] = static_cast<Bits>(old);
  }
}

template <class T>
__device__ void store(unsigned char* bytes, unsigned kind, unsigned block) {
  using Bits = std::conditional_t<sizeof(T) == 4, unsigned, unsigned long long>;
  auto* words = reinterpret_cast<T*>(bytes + offset_of(kind));
  for (unsigned slot = 0; slot < slots; ++slot) words[slot] = static_cast<T>(static_cast<Bits>(seed(kind, block, slot)));
}

template <class T>
__device__ void load(unsigned char* bytes, unsigned kind, Record& record) {
  using Bits = std::conditional_t<sizeof(T) == 4, unsigned, unsigned long long>;
  auto* words = reinterpret_cast<T*>(bytes + offset_of(kind));
  for (unsigned slot = 0; slot < slots; ++slot) record.local[kind][slot] = static_cast<Bits>(words[slot]);
}

void bitwise_kernel(Record* records, bool wrong_peer) {
  auto* bytes = reinterpret_cast<unsigned char*>(backing);
  const unsigned block = blockIdx.x;
  const unsigned rank = __clusterRelativeBlockRank();
  if (threadIdx.x == 0) {
    store<unsigned>(bytes, 0, block);
    store<unsigned long long>(bytes, 1, block);
    store<long long>(bytes, 2, block);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    auto& record = records[block];
    record.mapping_ok = true;
    // Ranks 0 and 1 work on ranks 2 and 3. The control swaps the two peers.
    if (rank < 2) {
      const unsigned peer = rank ^ (wrong_peer ? 3u : 2u);
      work<unsigned>(bytes, 0, peer, block, record);
      work<unsigned long long>(bytes, 1, peer, block, record);
      work<long long>(bytes, 2, peer, block, record);
    }
  }

  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    load<unsigned>(bytes, 0, records[block]);
    load<unsigned long long>(bytes, 1, records[block]);
    load<long long>(bytes, 2, records[block]);
  }
}

void print_word(unsigned kind, unsigned long long bits) {
  if (kind == 0) std::printf(" %08x", static_cast<unsigned>(bits));
  else std::printf(" %016llx", bits);
}

// 0: every word as intended. 1: words differ from the intended mapping, but each is exactly what the
// launched mapping gives. 2: any other result.
int check(bool wrong_peer, bool capture, unsigned& old_mismatches, unsigned& final_mismatches) {
  std::vector<Record> records(grid_blocks);
  register_shared();
  emu::blocks_together(cluster_blocks, register_shared);

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = cluster_blocks;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(grid_blocks), dim3(32), allocation_bytes, nullptr, &attr, 1};
  if (cudaLaunchKernelEx(&cfg, bitwise_kernel, records.data(), wrong_peer) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    return 2;
  }

  old_mismatches = final_mismatches = 0;
  for (unsigned block = 0; block < grid_blocks; ++block) {
    const Record& record = records[block];
    if (capture) {
      std::printf("BLOCK %s %u %u", wrong_peer ? "wrong-peer" : "boundary", block, static_cast<unsigned>(record.mapping_ok));
      for (unsigned kind = 0; kind < kinds; ++kind) {
        for (const auto word : record.old_value[kind]) print_word(kind, word);
        for (const auto word : record.local[kind]) print_word(kind, word);
      }
      std::putchar('\n');
    }
    if (!record.mapping_ok) {
      std::fprintf(stderr, "ERROR block %u: peer mapping failed\n", block);
      return 2;
    }
    const unsigned rank = block % cluster_blocks;
    const unsigned cluster_base = block - rank;
    const bool receiver = rank >= 2;
    for (unsigned kind = 0; kind < kinds; ++kind) {
      for (unsigned slot = 0; slot < slots; ++slot) {
        if (receiver && slot != 2) continue;
        if (record.local[kind][slot] != seed(kind, block, slot)) {
          std::fprintf(stderr, "ERROR block %u: local word %u of kind %u changed\n", block, slot, kind);
          return 2;
        }
      }
      for (unsigned op = 0; op < ops; ++op) {
        const unsigned slot = slot_of(op);
        if (receiver) {
          const unsigned caller = cluster_base + ((rank - 2) ^ unsigned(wrong_peer));
          const unsigned intended = cluster_base + rank - 2;
          const auto want = apply_op(op, seed(kind, block, slot), operand(kind, op, caller));
          if (record.local[kind][slot] != want) {
            std::fprintf(stderr, "ERROR block %u: final word %u of kind %u is %llx, not %llx\n", block, slot, kind,
                         record.local[kind][slot], want);
            return 2;
          }
          final_mismatches += want != apply_op(op, seed(kind, block, slot), operand(kind, op, intended));
        } else {
          const unsigned peer = cluster_base + (rank ^ (wrong_peer ? 3u : 2u));
          const unsigned intended = cluster_base + rank + 2;
          if (record.old_value[kind][op] != seed(kind, peer, slot)) {
            std::fprintf(stderr, "ERROR block %u: returned word %u of kind %u differs\n", block, op, kind);
            return 2;
          }
          old_mismatches += record.old_value[kind][op] != seed(kind, intended, slot);
        }
      }
    }
  }
  return (old_mismatches || final_mismatches) ? 1 : 0;
}

constexpr const char* summary =
    "cluster_dsmem_rank_remap_atomic_bitwise64: 36 old values, 36 final words, 60 unchanged words";

}  // namespace

// --capture prints each block record.
int main(int argc, char** argv) {
  bool wrong_peer = false;
  bool capture = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) {
      capture = true;
    } else if (!wrong_peer && std::strcmp(argv[i], "--wrong-peer") == 0) {
      wrong_peer = true;
    } else {
      return 2;
    }
  }
  unsigned old_mismatches = 0, final_mismatches = 0;
  if (wrong_peer) {
    const int status = check(true, capture, old_mismatches, final_mismatches);
    if (status == 1) std::fprintf(stderr, "FAIL: %u old values and %u final words differ\n", old_mismatches, final_mismatches);
    return status;
  }
  if (check(false, capture, old_mismatches, final_mismatches) != 0) {
    std::fprintf(stderr, "FAIL: %u old values and %u final words differ\n", old_mismatches, final_mismatches);
    return 1;
  }
  // The wrong-peer control runs in the same test and must miss every intended word.
  if (check(true, false, old_mismatches, final_mismatches) != 1 || old_mismatches != 36 || final_mismatches != 36) {
    std::fprintf(stderr, "FAIL wrong-peer control: %u old values and %u final words differ, wanted 36 and 36\n",
                 old_mismatches, final_mismatches);
    return 1;
  }
  std::printf("%s; wrong-peer control rejected 36 old values and 36 final words\n", summary);
  return 0;
}
