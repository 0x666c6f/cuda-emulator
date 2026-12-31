// SPDX-License-Identifier: Apache-2.0
// atomicMax and atomicMin on another block's shared memory through __cluster_map_shared_rank, on unsigned int,
// int, unsigned long long and long long words. Ranks 0 and 1 of each cluster apply atomicMax to word 0 and
// atomicMin to word 2 of ranks 2 and 3; word 1 is a guard. Rank 0's operands replace the peer's words, rank 1's
// leave them. The operands sit where a compare of the wrong signedness, or of the low 32 bits only, decides
// the other way, so either mistake changes a final word.
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMICS
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>

namespace {

constexpr unsigned slots = 3;
constexpr unsigned kinds = 4;  // unsigned int, int, unsigned long long, long long
constexpr unsigned cluster_blocks = 4;
constexpr unsigned grid_blocks = 8;
constexpr unsigned max_slot = 0;
constexpr unsigned min_slot = 2;
// Byte offset of the three words of each kind; 4-byte kinds first, then the 8-byte ones, 8-byte aligned.
__host__ __device__ unsigned offset_of(unsigned kind) { return kind < 2 ? 16 * kind : 32 * (kind - 1); }

constexpr unsigned allocation_bytes = 64 + slots * 8;
alignas(128) thread_local unsigned long long backing[1024];

struct Record {
  unsigned long long local[kinds][slots];  // the bits of each word
  unsigned long long old_max[kinds];
  unsigned long long old_min[kinds];
  bool mapping_ok;
};

// The bits of seeds and operands, by kind.
__host__ __device__ unsigned long long seed(unsigned kind, unsigned block, unsigned slot) {
  const unsigned long long b = block;
  switch (kind) {
    case 0: return slot == 0 ? 0x80000010u + (block << 8) : slot == 2 ? 0x40000020u + (block << 8) : 0x11110000u + block;
    case 1: return static_cast<unsigned>(slot == 0 ? -5 - int(block) : slot == 2 ? 7 + int(block) : 0x2222 + int(block));
    case 2: return slot == 0 ? 0x00000002FFFFFF00ull + b : slot == 2 ? 0x00000005000000F0ull + b : 0x3333000000000000ull + b;
    default:
      return static_cast<unsigned long long>(slot == 0 ? -0x200000000ll - static_cast<long long>(b)
                                             : slot == 2 ? 0x500000000ll + static_cast<long long>(b)
                                                         : 0x4444000000000000ll + static_cast<long long>(b));
  }
}

// Rank 0's max operand is above the seed and its min operand below; rank 1's the other way round.
__host__ __device__ unsigned long long max_operand(unsigned kind, unsigned rank, unsigned caller) {
  const unsigned long long c = caller;
  switch (kind) {
    case 0: return rank ? 0x7FFFFFF0u : 0xF0000000u + caller;  // signed, 0x7FFFFFF0 is above the seed
    case 1: return static_cast<unsigned>(rank ? INT_MIN + int(caller) : 3 + int(caller));  // unsigned, 3 is below
    case 2: return rank ? 0x00000001FFFFFFF8ull : 0x0000000300000000ull + c;  // the low halves compare the other way
    default: return static_cast<unsigned long long>(rank ? LLONG_MIN + static_cast<long long>(c) : 0x100000000ll + static_cast<long long>(c));
  }
}

__host__ __device__ unsigned long long min_operand(unsigned kind, unsigned rank, unsigned caller) {
  const unsigned long long c = caller;
  switch (kind) {
    case 0: return rank ? 0x90000000u : 0x100u + caller;  // signed, 0x90000000 is below the seed
    case 1: return static_cast<unsigned>(rank ? INT_MAX - int(caller) : -9 - int(caller));  // unsigned, -9 is above
    case 2: return rank ? 0x0000000600000000ull : 0x00000004FFFFFF00ull + c;  // the low halves compare the other way
    default: return static_cast<unsigned long long>(rank ? LLONG_MAX - static_cast<long long>(c) : -0x300000000ll - static_cast<long long>(c));
  }
}

// The final word that a receiver holds after the caller of `rank` applied its operand.
unsigned long long final_word(unsigned kind, unsigned block, unsigned slot, unsigned caller_rank, unsigned caller) {
  if (caller_rank != 0) return seed(kind, block, slot);
  return slot == max_slot ? max_operand(kind, 0, caller) : min_operand(kind, 0, caller);
}

void register_shared() {
  emu::shared_region(backing, sizeof(backing));
}

template <class T>
__device__ void apply(unsigned char* bytes, unsigned kind, unsigned rank, unsigned peer, unsigned block, Record& record) {
  auto* words = reinterpret_cast<T*>(bytes + offset_of(kind));
  auto* max_target = static_cast<T*>(__cluster_map_shared_rank(&words[max_slot], peer));
  auto* min_target = static_cast<T*>(__cluster_map_shared_rank(&words[min_slot], peer));
  for (const void* target : {static_cast<const void*>(max_target), static_cast<const void*>(min_target)}) {
    record.mapping_ok = record.mapping_ok && __isClusterShared(target) && !__isCtaShared(target) &&
                        __cluster_query_shared_rank(target) == peer;
  }
  if (!record.mapping_ok) return;
  using Bits = std::conditional_t<sizeof(T) == 4, unsigned, unsigned long long>;
  const T max_value = static_cast<T>(static_cast<Bits>(max_operand(kind, rank, block)));
  const T min_value = static_cast<T>(static_cast<Bits>(min_operand(kind, rank, block)));
  record.old_max[kind] = static_cast<Bits>(atomicMax(max_target, max_value));
  record.old_min[kind] = static_cast<Bits>(atomicMin(min_target, min_value));
}

template <class T>
__device__ void store(unsigned char* bytes, unsigned kind, unsigned block) {
  auto* words = reinterpret_cast<T*>(bytes + offset_of(kind));
  using Bits = std::conditional_t<sizeof(T) == 4, unsigned, unsigned long long>;
  for (unsigned slot = 0; slot < slots; ++slot) words[slot] = static_cast<T>(static_cast<Bits>(seed(kind, block, slot)));
}

template <class T>
__device__ void load(unsigned char* bytes, unsigned kind, Record& record) {
  auto* words = reinterpret_cast<T*>(bytes + offset_of(kind));
  using Bits = std::conditional_t<sizeof(T) == 4, unsigned, unsigned long long>;
  for (unsigned slot = 0; slot < slots; ++slot) record.local[kind][slot] = static_cast<Bits>(words[slot]);
}

void minmax_kernel(Record* records, bool wrong_peer) {
  auto* bytes = reinterpret_cast<unsigned char*>(backing);
  const unsigned block = blockIdx.x;
  const unsigned rank = __clusterRelativeBlockRank();
  if (threadIdx.x == 0) {
    store<unsigned>(bytes, 0, block);
    store<int>(bytes, 1, block);
    store<unsigned long long>(bytes, 2, block);
    store<long long>(bytes, 3, block);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    auto& record = records[block];
    record.mapping_ok = true;
    // Ranks 0 and 1 work on ranks 2 and 3. The control swaps the two peers.
    if (rank < 2) {
      const unsigned peer = rank ^ (wrong_peer ? 3u : 2u);
      apply<unsigned>(bytes, 0, rank, peer, block, record);
      apply<int>(bytes, 1, rank, peer, block, record);
      apply<unsigned long long>(bytes, 2, rank, peer, block, record);
      apply<long long>(bytes, 3, rank, peer, block, record);
    }
  }

  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    load<unsigned>(bytes, 0, records[block]);
    load<int>(bytes, 1, records[block]);
    load<unsigned long long>(bytes, 2, records[block]);
    load<long long>(bytes, 3, records[block]);
  }
}

void print_word(unsigned kind, unsigned long long bits) {
  if (kind < 2) std::printf(" %08x", static_cast<unsigned>(bits));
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
  if (cudaLaunchKernelEx(&cfg, minmax_kernel, records.data(), wrong_peer) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    return 2;
  }

  old_mismatches = final_mismatches = 0;
  for (unsigned block = 0; block < grid_blocks; ++block) {
    const Record& record = records[block];
    if (capture) {
      std::printf("BLOCK %s %u %u", wrong_peer ? "wrong-peer" : "boundary", block, static_cast<unsigned>(record.mapping_ok));
      for (unsigned kind = 0; kind < kinds; ++kind) {
        print_word(kind, record.old_max[kind]);
        print_word(kind, record.old_min[kind]);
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
        if (receiver && slot != 1) continue;
        if (record.local[kind][slot] != seed(kind, block, slot)) {
          std::fprintf(stderr, "ERROR block %u: local word %u of kind %u changed\n", block, slot, kind);
          return 2;
        }
      }
      if (receiver) {
        const unsigned caller_rank = (rank - 2) ^ unsigned(wrong_peer);
        const unsigned intended_rank = rank - 2;
        for (const unsigned slot : {max_slot, min_slot}) {
          const auto want = final_word(kind, block, slot, caller_rank, cluster_base + caller_rank);
          if (record.local[kind][slot] != want) {
            std::fprintf(stderr, "ERROR block %u: final word %u of kind %u is %llx, not %llx\n", block, slot, kind,
                         record.local[kind][slot], want);
            return 2;
          }
          final_mismatches += want != final_word(kind, block, slot, intended_rank, cluster_base + intended_rank);
        }
      } else {
        const unsigned peer = cluster_base + (rank ^ (wrong_peer ? 3u : 2u));
        const unsigned intended = cluster_base + rank + 2;
        if (record.old_max[kind] != seed(kind, peer, max_slot) || record.old_min[kind] != seed(kind, peer, min_slot)) {
          std::fprintf(stderr, "ERROR block %u: returned words of kind %u differ\n", block, kind);
          return 2;
        }
        old_mismatches += (record.old_max[kind] != seed(kind, intended, max_slot)) +
                          (record.old_min[kind] != seed(kind, intended, min_slot));
      }
    }
  }
  return (old_mismatches || final_mismatches) ? 1 : 0;
}

constexpr const char* summary =
    "cluster_dsmem_rank_remap_atomic_minmax: 32 old values, 16 replaced and 16 kept final words, 64 unchanged words";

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
  if (check(true, false, old_mismatches, final_mismatches) != 1 || old_mismatches != 32 || final_mismatches != 32) {
    std::fprintf(stderr, "FAIL wrong-peer control: %u old values and %u final words differ, wanted 32 and 32\n",
                 old_mismatches, final_mismatches);
    return 1;
  }
  std::printf("%s; wrong-peer control rejected 32 old values and 32 final words\n", summary);
  return 0;
}
