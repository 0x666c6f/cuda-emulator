// SPDX-License-Identifier: Apache-2.0
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using Words = std::array<int32_t, 3>;
enum class Control { none, wrong_axis, zero_extend };
alignas(128) thread_local uint32_t backing[2048];
alignas(4) __shared__ int16_t words[3];

struct Record {
  Words first;
  Words final;
  Words local;
  bool mapping_ok;
};

void register_shared() {
  emu::shared_region(backing, sizeof(backing));
}

int16_t initial_word(unsigned bid, unsigned slot) {
  // Payloads have the sign bit set. Guards are positive and distinguish peers and offsets.
  if (slot == 1) return static_cast<int16_t>(-32768 + 17 * static_cast<int>(bid));
  return static_cast<int16_t>(0x5a00u | (bid << 4) | slot);
}

Words read_triplet(const int16_t* payload, bool zero_extend) {
  const int16_t loaded = payload[0];
  const int32_t widened = zero_extend ? static_cast<uint16_t>(loaded) : loaded;
  return {payload[-1], widened, payload[1]};
}

void load_kernel(Record* records, Control control) {
  const bool wrong_axis = control == Control::wrong_axis;
  const unsigned bid = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  const auto xyz = __clusterRelativeBlockIdx();
  if (threadIdx.x == 0) {
    for (unsigned slot = 0; slot < 3; ++slot) words[slot] = initial_word(bid, slot);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    auto& record = records[bid];
    record.mapping_ok = true;
    // Only off-diagonal Y/Z coordinates move under that transpose.
    if (xyz.y != xyz.z) {
      const unsigned peer_x = xyz.x ^ 1u;
      const unsigned first_rank = peer_x + 2 * xyz.y + 4 * xyz.z;
      // The control swaps X/Y of the first peer.
      const unsigned final_rank = wrong_axis ? xyz.y + 2 * peer_x + 4 * xyz.z
                                             : peer_x + 2 * xyz.z + 4 * xyz.y;
      // The payload is the upper halfword of a four-byte-aligned pair.
      auto* local = &words[1];
      auto* first = static_cast<int16_t*>(__cluster_map_shared_rank(local, first_rank));
      auto* final = static_cast<int16_t*>(__cluster_map_shared_rank(first, final_rank));

      record.mapping_ok = (wrong_axis || first != final) &&
                          __isClusterShared(first) && __isClusterShared(final) &&
                          !__isCtaShared(first) && !__isCtaShared(final) &&
                          __cluster_query_shared_rank(first) == first_rank &&
                          __cluster_query_shared_rank(final) == final_rank;
      if (record.mapping_ok) {
        record.first = read_triplet(first, control == Control::zero_extend);
        record.final = read_triplet(final, control == Control::zero_extend);
      }
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) records[bid].local = read_triplet(&words[1], false);
}

struct Shape {
  const char* name;
  dim3 grid;
  dim3 cluster;
};

Words expected_words(unsigned bid) {
  return {initial_word(bid, 0), initial_word(bid, 1), initial_word(bid, 2)};
}

int check(const Shape& shape, Control control, bool capture) {
  const auto g = shape.grid;
  const auto c = shape.cluster;
  const unsigned size = c.x * c.y * c.z;
  const unsigned blocks = g.x * g.y * g.z;
  std::vector<Record> records(blocks);
  register_shared();
  emu::blocks_together(size, register_shared);

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = c.x;
  attr.val.clusterDim.y = c.y;
  attr.val.clusterDim.z = c.z;
  const cudaLaunchConfig_t cfg{g, dim3(32, 1, 1), 0, nullptr, &attr, 1};
  if (cudaLaunchKernelEx(&cfg, load_kernel, records.data(), control) != cudaSuccess) {
    std::fprintf(stderr, "ERROR %s: launch failed\n", shape.name);
    return 2;
  }

  // Explicit source ranks in X-major order. Diagonal readers are inactive.
  const unsigned inactive = 8;
  const unsigned intermediate[] = {inactive, inactive, 3, 2, 5, 4, inactive, inactive};
  const unsigned transposed[] = {inactive, inactive, 5, 4, 3, 2, inactive, inactive};
  const unsigned other_axis[] = {inactive, inactive, 3, 1, 6, 4, inactive, inactive};
  unsigned first_mismatches = 0;
  unsigned final_mismatches = 0;
  for (unsigned bid = 0; bid < blocks; ++bid) {
    const unsigned x = bid % g.x;
    const unsigned y = (bid / g.x) % g.y;
    const unsigned z = bid / (g.x * g.y);
    const unsigned rank = x % c.x + c.x * (y % c.y + c.y * (z % c.z));
    const auto peer_block = [&](unsigned peer) {
      const unsigned px = x - x % c.x + peer % c.x;
      const unsigned py = y - y % c.y + (peer / c.x) % c.y;
      const unsigned pz = z - z % c.z + peer / (c.x * c.y);
      return px + g.x * (py + g.y * pz);
    };
    const auto& record = records[bid];
    if (capture) {
      const char* mode = "transpose";
      if (control == Control::wrong_axis) mode = "wrong-axis";
      if (control == Control::zero_extend) mode = "zero-extension";
      std::printf("BLOCK %s %s %u %u", mode,
                  shape.name, bid, static_cast<unsigned>(record.mapping_ok));
      for (const auto* group : {&record.first, &record.final, &record.local}) {
        for (int32_t word : *group) std::printf(" %08x", static_cast<unsigned>(static_cast<uint32_t>(word)));
      }
      std::putchar('\n');
    }
    if (!record.mapping_ok || record.local != expected_words(bid)) {
      std::fprintf(stderr, "ERROR %s block %u: peer mapping or local check failed\n", shape.name, bid);
      return 2;
    }
    if (transposed[rank] == inactive) {
      if (record.first != Words{} || record.final != Words{}) {
        std::fprintf(stderr, "ERROR %s block %u: inactive reader produced remote words\n",
                     shape.name, bid);
        return 2;
      }
      continue;
    }
    const Words first = expected_words(peer_block(intermediate[rank]));
    const Words final = expected_words(peer_block(transposed[rank]));
    const Words alternate = expected_words(peer_block(other_axis[rank]));
    Words expected_first = first;
    Words expected_final = control == Control::wrong_axis ? alternate : final;
    if (control == Control::zero_extend) {
      // The exact control result is the signed reference plus 2^16.
      expected_first[1] += 65536;
      expected_final[1] += 65536;
    }
    if (record.first != expected_first || record.final != expected_final) {
      std::fprintf(stderr, "ERROR %s block %u: peer, widening or guard check failed\n", shape.name, bid);
      return 2;
    }
    if (record.first[1] != first[1]) ++first_mismatches;
    if (record.final[1] != final[1]) ++final_mismatches;
  }
  if (first_mismatches != 0 || final_mismatches != 0) {
    std::fprintf(stderr, "FAIL %s: %u intermediate and %u final signed payloads differ\n",
                 shape.name, first_mismatches, final_mismatches);
    return 1;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Control control = Control::none;
  bool capture = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) {
      capture = true;
    } else if (control == Control::none && std::strcmp(argv[i], "--wrong-axis-control") == 0) {
      control = Control::wrong_axis;
    } else if (control == Control::none && std::strcmp(argv[i], "--zero-extension-control") == 0) {
      control = Control::zero_extend;
    } else {
      return 2;
    }
  }
  const Shape cases[] = {
      {"x-pair", dim3(4, 2, 2), dim3(2, 2, 2)},
      {"z-pair", dim3(2, 2, 4), dim3(2, 2, 2)},
  };
  int result = 0;
  for (const auto& shape : cases) {
    const int status = check(shape, control, capture);
    if (status > result) result = status;
  }
  if (result == 0) {
    std::puts("cluster_dsmem_rank_remap_read_s16: 16 signed final payloads, 16 signed intermediate payloads, "
              "64 remote guard halfwords, 96 local halfwords");
  }
  return result;
}
