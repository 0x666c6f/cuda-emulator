// Exactness, fiber-launch, and fault-control checks for emu::clz in emu/cuda_builtins.h.
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <vector>

#include "api.h"
#include "cuda_builtins.h"
#include "probes.h"

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)
#error "clz_core byte-offset predictions require a little-endian host"
#endif

#if defined(__clz) || defined(clz) || defined(SPARKPLUG_EMU_ENABLE_CLZ)
#error "default cuda_builtins.h must not define __clz/clz macros or opt-in global __clz"
#endif

// Fails to compile if cuda_builtins.h declared any global function or template named __clz by default.
struct NoDefaultGlobalClzSymbol {};
static constexpr NoDefaultGlobalClzSymbol __clz{};

static_assert(emu::clz(0u) == 32u, "constexpr clz(0)");
static_assert(emu::clz(1u) == 31u, "constexpr clz(1)");
static_assert(emu::clz(0x80000000u) == 0u, "constexpr clz(high bit)");
static_assert(emu::clz(0xFFFFFFFFu) == 0u, "constexpr clz(all ones)");
static_assert(emu::clz(0x00010000u) == 15u, "constexpr clz(bit 16)");
static_assert(emu::clz(0x00008000u) == 16u, "constexpr clz(bit 15)");

namespace {

constexpr uint32_t kGridBlocks = 2u;
constexpr uint32_t kBlockLanes = 64u;
constexpr uint32_t kTotalLanes = kGridBlocks * kBlockLanes;
constexpr uint32_t kNoLiveSlot = 0xFFFFFFFFu;
constexpr uint64_t kVis0Base = 0x0000000100010000ull;
constexpr size_t kGuardBytes = 512u;

struct LaneRecord {
  uint32_t mask;
  uint32_t clz_bits;
  uint32_t high_slot;
  uint32_t ballot_clz;
  uint64_t vmax;
};

static_assert(offsetof(LaneRecord, mask) == 0u, "mask offset");
static_assert(offsetof(LaneRecord, clz_bits) == 4u, "clz_bits offset");
static_assert(offsetof(LaneRecord, high_slot) == 8u, "high_slot offset");
static_assert(offsetof(LaneRecord, ballot_clz) == 12u, "ballot_clz offset");
static_assert(offsetof(LaneRecord, vmax) == 16u, "vmax offset");
static_assert(sizeof(LaneRecord) == 24u, "LaneRecord size");

constexpr size_t kPayloadBytes = kTotalLanes * sizeof(LaneRecord);

enum class FaultMode {
  None,
  ZeroReturns31,
  LowestSlotOnMultibit,
  VmaxOffByOne,
};

struct FaultSpec {
  const char* name;
  FaultMode mode;
  size_t first_byte;
  uint8_t expected;
  uint8_t observed;
  size_t wrong_bytes;
};

constexpr FaultSpec kFaultSpecs[] = {
    {"zero_returns_31", FaultMode::ZeroReturns31, 4u, 0x20u, 0x1Fu, 47u},
    {"lowest_live_slot_on_multibit", FaultMode::LowestSlotOnMultibit, 80u, 0x01u, 0x00u, 132u},
    {"vmax_off_by_one", FaultMode::VmaxOffByOne, 40u, 0x00u, 0x01u, 113u},
};

alignas(128) thread_local uint8_t shared_region_buf[kBlockLanes * sizeof(LaneRecord) + 4096u];

// Independent scalar oracle: MSB-to-LSB bit scan, no emu::clz or __builtin_clz.
uint32_t oracle_clz32(uint32_t v) {
  uint32_t zeros = 0u;
  for (int bit = 31; bit >= 0; --bit) {
    if (((v >> bit) & 1u) != 0u) break;
    ++zeros;
  }
  return zeros;
}

// Independent scalar oracle for K11 highest live slot: LSB-to-MSB set-bit scan.
uint32_t oracle_highest_live_slot(uint32_t live) {
  uint32_t highest = kNoLiveSlot;
  for (uint32_t k = 0u; k < 32u; ++k) {
    if (((live >> k) & 1u) != 0u) highest = k;
  }
  return highest;
}

uint32_t lowest_live_slot(uint32_t live) {
  for (uint32_t k = 0u; k < 32u; ++k) {
    if (((live >> k) & 1u) != 0u) return k;
  }
  return kNoLiveSlot;
}

uint64_t oracle_k11_vmax(uint32_t live, uint64_t vis0) {
  const uint32_t slot = oracle_highest_live_slot(live);
  return slot == kNoLiveSlot ? 0ull : vis0 + (uint64_t)slot;
}

uint32_t lane_mask(uint32_t gid) {
  if (gid < 32u) {
    if (gid == 0u || gid == 27u) return 0u;
    if (gid < 16u) return gid;
    switch (gid) {
      case 16u: return 0x80000000u;
      case 17u: return 0x80000001u;
      case 18u: return 0xC0000000u;
      case 19u: return 0x7FFFFFFFu;
      case 20u: return 0xFFFFFFFFu;
      case 21u: return 0x55555555u;
      case 22u: return 0xAAAAAAAAu;
      case 23u: return 0x00010000u;
      case 24u: return 0x00008000u;
      case 25u: return 0x00FF00FFu;
      case 26u: return 0x0F0F0F00u;
      default: return (0x10000000u << (gid - 28u)) | ((gid - 27u) * 5u);
    }
  }
  if (gid < 64u) {
    return 1u << (gid - 32u);
  }
  if (gid < 96u) {
    const uint32_t lane = gid - 64u;
    return lane == 0u ? 0u : ((1u << lane) | (1u << (lane >> 1)) | 1u);
  }
  const uint32_t lane = gid - 96u;
  const uint32_t nr = (lane & 3u) + 1u;
  const uint32_t first_live = lane >> 3;
  uint32_t live = 0u;
  for (uint32_t k = 0u; k < 4u; ++k) {
    if (k < nr && k >= first_live) live |= 1u << k;
  }
  return live;
}

uint32_t oracle_warp_ballot(uint32_t warp_id) {
  if (warp_id >= 3u) return 0u;
  const uint32_t limit = 29u - 7u * warp_id;
  uint32_t m = 0u;
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    if (lane_mask(warp_id * 32u + lane) != 0u && lane <= limit) m |= 1u << lane;
  }
  return m;
}

void build_oracle_image(uint8_t out_bytes[kPayloadBytes]) {
  for (uint32_t gid = 0u; gid < kTotalLanes; ++gid) {
    const uint32_t live = lane_mask(gid);
    const uint32_t warp_id = gid >> 5;
    const uint32_t bmask = oracle_warp_ballot(warp_id);
    const uint64_t vis0 = kVis0Base + (uint64_t)gid * 256ull;
    LaneRecord rec{};
    rec.mask = live;
    rec.clz_bits = oracle_clz32(live);
    rec.high_slot = oracle_highest_live_slot(live);
    rec.ballot_clz = oracle_clz32(bmask);
    rec.vmax = oracle_k11_vmax(live, vis0);
    memcpy(out_bytes + (size_t)gid * sizeof(LaneRecord), &rec, sizeof(LaneRecord));
  }
}

uint32_t eval_clz(uint32_t v, FaultMode fault) {
  if (fault == FaultMode::ZeroReturns31 && v == 0u) return 31u;
  return emu::clz(v);
}

void run_kernel_lane(LaneRecord* shared_slots, LaneRecord* out, FaultMode fault) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp_in_block = tid >> 5;
  const uint32_t gid = blockIdx.x * blockDim.x + tid;
  const uint32_t warp_id = blockIdx.x * 2u + warp_in_block;

  const uint32_t live = lane_mask(gid);
  const bool pred = (warp_id < 3u) && (live != 0u) && (lane <= (29u - 7u * warp_id));
  const uint32_t bmask = __ballot_sync(0xFFFFFFFFu, pred);

  const uint64_t vis0 = kVis0Base + (uint64_t)gid * 256ull;
  LaneRecord rec{};
  rec.mask = live;
  rec.clz_bits = eval_clz(live, fault);
  rec.ballot_clz = eval_clz(bmask, fault);
  if (live == 0u) {
    rec.high_slot = kNoLiveSlot;
    rec.vmax = 0ull;
  } else if (fault == FaultMode::LowestSlotOnMultibit) {
    const uint32_t slot = lowest_live_slot(live);
    rec.high_slot = slot;
    rec.vmax = vis0 + (uint64_t)slot;
  } else if (fault == FaultMode::VmaxOffByOne) {
    rec.high_slot = 31u - emu::clz(live);
    rec.vmax = vis0 + (uint64_t)(32u - emu::clz(live));
  } else {
    const uint32_t slot = 31u - emu::clz(live);
    rec.high_slot = slot;
    rec.vmax = vis0 + (uint64_t)slot;
  }

  LaneRecord* dst = shared_slots + tid;
  emu::check_shared(dst, sizeof(LaneRecord), alignof(LaneRecord), "clz_core shared write");
  *dst = rec;
  __syncthreads();

  const uint32_t partner = tid ^ 32u;
  const LaneRecord* src = shared_slots + partner;
  emu::check_shared(src, sizeof(LaneRecord), alignof(LaneRecord), "clz_core shared read");
  out[blockIdx.x * kBlockLanes + partner] = *src;
}

bool launch_guarded(FaultMode fault, uint64_t seed, uint8_t guard_fill, uint8_t payload_out[kPayloadBytes]) {
  alignas(16) uint8_t framed[kGuardBytes + kPayloadBytes + kGuardBytes];
  memset(framed, guard_fill, sizeof(framed));
  LaneRecord* out = reinterpret_cast<LaneRecord*>(framed + kGuardBytes);
  auto* shared_slots = reinterpret_cast<LaneRecord*>(shared_region_buf);

  emu::B.rng = seed;
  emu::run_grid(dim3(kGridBlocks, 1u, 1u), dim3(kBlockLanes, 1u, 1u), kBlockLanes * sizeof(LaneRecord),
                [shared_slots, out, fault] { run_kernel_lane(shared_slots, out, fault); });

  for (size_t i = 0u; i < kGuardBytes; ++i) {
    if (framed[i] != guard_fill || framed[kGuardBytes + kPayloadBytes + i] != guard_fill) {
      fprintf(stderr, "guard byte corrupted at offset %zu (fill 0x%02x)\n", i, (unsigned)guard_fill);
      return false;
    }
  }
  memcpy(payload_out, framed + kGuardBytes, kPayloadBytes);
  return true;
}

std::vector<uint32_t> build_scalar_vectors() {
  std::vector<uint32_t> v;
  v.reserve(1900u);
  v.push_back(0x00000000u);
  for (uint32_t b = 0u; b < 32u; ++b) v.push_back(1u << b);
  const uint32_t specials[] = {
      0x80000001u, 0x80008000u, 0xC0000000u, 0xFFFFFFFFu, 0xFFFFFFFEu, 0x7FFFFFFFu, 0x55555555u,
      0xAAAAAAAAu, 0x0F0F0F0Fu, 0xF0F0F0F0u, 0x00010000u, 0x0000FFFFu, 0xFFFF0000u,
  };
  for (uint32_t x : specials) v.push_back(x);
  for (uint32_t x = 0u; x < 256u; ++x) v.push_back(x);
  for (uint32_t hi = 1u; hi < 32u; ++hi) {
    for (uint32_t lo = 0u; lo < hi; ++lo) v.push_back((1u << hi) | (1u << lo));
  }
  for (uint32_t hi = 0u; hi < 32u; ++hi) {
    v.push_back(hi == 31u ? 0xFFFFFFFFu : ((1u << (hi + 1u)) - 1u));
  }
  for (uint32_t lo = 0u; lo < 32u; ++lo) {
    v.push_back((~0u) << lo);
  }
  uint32_t state = 0x243F6A88u;
  for (uint32_t i = 0u; i < 1024u; ++i) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    const uint32_t shift = i & 31u;
    v.push_back((i & 1u) ? state : (state >> shift));
  }
  return v;
}

bool check_scalar_and_probes(size_t* out_count, uint64_t* out_probe_checksum) {
  const std::vector<uint32_t> masks = build_scalar_vectors();
  for (size_t i = 0u; i < masks.size(); ++i) {
    volatile uint32_t dynamic_v = masks[i];
    const uint32_t live = dynamic_v;
    const uint32_t got_clz = emu::clz(live);
    const uint32_t want_clz = oracle_clz32(live);
    if (got_clz != want_clz) {
      fprintf(stderr, "scalar clz mismatch at %zu (0x%08x): got %u, want %u\n", i, live, got_clz, want_clz);
      return false;
    }
    const uint32_t got_slot = live == 0u ? kNoLiveSlot : (31u - got_clz);
    const uint32_t want_slot = oracle_highest_live_slot(live);
    if (got_slot != want_slot) {
      fprintf(stderr, "scalar slot mismatch at %zu (0x%08x): got %u, want %u\n", i, live, got_slot, want_slot);
      return false;
    }
    const uint64_t vis0 = 0x0000000140000010ull + (uint64_t)i * 7ull;
    const uint64_t got_vmax = live == 0u ? 0ull : vis0 + (uint64_t)got_slot;
    const uint64_t want_vmax = oracle_k11_vmax(live, vis0);
    if (got_vmax != want_vmax) {
      fprintf(stderr, "scalar vmax mismatch at %zu (0x%08x): got %" PRIu64 ", want %" PRIu64 "\n", i, live, got_vmax,
              want_vmax);
      return false;
    }
  }

  uint64_t coexist_sum = 0ull;
  uint64_t optin_sum = 0ull;
  if (!clz_core_test::run_coexist_probe(masks.data(), masks.size(), 0x0000000200000000ull, &coexist_sum)) {
    fprintf(stderr, "k11_emu.cpp:23 coexistence probe failed\n");
    return false;
  }
  if (!clz_core_test::run_optin_probe(masks.data(), masks.size(), 0x0000000200000000ull, &optin_sum)) {
    fprintf(stderr, "SPARKPLUG_EMU_ENABLE_CLZ opt-in probe failed\n");
    return false;
  }
  if (coexist_sum != optin_sum) {
    fprintf(stderr, "probe checksum mismatch: coexist=0x%016" PRIx64 " optin=0x%016" PRIx64 "\n", coexist_sum,
            optin_sum);
    return false;
  }
  *out_count = masks.size();
  *out_probe_checksum = coexist_sum;
  return true;
}

bool write_dump(const char* path, const uint8_t bytes[kPayloadBytes]) {
  FILE* f = fopen(path, "wb");
  if (!f) {
    fprintf(stderr, "cannot open dump path: %s\n", path);
    return false;
  }
  const size_t wrote = fwrite(bytes, 1u, kPayloadBytes, f);
  const int closed = fclose(f);
  return wrote == kPayloadBytes && closed == 0;
}

}  // namespace

int main(int argc, char** argv) {
  (void)::__clz;
  emu::require_build();
  emu::shared_region(shared_region_buf, sizeof(shared_region_buf));

  const char* dump_path = nullptr;
  const FaultSpec* selected_fault = nullptr;
  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
      dump_path = argv[++i];
    } else if (strcmp(argv[i], "--fault") == 0 && i + 1 < argc) {
      const char* name = argv[++i];
      for (const FaultSpec& spec : kFaultSpecs) {
        if (strcmp(spec.name, name) == 0) selected_fault = &spec;
      }
      if (!selected_fault) {
        fprintf(stderr, "unknown fault control: %s\n", name);
        return 4;
      }
    } else {
      fprintf(stderr, "unexpected argument: %s\n", argv[i]);
      return 4;
    }
  }

  uint8_t oracle_bytes[kPayloadBytes];
  build_oracle_image(oracle_bytes);

  if (selected_fault) {
    uint8_t observed[kPayloadBytes];
    if (!launch_guarded(selected_fault->mode, 1ull, 0xC7u, observed)) return 3;
    if (dump_path && !write_dump(dump_path, observed)) return 3;

    size_t wrong = 0u;
    size_t first = kPayloadBytes;
    for (size_t i = 0u; i < kPayloadBytes; ++i) {
      if (observed[i] != oracle_bytes[i]) {
        if (wrong == 0u) first = i;
        ++wrong;
      }
    }
    if (wrong == 0u) {
      fprintf(stderr, "fault %s was not caught\n", selected_fault->name);
      return 2;
    }
    if (first != selected_fault->first_byte || oracle_bytes[first] != selected_fault->expected ||
        observed[first] != selected_fault->observed || wrong != selected_fault->wrong_bytes) {
      fprintf(stderr, "fault %s mismatch: first=%zu (0x%02x -> 0x%02x), wrong=%zu\n", selected_fault->name, first,
              (unsigned)oracle_bytes[first], (unsigned)observed[first], wrong);
      return 3;
    }
    printf("REJECT fault=%s first_byte=%zu expected=0x%02x observed=0x%02x wrong_bytes=%zu\n", selected_fault->name,
           first, (unsigned)oracle_bytes[first], (unsigned)observed[first], wrong);
    return 1;
  }

  size_t scalar_count = 0u;
  uint64_t probe_checksum = 0ull;
  if (!check_scalar_and_probes(&scalar_count, &probe_checksum)) return 1;

  uint8_t first_run[kPayloadBytes];
  uint8_t candidate[kPayloadBytes];
  const uint64_t seeds[] = {1ull, 2ull, 3ull};
  const uint8_t fills[] = {0xC7u, 0x38u};
  bool have_first = false;
  for (uint64_t seed : seeds) {
    for (uint8_t fill : fills) {
      if (!launch_guarded(FaultMode::None, seed, fill, candidate)) return 1;
      if (memcmp(candidate, oracle_bytes, kPayloadBytes) != 0) {
        for (size_t i = 0u; i < kPayloadBytes; ++i) {
          if (candidate[i] != oracle_bytes[i]) {
            fprintf(stderr, "clean kernel mismatch at seed=%" PRIu64 " fill=0x%02x byte=%zu: got 0x%02x want 0x%02x\n",
                    seed, (unsigned)fill, i, (unsigned)candidate[i], (unsigned)oracle_bytes[i]);
            break;
          }
        }
        return 1;
      }
      if (!have_first) {
        memcpy(first_run, candidate, kPayloadBytes);
        have_first = true;
      } else if (memcmp(first_run, candidate, kPayloadBytes) != 0) {
        fprintf(stderr, "seed/fill nondeterminism detected\n");
        return 1;
      }
    }
  }

  if (dump_path && !write_dump(dump_path, first_run)) return 1;
  printf("PASS scalar=%zu probes=0x%016" PRIx64 " grid_lanes=%u payload_bytes=%zu seeds=3 fills=2\n", scalar_count,
         probe_checksum, kTotalLanes, kPayloadBytes);
  return 0;
}
