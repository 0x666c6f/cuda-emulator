// Groups of cp.async copies in disjoint per-lane slots, compared at every wait.
#include "api.h"
#include "cuda_builtins.h"

namespace {
constexpr unsigned kLanes = 64, kWaits = 3, kSource = 64, kSlot = 96, kBytes = kLanes * kSlot;
constexpr unsigned kFaulty = 36;  // warp 1, lane 4, schedule 0
constexpr uint8_t kCanary = 0xc7, kPending = 0xa5;

struct Transfer {
  unsigned src, dst, bytes;
};
// Copies A to F. Slot bytes 0-15, 44-47, 52-55 and 80-95 belong to no copy.
constexpr Transfer kCopies[] = {{48, 16, 16}, {16, 32, 8}, {32, 40, 4}, {24, 48, 4}, {40, 56, 8}, {0, 64, 16}};

// A-F copy, | commits, . is a block barrier, a digit N waits for all but the last N groups and records the slot.
constexpr const char* kSchedules[] = {"A|BC||DEF|2.10", "AB||CD|1.EF0|0", "|ABCDE|F|2.10"};
// Copies A to F at each wait, written by hand: ready, pending or not issued yet.
constexpr const char* kStates[][kWaits] = {
    {"rrrppp", "rrrppp", "rrrrrr"}, {"rrppuu", "rrrrpp", "rrrrrr"}, {"pppppp", "rrrrrp", "rrrrrr"}};

// Lane 36 after its last wait, frozen independently of kCopies.
constexpr uint8_t kFrozen[] = {
    0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7,
    0x8c, 0x24, 0x9c, 0x64, 0x8d, 0x24, 0x9d, 0x64, 0x8e, 0x24, 0x9e, 0x64, 0x8f, 0x24, 0x9f, 0x64,
    0x84, 0x24, 0x94, 0x64, 0x85, 0x24, 0x95, 0x64, 0x88, 0x24, 0x98, 0x64, 0xc7, 0xc7, 0xc7, 0xc7,
    0x86, 0x24, 0x96, 0x64, 0xc7, 0xc7, 0xc7, 0xc7, 0x8a, 0x24, 0x9a, 0x64, 0x8b, 0x24, 0x9b, 0x64,
    0x80, 0x24, 0x90, 0x64, 0x81, 0x24, 0x91, 0x64, 0x82, 0x24, 0x92, 0x64, 0x83, 0x24, 0x93, 0x64,
    0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7, 0xc7};
static_assert(sizeof kFrozen == kSlot);

// Lane 36 alone runs `schedule`. `states` replaces its first row, `shift` moves the destination of copy D.
struct Fault {
  const char *name, *schedule, *states;
  unsigned shift, offset;  // offset: the first wrong byte of the slot, at the first wait
  uint8_t expected, observed;
  unsigned wrong;  // wrong bytes at all waits, pending destinations left out
};
constexpr Fault kFaults[] = {
    {"wait one group short", "A|BC||DEF|3.10", "rppppp", 0, 32, 0x84, kPending, 12},
    {"empty commit dropped", "A|BC|DEF|2.10", "rppppp", 0, 32, 0x84, kPending, 12},
    {"destination 4 bytes late", "A|BC||dEF|2.10", "rrrppp", 4, 52, kCanary, kPending, 16}};

alignas(128) thread_local uint8_t shared_slots[kBytes + 4096];
alignas(16) uint8_t source[kLanes * kSource];
uint8_t seen[kWaits][kBytes], clean[kWaits][kBytes], predicted[kWaits][kBytes];

void run_lane(const char* schedule) {
  const uint8_t* src = source + threadIdx.x * kSource;
  uint8_t* slot = shared_slots + threadIdx.x * kSlot;
  unsigned wait = 0;
  memset(slot, kCanary, kSlot);
  for (const char* op = schedule; *op; ++op) {
    if (*op >= 'A' && *op <= 'F') {
      const Transfer& c = kCopies[*op - 'A'];
      emu::copy_async(slot + c.dst, src + c.src, c.bytes);
      continue;
    }
    switch (*op) {
      case 'd': emu::copy_async(slot + kCopies[3].dst + 4, src + kCopies[3].src, 4); continue;
      case '|': emu::copies_commit(); continue;
      case '.': __syncthreads(); continue;
      case '0': emu::copies_wait<0>(); break;
      case '1': emu::copies_wait<1>(); break;
      case '2': emu::copies_wait<2>(); break;
      case '3': emu::copies_wait<3>(); break;
      default: emu::stop("unknown step in a schedule");
    }
    memcpy(seen[wait++] + threadIdx.x * kSlot, slot, kSlot);
  }
}

const char* states(unsigned wait, unsigned lane, const Fault* fault) {
  return fault && lane == kFaulty && wait == 0 ? fault->states : kStates[lane % 3][wait];
}

void predict(uint8_t (*image)[kBytes], const Fault* fault) {
  memset(image, kCanary, kWaits * kBytes);
  for (unsigned wait = 0; wait < kWaits; ++wait) {
    for (unsigned lane = 0; lane < kLanes; ++lane) {
      for (unsigned i = 0; i < 6; ++i) {
        const Transfer& c = kCopies[i];
        const char state = states(wait, lane, fault)[i];
        uint8_t* dst = image[wait] + lane * kSlot + c.dst + (fault && lane == kFaulty && i == 3 ? fault->shift : 0);
        if (state == 'r') memcpy(dst, source + lane * kSource + c.src, c.bytes);
        if (state == 'p') memset(dst, kPending, c.bytes);
      }
    }
  }
}

// In the correct schedule, no copy to this byte is in flight at this wait.
bool settled(unsigned wait, unsigned byte) {
  const unsigned lane = byte / kSlot, offset = byte % kSlot;
  for (unsigned i = 0; i < 6; ++i) {
    if (offset - kCopies[i].dst < kCopies[i].bytes) return states(wait, lane, nullptr)[i] != 'p';
  }
  return true;
}

bool check(uint64_t seed, const Fault* fault) {
  uint8_t before[sizeof source];
  memcpy(before, source, sizeof source);
  memset(seen, 0, sizeof seen);
  emu::B.rng = seed;
  emu::run_grid(1, kLanes, kBytes, [fault] {
    run_lane(fault && threadIdx.x == kFaulty ? fault->schedule : kSchedules[threadIdx.x % 3]);
  });
  if (memcmp(before, source, sizeof source)) emu::stop("the source changed");

  const char* name = fault ? fault->name : "correct";
  predict(clean, nullptr);
  predict(predicted, fault);
  unsigned compared = 0, wrong = 0, first = 0;
  for (unsigned i = 0; i < kWaits * kBytes; ++i) {
    const unsigned wait = i / kBytes, byte = i % kBytes;
    if (seen[wait][byte] != predicted[wait][byte]) {
      fprintf(stderr, "%s, seed %llu: wait %u lane %u byte %u is 0x%02x, predicted 0x%02x\n", name,
              (unsigned long long)seed, wait, byte / kSlot, byte % kSlot, unsigned(seen[wait][byte]),
              unsigned(predicted[wait][byte]));
      return false;
    }
    if (!settled(wait, byte)) continue;
    ++compared;
    if (seen[wait][byte] != clean[wait][byte] && wrong++ == 0) first = i;
  }
  if (memcmp(shared_slots, predicted[kWaits - 1], kBytes)) {
    fprintf(stderr, "%s: a slot changed after its last wait\n", name);
    return false;
  }
  if (!fault) {
    if (wrong || memcmp(seen[kWaits - 1] + kFaulty * kSlot, kFrozen, kSlot)) {
      fprintf(stderr, "lane 36 differs from its frozen bytes\n");
      return false;
    }
    printf("seed %llu: correct schedules match, %u settled and %u pending bytes\n", (unsigned long long)seed, compared,
           kWaits * kBytes - compared);
    return true;
  }
  const uint8_t expected = clean[0][first % kBytes], observed = seen[0][first % kBytes];
  if (first != kFaulty * kSlot + fault->offset || expected != fault->expected || observed != fault->observed ||
      wrong != fault->wrong) {
    fprintf(stderr, "%s: not the declared fault (byte %u, 0x%02x -> 0x%02x, %u wrong)\n", name, first,
            unsigned(expected), unsigned(observed), wrong);
    return false;
  }
  printf("seed %llu: rejected %s at lane 36 byte %u (0x%02x -> 0x%02x), %u settled bytes wrong\n",
         (unsigned long long)seed, name, fault->offset, unsigned(expected), unsigned(observed), wrong);
  return true;
}
}  // namespace

int main() {
  emu::require_build();
  emu::shared_region(shared_slots, sizeof shared_slots);
  for (unsigned i = 0; i < sizeof source; ++i) {
    const unsigned lane = i / kSource, word = i % kSource / 4;
    const unsigned bytes[] = {0x80 + word, lane, 0x90 + word, 0x40 + lane};
    source[i] = uint8_t(bytes[i % 4]);
  }
  for (uint64_t seed : {1, 2, 3}) {
    if (!check(seed, nullptr)) return 1;
    for (const Fault& fault : kFaults) {
      if (!check(seed, &fault)) return 1;
    }
  }
}
