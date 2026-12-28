// SPDX-License-Identifier: Apache-2.0
// Writes to the source of a cp.async in flight, by its own lane and by others, across block, warp and masked barriers and with
// several copy groups.
// Every write is a store that the compiler emits and reports, never a direct call of its hook. The source is a shared mapping, so
// the parent sees whether a refused store reached memory. `unissued` declares the race check without its look before a barrier: a
// write that ran before the issue is then missed, and all else is the same. Synthetic CPU test: no device ordering, race or timing claim.
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <functional>
#include <string>

#define CUDA_EMU_ATOMIC_ADD_U32
#include "api.h"
#include "cuda_builtins.h"
#include "shared_races.h"

namespace {
constexpr unsigned kLanes = 64, kShared = 64, kBytes = 128;
constexpr uint8_t kNew = 0xe7;  // no source byte has this value
constexpr int kMissed = 40, kBadStep = 41, kNotCounted = 42, kChanged = 44;

// kRefuse: a copy is in flight. kRace: no barrier orders the write and the read of the wait. kEither: the write comes after the
// issue and is not ordered with the wait. It is refused, or a race if the wait ran first, and never made. kEarly: no barrier orders
// the write and the issue. It is refused, or a race that the copying lane's next barrier finds if the write ran first.
enum Expect { kAllow, kRefuse, kRace, kEither, kEarly };
struct Lane {
  unsigned lane;
  const char* steps;
};
/* The steps of a lane, by spaces: cS:A+N copies N bytes from source byte A to shared slot S, | commits, wN waits for all but the
 * last N groups, B is a block barrier, MX and NX are two __syncwarp sites with the hex mask X, !A stores one byte at source byte A,
 * and !A@K only in block K. ^A is a store that a barrier orders before the next copy of that byte, ?A loads a byte, sA+N is a memset
 * of N bytes, and aA an atomicAdd to 4 bytes. */
struct Case {
  const char* name;
  unsigned blocks;
  Lane lanes[4];
  const char* rest;  // of every lane that is not listed
  Expect expect;
  unsigned byte, width, group, thread, block;
  unsigned of = kLanes;  // the lane of the copy, if it is not the writer's
  unsigned hit = 1;      // bytes of the source that the write covers
};
constexpr Case kCases[] = {
    // No barrier retires a copy.
    {"block barrier, 4 bytes", 1, {{37, "c0:16+4 | B !19 w0"}}, "B", kRefuse, 19, 4, 0, 37, 0},
    {"block barrier, 8 bytes", 1, {{37, "c0:16+8 | B !23 w0"}}, "B", kRefuse, 23, 8, 0, 37, 0},
    {"block barrier, 16 bytes", 1, {{37, "c0:16+16 | B !31 w0"}}, "B", kRefuse, 31, 16, 0, 37, 0},
    {"warp barrier, 4 bytes", 1, {{37, "c0:16+4 | Mffffffff !19 w0"}}, "Mffffffff", kRefuse, 19, 4, 0, 37, 0},
    {"warp barrier, 8 bytes", 1, {{37, "c0:16+8 | Mffffffff !23 w0"}}, "Mffffffff", kRefuse, 23, 8, 0, 37, 0},
    {"warp barrier, 16 bytes", 1, {{37, "c0:16+16 | Mffffffff !31 w0"}}, "Mffffffff", kRefuse, 31, 16, 0, 37, 0},
    {"masked barrier, 4 bytes", 1, {{36, "M30"}, {37, "c0:16+4 | M30 !19 w0"}}, "", kRefuse, 19, 4, 0, 37, 0},
    {"masked barrier, 8 bytes", 1, {{36, "M30"}, {37, "c0:16+8 | M30 !23 w0"}}, "", kRefuse, 23, 8, 0, 37, 0},
    {"masked barrier, 16 bytes", 1, {{36, "M30"}, {37, "c0:16+16 | M30 !31 w0"}}, "", kRefuse, 31, 16, 0, 37, 0},
    {"uncommitted over a barrier", 1, {{37, "c0:16+8 B !23 | w0"}}, "B", kRefuse, 23, 8, 0, 37, 0},
    // After the wait and a barrier, another lane may write.
    {"wait, block barrier, 4 bytes", 1, {{36, "B !19"}, {37, "c0:16+4 | w0 B"}}, "B", kAllow, 0, 0, 0, 0, 0},
    {"wait, block barrier, 8 bytes", 1, {{36, "B !23"}, {37, "c0:16+8 | w0 B"}}, "B", kAllow, 0, 0, 0, 0, 0},
    {"wait, block barrier, 16 bytes", 1, {{36, "B !31"}, {37, "c0:16+16 | w0 B"}}, "B", kAllow, 0, 0, 0, 0, 0},
    {"wait, warp barrier, 4 bytes", 1, {{36, "Mffffffff !19"}, {37, "c0:16+4 | w0 Mffffffff"}}, "Mffffffff", kAllow, 0, 0, 0, 0, 0},
    {"wait, warp barrier, 8 bytes", 1, {{36, "Mffffffff !23"}, {37, "c0:16+8 | w0 Mffffffff"}}, "Mffffffff", kAllow, 0, 0, 0, 0, 0},
    {"wait, warp barrier, 16 bytes", 1, {{36, "Mffffffff !31"}, {37, "c0:16+16 | w0 Mffffffff"}}, "Mffffffff", kAllow, 0, 0, 0, 0, 0},
    {"wait, masked barrier, 4 bytes", 1, {{36, "M30 !19"}, {37, "c0:16+4 | w0 M30"}}, "", kAllow, 0, 0, 0, 0, 0},
    {"wait, masked barrier, 8 bytes", 1, {{36, "M30 !23"}, {37, "c0:16+8 | w0 M30"}}, "", kAllow, 0, 0, 0, 0, 0},
    {"wait, masked barrier, 16 bytes", 1, {{36, "M30 !31"}, {37, "c0:16+16 | w0 M30"}}, "", kAllow, 0, 0, 0, 0, 0},
    // Several copy groups.
    {"old group retired, new one in flight", 1, {{37, "c0:16+4 | c1:32+8 | B w1 B !16 !39 w0"}}, "B B", kRefuse, 39, 8, 1, 37, 0},
    {"another lane writes the retired group", 1, {{36, "B !19 B"}, {37, "c0:16+4 | c1:32+8 | w1 B w0 B"}}, "B B", kAllow, 0, 0, 0, 0, 0},
    {"third round of one barrier site", 1, {{36, "B B B B !19 B"}, {37, "c0:16+4 | B w1 B c1:32+4 | B w1 B c2:48+4 | B w1 !51 w0"}}, "B B B B B", kRefuse, 51, 4, 2, 37, 0},
    {"third round, all retired", 1, {{36, "B B B B !19 B B !51"}, {37, "c0:16+4 | B w1 B c1:32+4 | B w1 B c2:48+4 | B w1 w0 B"}}, "B B B B B B", kAllow, 0, 0, 0, 0, 0},
    {"second block starts at group 0", 2, {{37, "c0:16+4 | B !19@1 w0"}}, "B", kRefuse, 19, 4, 0, 37, 1},
    // Two lanes with copies in flight.
    {"own copy of two lanes", 1, {{36, "c0:16+4 | B w0"}, {37, "c1:32+4 | B !35 w0"}}, "B", kRefuse, 35, 4, 0, 37, 0},
    {"the other lane's copy, same phase", 1, {{36, "c0:16+4 | B w0"}, {37, "c1:32+4 | B !19 w0"}}, "B", kEither, 19, 4, 0, 37, 0, 36},
    {"write in the phase of the wait", 1, {{36, "B !19"}, {37, "c0:16+4 | B w0"}}, "B", kEither, 19, 4, 0, 36, 0, 37},
    // Masked groups at the same time.
    {"two masks at one site, each ordered", 1, {{0, "c0:16+4 | w0 M3 M3"}, {1, "M3 !19 M3"}, {2, "c1:32+4 | w0 Mc Mc"}, {3, "Mc !35 Mc"}}, "", kAllow, 0, 0, 0, 0, 0},
    {"two masks at one site, wrong group", 1, {{0, "c0:16+4 | w0 M3"}, {1, "M3"}, {2, "Mc"}, {3, "Mc !19"}}, "", kRace, 19, 0, 0, 0, 0},
    {"two masks at two sites, wrong group", 1, {{0, "c0:16+4 | w0 M3"}, {1, "M3"}, {2, "Nc"}, {3, "Nc !19"}}, "", kRace, 19, 0, 0, 0, 0},
    {"in flight in one of two masked groups", 1, {{0, "c0:16+4 | w0 M3"}, {1, "M3 !19"}, {2, "c1:32+4 | Mc !35 w0"}, {3, "Mc"}}, "", kRefuse, 35, 4, 0, 2, 0},
    {"masks chained in order", 1, {{0, "c0:16+4 | w0 M3"}, {1, "M3 M6"}, {2, "M6 !19"}}, "", kAllow, 0, 0, 0, 0, 0},
    {"masks chained the wrong way", 1, {{0, "c0:16+4 | w0 M3"}, {1, "M6 M3"}, {2, "M6 !19"}}, "", kRace, 19, 0, 0, 0, 0},
    {"wait after the first of two rounds", 1, {{0, "c0:16+4 | M3 w0 M3"}, {1, "M3 !19 M3"}}, "", kEither, 19, 4, 0, 1, 0, 0},
    {"same mask and site in another warp", 1, {{0, "c0:16+4 | w0 M3"}, {1, "M3"}, {32, "M3"}, {33, "M3 !19"}}, "", kRace, 19, 0, 0, 0, 0},
    {"the same, then a block barrier", 1, {{0, "c0:16+4 | w0 M3 B"}, {1, "M3 B"}, {32, "M3 B"}, {33, "M3 B !19"}}, "B", kAllow, 0, 0, 0, 0, 0},
    {"warp barrier, write in another warp", 1, {{0, "Mffffffff !19"}, {37, "c0:16+4 | w0 Mffffffff"}}, "Mffffffff", kRace, 19, 0, 0, 0, 0},
    // Barriers around another lane's write. They order it after the issue and before the wait, and do not make it legal.
    {"block barriers around the write", 1, {{36, "B !19 B"}, {37, "c0:16+4 | B B w0"}}, "B B", kRefuse, 19, 4, 0, 36, 0, 37},
    {"warp barriers around the write", 1, {{36, "Mffffffff !19 Mffffffff"}, {37, "c0:16+4 | Mffffffff Mffffffff w0"}}, "Mffffffff Mffffffff", kRefuse, 19, 4, 0, 36, 0, 37},
    {"masked barriers around the write", 1, {{36, "M30 !19 M30"}, {37, "c0:16+4 | M30 M30 w0"}}, "", kRefuse, 19, 4, 0, 36, 0, 37},
    {"the newer of two groups", 1, {{36, "B !19 !35 B"}, {37, "c0:16+4 | c1:32+4 | w1 B B w0"}}, "B B", kRefuse, 35, 4, 1, 36, 0, 37},
    // Other positions, lanes, blocks and kinds of write.
    {"another lane, first of 8 bytes", 1, {{36, "B !16 B"}, {37, "c0:16+8 | B B w0"}}, "B B", kRefuse, 16, 8, 0, 36, 0, 37},
    {"another lane, last of 16 bytes", 1, {{36, "B !31 B"}, {37, "c0:16+16 | B B w0"}}, "B B", kRefuse, 31, 16, 0, 36, 0, 37},
    {"another lane, copy not committed", 1, {{36, "B !19 B"}, {37, "c0:16+4 B B | w0"}}, "B B", kRefuse, 19, 4, 0, 36, 0, 37},
    {"a lane of another warp", 1, {{4, "B !19 B"}, {37, "c0:16+4 | B B w0"}}, "B B", kRefuse, 19, 4, 0, 4, 0, 37},
    {"another lane, second block", 2, {{36, "B !19@1 B"}, {37, "c0:16+4 | B B w0"}}, "B B", kRefuse, 19, 4, 0, 36, 1, 37},
    {"one of two copies waited for", 1, {{36, "B !19 B"}, {37, "c0:16+4 | w0 B B"}, {38, "c1:16+4 | B B w0"}}, "B B", kRefuse, 19, 4, 0, 36, 0, 38},
    {"two copies, the lowest thread", 1, {{36, "B !19 B"}, {38, "c0:16+4 | B B w0"}, {37, "c1:16+4 | B B w0"}}, "B B", kRefuse, 19, 4, 0, 36, 0, 37},
    {"two copies, the writer's own first", 1, {{38, "c0:16+4 | B !19 B w0"}, {37, "c1:16+4 | B B w0"}}, "B B", kRefuse, 19, 4, 0, 38, 0},
    {"masked barriers, three lanes in a chain", 1, {{0, "c0:16+4 | M3 M3 w0"}, {1, "M3 M6 M6 M3"}, {2, "M6 !19 M6"}}, "", kRefuse, 19, 4, 0, 2, 0, 0},
    {"memset over the start, another lane", 1, {{36, "B s14+4 B"}, {37, "c0:16+4 | B B w0"}}, "B B", kRefuse, 16, 4, 0, 36, 0, 37, 2},
    {"memset over the end, own lane", 1, {{37, "c0:16+8 | B s22+4 w0"}}, "B", kRefuse, 22, 8, 0, 37, 0, kLanes, 2},
    {"atomicAdd, another lane", 1, {{36, "B a20 B"}, {37, "c0:16+8 | B B w0"}}, "B B", kRefuse, 20, 8, 0, 36, 0, 37, 4},
    {"atomicAdd, own lane", 1, {{37, "c0:16+4 | B a16 w0"}}, "B", kRefuse, 16, 4, 0, 37, 0, kLanes, 4},
    // No barrier between the write and the issue, and one before the wait.
    {"early write, block barrier", 1, {{4, "!19 B"}, {37, "c0:16+4 | B w0"}}, "B", kEarly, 19, 4, 0, 4, 0, 37},
    {"early write, warp barrier", 1, {{36, "!19 Mffffffff"}, {37, "c0:16+4 | Mffffffff w0"}}, "Mffffffff", kEarly, 19, 4, 0, 36, 0, 37},
    {"early write, masked barrier", 1, {{36, "!19 M30"}, {37, "c0:16+4 | M30 w0"}}, "", kEarly, 19, 4, 0, 36, 0, 37},
    {"early write, masks in a chain", 1, {{0, "!19 M3"}, {1, "M3 M6"}, {2, "c0:16+4 | M6 w0"}}, "", kEarly, 19, 4, 0, 0, 0, 2},
    {"early write, a barrier of others first", 1, {{4, "!19 Mffffffff B"}, {37, "c0:16+4 | Mffffffff B w0"}}, "Mffffffff B", kEarly, 19, 4, 0, 4, 0, 37},
    // What stays legal while a copy is in flight, and before and after it.
    {"write, barrier, copy by another lane", 1, {{36, "^19 B"}, {37, "B c0:16+4 | w0"}}, "B", kAllow, 0, 0, 0, 0, 0},
    {"write, masked barrier, copy, barrier", 1, {{36, "^19 M30 M30"}, {37, "M30 c0:16+4 | M30 w0"}}, "", kAllow, 0, 0, 0, 0, 0},
    {"another lane writes beside the source", 1, {{36, "B !15 !20 B"}, {37, "c0:16+4 | B B w0"}}, "B B", kAllow, 0, 0, 0, 0, 0},
    {"other lanes write beside it at any time", 1, {{4, "!15 B B !24"}, {36, "!14 B !25 B"}, {37, "c0:16+8 | B B w0"}}, "B B", kAllow, 0, 0, 0, 0, 0},
    {"other lanes read the source", 1, {{4, "?16 B ?19 B"}, {36, "B ?19 B ?19"}, {37, "c0:16+4 | B B w0"}}, "B B", kAllow, 0, 0, 0, 0, 0},
    {"two lanes copy the same bytes", 1, {{36, "c0:16+4 | B w0"}, {37, "c1:16+4 | w0 B"}}, "B", kAllow, 0, 0, 0, 0, 0},
    {"copy waited, write, copied again", 1, {{36, "B ^19 B"}, {37, "c0:16+4 | w0 B B c1:16+4 | w0"}}, "B B", kAllow, 0, 0, 0, 0, 0},
    {"waited, while others are in flight", 1, {{36, "B !19 B"}, {37, "c0:16+4 | w0 B B"}, {38, "c1:32+4 | B B w0"}}, "B B", kAllow, 0, 0, 0, 0, 0},
};
constexpr const char* kOrders[] = {"legacy", "ascending", "descending", "interleaved:17"};
constexpr uint64_t kSeeds[] = {1, 17, 59};

alignas(128) uint8_t target[kShared + 4096];
uint8_t* source;
bool fresh[kBytes];  // the byte has its new value before a copy of it is issued

// Accesses to registered memory. A call of its own keeps the compiler from joining or removing one.
[[gnu::noinline]] void put(uint8_t* at) { *at = kNew; }
[[gnu::noinline]] uint8_t get(const uint8_t* at) { return *at; }
[[gnu::noinline]] void fill(uint8_t* at, size_t n) { memset(at, kNew, n); }
[[gnu::noinline]] void add(uint8_t* at) { atomicAdd((uint32_t*)at, 1u); }

const char* steps_of(const Case& c, unsigned lane) {
  for (const Lane& l : c.lanes)
    if (l.steps && l.lane == lane) return l.steps;
  return c.rest;
}

unsigned number(const char*& p, unsigned base) {
  unsigned value = 0;
  for (;; ++p) {
    const unsigned digit = *p >= '0' && *p <= '9' ? *p - '0' : base == 16 && *p >= 'a' && *p <= 'f' ? *p - 'a' + 10 : base;
    if (digit >= base) return value;
    value = value * base + digit;
  }
}

struct Issued {
  unsigned slot, at, bytes, group;
  bool checked;
};

void run_lane(const Case& c) {
  Issued issued[3] = {};
  unsigned copies = 0, committed = 0;
  for (const char* p = steps_of(c, threadIdx.x); *p;) {
    const char step = *p++;
    switch (step) {
      case ' ': break;
      case 'c': {
        if (copies == 3) _exit(kBadStep);
        Issued& i = issued[copies++];
        i.slot = number(p, 10);
        i.at = number(++p, 10);
        i.bytes = number(++p, 10);
        i.group = committed;
        emu::copy_async(target + 16 * i.slot, source + i.at, i.bytes);
        break;
      }
      case '|':
        emu::copies_commit();
        ++committed;
        break;
      case 'w': {
        const unsigned last = number(p, 10);
        if (last == 0) emu::copies_wait<0>();
        else if (last == 1) emu::copies_wait<1>();
        else _exit(kBadStep);
        for (unsigned k = 0; k < copies; ++k) {
          Issued& i = issued[k];
          if (i.checked || i.group + last >= committed) continue;
          i.checked = true;
          for (unsigned b = 0; b < i.bytes; ++b)
            if (target[16 * i.slot + b] != (fresh[i.at + b] ? kNew : 0x40 + i.at + b)) _exit(kChanged);
        }
        break;
      }
      case 'B': __syncthreads(); break;
      case 'M': {
        const uint32_t mask = number(p, 16);
        __syncwarp(mask);
        break;
      }
      case 'N': {
        const uint32_t mask = number(p, 16);
        __syncwarp(mask);
        break;
      }
      case '!':
      case '^':
      case 's':
      case 'a': {
        const unsigned at = number(p, 10), n = step == 'a' ? 4 : step == 's' ? number(++p, 10) : 1;
        if (*p == '@' && number(++p, 10) != blockIdx.x) break;
        if (step == 's') fill(source + at, n);
        else if (step == 'a') add(source + at);
        else put(source + at);
        if (step == '^') fresh[at] = true;
        // A refused store does not return. Leave before a wait or another store hides that it did.
        if ((c.expect == kRefuse || c.expect == kEither) && at <= c.byte && c.byte < at + n && threadIdx.x == c.thread &&
            blockIdx.x == c.block)
          _exit(kMissed);
        break;
      }
      case '?': {
        const unsigned at = number(p, 10);
        if (get(source + at) != 0x40 + at) _exit(kChanged);
        break;
      }
      default: _exit(kBadStep);
    }
  }
}

// Each store and load, and the read of each copy at its wait. One that the compiler does not report is missing here.
uint64_t accesses(const Case& c) {
  uint64_t n = 0;
  for (const Lane& l : c.lanes)
    for (const char* p = l.steps ? l.steps : ""; *p; ++p) {
      if (p != l.steps && p[-1] != ' ') continue;  // only the first character of a step: Mc is a mask, not a copy
      if (*p == 'c') n += c.blocks;
      if (*p == '!' || *p == '^' || *p == '?') ++n;  // no legal case has a store of one block only
    }
  return n;
}

void launch(const Case& c, unsigned lanes = kLanes) {
  emu::run_grid(c.blocks, lanes, kShared, [&c] { run_lane(c); });
}

void one_case(const Case& c) {
  launch(c);
  if (c.expect == kAllow && emu::global_accesses_checked() != accesses(c)) _exit(kNotCounted);
}

[[noreturn]] void child(const std::function<void()>& body, uint64_t seed) {
  prctl(PR_SET_DUMPABLE, 0);
  emu::require_build();
  emu::shared_region(target, sizeof target);
  emu::register_global_memory(source, kBytes);
  emu::B.rng = seed;
  body();
  _exit(0);
}

// `text` is head, hex digits and tail.
bool with_code(const std::string& text, const std::string& head, const char* tail) {
  if (text.compare(0, head.size(), head) != 0) return false;
  const size_t digits = text.find_first_not_of("0123456789abcdef", head.size());
  return digits != std::string::npos && digits > head.size() && text.compare(digits, std::string::npos, tail) == 0;
}

// The whole message but the code address. `region` and `base` are the registration and its first source byte.
bool refused(const std::string& text, const Case& c, unsigned region = 0, unsigned base = 0) {
  char tail[256], of[24] = "";
  if (c.of != kLanes) snprintf(of, sizeof of, " of thread %u", c.of);
  snprintf(tail, sizeof tail,
           ") changes the source of a cp.async in flight, in global memory at byte %u: %u of its %u bytes, group %u%s; "
           "global registration %u (block %u.0.0, thread %u, warp %u, lane %u)\n",
           c.byte - base, c.hit, c.width, c.group, of, region, c.block, c.thread, c.thread / 32, c.thread % 32);
  return with_code(text, c.hit == 4 ? "cuda_emu: this atomic (code 0x" : "cuda_emu: this write (code 0x", tail);
}

// The write ran first, and a barrier of the copying lane finds it.
bool found_late(const std::string& text, const Case& c) {
  char head[160], tail[160];
  snprintf(head, sizeof head, "cuda_emu: a data race in global memory at byte %u: no barrier orders this cp.async and the write (code 0x", c.byte);
  snprintf(tail, sizeof tail, ") by thread %u (block %u.0.0); global registration 0 (block %u.0.0, thread %u, warp %u, lane %u)\n",
           c.thread, c.block, c.block, c.of, c.of / 32, c.of % 32);
  return with_code(text, head, tail);
}

bool raced(const std::string& text, const Case& c) {
  const std::string head = "cuda_emu: a data race in global memory at byte " + std::to_string(c.byte) + ": no barrier orders this ";
  return text.compare(0, head.size(), head) == 0 && text.find('\n') == text.size() - 1;
}

// Every byte that a legal case stores has the new value, and every other byte the old one.
bool stored(const Case& c) {
  bool expected[kBytes] = {};
  for (const Lane& l : c.lanes)
    for (const char* p = l.steps ? l.steps : ""; *p;)
      if (const char step = *p++; step == '!' || step == '^') expected[number(p, 10)] = true;
  for (unsigned i = 0; i < kBytes; ++i)
    if (source[i] != (expected[i] ? kNew : 0x40 + i)) return false;
  return true;
}

struct Ended {
  bool aborted;
  int code;  // -1 if it did not exit
  std::string text;
};

bool run(const std::function<void()>& body, const char* order, uint64_t seed, Ended& out) {
  for (unsigned i = 0; i < kBytes; ++i) source[i] = uint8_t(0x40 + i);
  int ends[2];
  if (setenv("CUDA_EMU_WARP_ORDER", order, 1) || pipe(ends)) return perror("setup"), false;
  const pid_t pid = fork();
  if (pid < 0) return perror("fork"), false;
  if (pid == 0) {
    dup2(ends[1], STDERR_FILENO);
    close(ends[0]);
    close(ends[1]);
    child(body, seed);
  }
  close(ends[1]);
  char part[512];
  for (ssize_t n; (n = read(ends[0], part, sizeof part)) > 0;) out.text.append(part, size_t(n));
  close(ends[0]);
  int status = 0;
  if (waitpid(pid, &status, 0) != pid) return perror("waitpid"), false;
  out.aborted = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
  out.code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  return true;
}

unsigned before_store, after_store;  // how the early writes were found, or how many ran first and were missed
bool unissued;

bool check(const Case& c, const char* order, uint64_t seed) {
  Ended e{};
  if (!run([&c] { one_case(c); }, order, seed, e)) return false;
  const bool same = source[c.byte] == 0x40 + c.byte;
  bool ok = false;
  switch (c.expect) {
    case kAllow: ok = e.code == 0 && e.text.empty() && stored(c); break;
    case kRefuse: ok = e.aborted && refused(e.text, c) && same; break;
    case kRace: ok = e.aborted && raced(e.text, c); break;
    case kEither: ok = e.aborted && (refused(e.text, c) || raced(e.text, c)) && same; break;
    case kEarly: {
      const bool before = e.aborted && refused(e.text, c) && same;
      const bool missed = e.code == kChanged && e.text.empty();  // the copy got the later byte
      const bool after = !same && (unissued ? missed : e.aborted && found_late(e.text, c));
      ok = before || after;
      before_store += ok && before;
      after_store += ok && after;
      break;
    }
  }
  if (!ok)
    printf("%s: %s, %s, seed %llu, exit %d, byte 0x%02x: %s\n", c.name,
           e.code == kMissed ? "MISSED" : e.code == kChanged ? "CHANGED" : "FAILED", order, (unsigned long long)seed, e.code,
           unsigned(source[c.byte]), e.text.c_str());
  return ok;
}

/* Copies and registrations from one launch to the next. */
constexpr Case kWaited = {"", 1, {{37, "c0:16+4 | w0"}}, "", kAllow, 0, 0, 0, 0, 0};
constexpr Case kWritten = {"", 1, {{36, "!19"}}, "", kAllow, 0, 0, 0, 0, 0};
constexpr Case kHazard = {"", 1, {{36, "B !19 B"}, {37, "c0:16+4 | B B w0"}}, "B B", kRefuse, 19, 4, 0, 36, 0, 37};
constexpr Case kSmall = {"", 1, {{4, "B !19 B"}, {5, "c0:16+4 | B B w0"}}, "B B", kRefuse, 19, 4, 0, 4, 0, 5};
constexpr Case kUnseen = {"", 1, {{36, "B !19 B"}, {37, "c0:16+4 | B B w0"}}, "B B", kAllow, 0, 0, 0, 0, 0};
struct Life {
  const char* name;
  void (*body)();
  const Case* refusal;  // null: it ends without a message and with `code`
  unsigned region, base;
  int code;
};
const Life kLives[] = {
    {"the next launch writes the source", [] { launch(kWaited); launch(kWritten); }, nullptr, 0, 0, 0},
    {"a smaller launch after a larger one", [] { launch(kWaited); launch(kSmall, 32); }, &kSmall, 0, 0, 0},
    {"registered again as two ranges", [] {
      launch(kWaited);
      emu::clear_global_memory();
      emu::register_global_memory(source, 16);
      emu::register_global_memory(source + 16, 8);
      launch(kHazard);
    }, &kHazard, 1, 16, 0},
    // The limit that the documents state. The copy gets the later byte and nothing reports it.
    {"NOT SEEN: the source is not registered", [] { emu::clear_global_memory(); launch(kUnseen); }, nullptr, 0, 0, kChanged},
};

bool check(const Life& l, const char* order, uint64_t seed) {
  Ended e{};
  if (!run(l.body, order, seed, e)) return false;
  const bool ok = l.refusal ? e.aborted && refused(e.text, *l.refusal, l.region, l.base) && source[19] == 0x40 + 19
                            : e.code == l.code && e.text.empty();
  if (!ok) printf("%s: FAILED, %s, seed %llu, exit %d: %s\n", l.name, order, (unsigned long long)seed, e.code, e.text.c_str());
  return ok;
}
}  // namespace

int main(int argc, char** argv) {
  unissued = argc == 2 && std::string(argv[1]) == "unissued";
  if (argc != 1 && !unissued) return fprintf(stderr, "usage: %s [unissued]\n", argv[0]), 2;
  void* const page = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (page == MAP_FAILED) return perror("mmap"), 2;
  source = static_cast<uint8_t*>(page);
  setvbuf(stdout, nullptr, _IONBF, 0);  // a child must not write the parent's buffer again
  constexpr const char* kSaid[] = {"allowed", "refused before the store", "data race", "stopped before the store", "stopped"};
  unsigned cases = 0, failed = 0;
  const auto all = [&](const auto& c, const char* said) {
    bool ok = true;
    for (const char* order : kOrders)
      for (const uint64_t seed : kSeeds) ok &= check(c, order, seed);
    if (ok) printf("%s: %s\n", c.name, said);
    ++cases;
    failed += !ok;
  };
  for (const Case& c : kCases) all(c, unissued && c.expect == kEarly ? "missed if the write ran first" : kSaid[c.expect]);
  for (const Life& l : kLives) all(l, l.refusal ? "refused before the store" : l.code ? "as documented" : "allowed");
  if (!before_store || !after_store) ++failed, printf("the early writes did not run in both orders\n");
  printf("%u cases in 12 schedules, %u failed; early writes: %u refused before the store, %u %s\n", cases, failed, before_store,
         after_store, unissued ? "missed" : "found after it");
  return failed != 0;
}
