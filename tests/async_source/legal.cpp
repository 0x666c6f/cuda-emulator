// The 12 legal cp.async cases of p1.cp_async.source.v1. Lane 0 copies 4, 8 or 16 bytes, and both 64-byte buffers are
// compared whole. A copy in flight is never read or written: the one early store of a case lands next to its source.
#include "api.h"
#include "cuda_builtins.h"

namespace {
constexpr unsigned kSize = 64, kFrom = 16, kTo = 32;
constexpr uint8_t kSourceFill = 0x66, kTargetFill = 0xa5, kStored = 0xe7;

enum When { kNever, kBeforeWait, kAfterWait };
struct Segment {
  unsigned at;
  const char* hex;
};
struct Case {
  const char* id;
  unsigned bytes;
  const char* input;
  When when;    // of the one-byte store to the source buffer
  unsigned at;  // its offset
  Segment source[2], target;  // the expected bytes that are not fill, frozen as literals
};
constexpr Case kCases[] = {
    {"w4_stable", 4, "11223344", kNever, 0, {{16, "11223344"}}, {32, "11223344"}},
    {"w4_overwrite_after_wait", 4, "11223344", kAfterWait, 19, {{16, "112233e7"}}, {32, "11223344"}},
    {"w4_adjacent_right", 4, "11223344", kBeforeWait, 20, {{16, "11223344"}, {20, "e7"}}, {32, "11223344"}},
    {"w4_adjacent_left", 4, "11223344", kBeforeWait, 15, {{15, "e7"}, {16, "11223344"}}, {32, "11223344"}},
    {"w8_stable", 8, "5263748596a7b8c9", kNever, 0, {{16, "5263748596a7b8c9"}}, {32, "5263748596a7b8c9"}},
    {"w8_overwrite_after_wait", 8, "5263748596a7b8c9", kAfterWait, 23,
     {{16, "5263748596a7b8e7"}}, {32, "5263748596a7b8c9"}},
    {"w8_adjacent_right", 8, "5263748596a7b8c9", kBeforeWait, 24,
     {{16, "5263748596a7b8c9"}, {24, "e7"}}, {32, "5263748596a7b8c9"}},
    {"w8_adjacent_left", 8, "5263748596a7b8c9", kBeforeWait, 15,
     {{15, "e7"}, {16, "5263748596a7b8c9"}}, {32, "5263748596a7b8c9"}},
    {"w16_stable", 16, "102132435465768798a9bacbdcedfe0f", kNever, 0,
     {{16, "102132435465768798a9bacbdcedfe0f"}}, {32, "102132435465768798a9bacbdcedfe0f"}},
    {"w16_overwrite_after_wait", 16, "102132435465768798a9bacbdcedfe0f", kAfterWait, 31,
     {{16, "102132435465768798a9bacbdcedfee7"}}, {32, "102132435465768798a9bacbdcedfe0f"}},
    {"w16_adjacent_right", 16, "102132435465768798a9bacbdcedfe0f", kBeforeWait, 32,
     {{16, "102132435465768798a9bacbdcedfe0f"}, {32, "e7"}}, {32, "102132435465768798a9bacbdcedfe0f"}},
    {"w16_adjacent_left", 16, "102132435465768798a9bacbdcedfe0f", kBeforeWait, 15,
     {{15, "e7"}, {16, "102132435465768798a9bacbdcedfe0f"}}, {32, "102132435465768798a9bacbdcedfe0f"}},
};
static_assert(sizeof kCases / sizeof kCases[0] == 12);

constexpr bool legal() {
  for (const Case& c : kCases) {
    if (c.at >= kSize) return false;
    if (c.when == kBeforeWait && c.at >= kFrom && c.at < kFrom + c.bytes) return false;
  }
  return true;
}
static_assert(legal(), "a store before the wait must not touch the source of the copy");

struct Image {
  uint8_t source[kSize], target[kSize];
};
static_assert(sizeof(Image) == 2 * kSize);

alignas(16) uint8_t source[kSize];
alignas(128) uint8_t target[kSize + 4096];  // the launch's shared memory and the guard behind it
Image seen;
size_t pending;
uint32_t groups;

void put(uint8_t* buffer, const Segment& s) {
  uint8_t* out = buffer + s.at;
  for (const char* p = s.hex; p && *p; p += 2) {
    const char pair[] = {p[0], p[1], 0};
    *out++ = uint8_t(strtoul(pair, nullptr, 16));
  }
}

Image expected(const Case& c) {
  Image e;
  memset(e.source, kSourceFill, kSize);
  memset(e.target, kTargetFill, kSize);
  for (const Segment& s : c.source) put(e.source, s);
  put(e.target, c.target);
  return e;
}

// `shift` moves the destination. It is 0 but for the fault.
void run(const Case& c, unsigned shift) {
  memset(source, kSourceFill, kSize);
  put(source, {kFrom, c.input});
  memset(&seen, 0, sizeof seen);
  pending = groups = 99;
  emu::run_grid(1, 32, kSize, [&c, shift] {
    if (threadIdx.x != 0) return;
    memset(target, kTargetFill, kSize);
    emu::copy_async(target + kTo + shift, source + kFrom, c.bytes);
    emu::copies_commit();
    if (c.when == kBeforeWait) source[c.at] = kStored;
    emu::copies_wait<0>();
    if (c.when == kAfterWait) source[c.at] = kStored;
    pending = emu::B.cur->copies.size();
    groups = emu::B.cur->group;
    memcpy(seen.source, source, kSize);
    memcpy(seen.target, target, kSize);
  });
}

bool check(const Case& c) {
  const Image e = expected(c);
  const uint8_t *want = reinterpret_cast<const uint8_t*>(&e), *got = reinterpret_cast<const uint8_t*>(&seen);
  run(c, 0);
  for (unsigned i = 0; i < sizeof e; ++i) {
    if (got[i] == want[i]) continue;
    fprintf(stderr, "%s: %s byte %u is 0x%02x, expected 0x%02x\n", c.id, i < kSize ? "source" : "target", i % kSize,
            unsigned(got[i]), unsigned(want[i]));
    return false;
  }
  if (pending != 0 || groups != 1) {
    fprintf(stderr, "%s: %zu copies pending and %u groups committed, expected 0 and 1\n", c.id, pending, groups);
    return false;
  }

  // The fault: the copy lands one width late. No byte of it is in the right place, and it runs over the guard.
  run(c, c.bytes);
  unsigned wrong = 0, first = 0;
  for (unsigned i = 0; i < sizeof e; ++i) {
    if (got[i] != want[i] && wrong++ == 0) first = i;
  }
  if (first != kSize + kTo || wrong != 2 * c.bytes) {
    fprintf(stderr, "%s: not the declared fault (byte %u, %u wrong)\n", c.id, first, wrong);
    return false;
  }
  printf("%s: 128 bytes match; rejected a copy one width late, %u bytes wrong\n", c.id, wrong);
  return true;
}
}  // namespace

int main() {
  emu::require_build();
  emu::shared_region(target, sizeof target);
  for (const Case& c : kCases) {
    if (!check(c)) return 1;
  }
  puts("12 cases match");
}
