// SPDX-License-Identifier: Apache-2.0
// W25 source excerpts at build time only. See NOTICE for spark.cu attribution.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "plans.inc"

namespace {
struct Window {
  ExpP w1, w2;
};

Window prefill() {
  // Only low address bits are observed. Nothing reads or writes these arrays.
  alignas(128) static uint8_t records[32];
  alignas(128) static uint16_t hidden[16];
  alignas(128) static float output[8];
  ExpP p{};
  p.rec = records;
  p.stride = 1769472;
  p.h = hidden;
  p.y = output;
  p.rows = 120;
  p.top_k = 10;
  p.n_experts = 12;
  p.maxg = p.n_experts;  // 12 records, fewer than the 1200 route slots.
  p.n = 4096;
  p.k = p.k_lat = 768;
  p.off_codes = 0;
  p.off_scales = 786432;
  ExpP q = p;
  q.n = p.k;
  q.k = p.n;
  q.off_codes = 884736;
  q.off_scales = 1671168;
  return {p, q};
}

void check(const char* label, Window w, bool expected, bool mutant_expected) {
  const bool got = xg_fits(w.w1, w.w2);
  const bool mutant = dropped::xg_fits(w.w1, w.w2);
  if (got != expected || mutant != mutant_expected) {
    fprintf(stderr, "%s: production/mutant %d/%d, expected %d/%d\n", label, got, mutant, expected, mutant_expected);
    exit(1);
  }
  printf("%s production=%d mutant=%d\n", label, got, mutant);
}

struct Boundary {
  const char* label;
  uint32_t groups, bytes1, bytes2;
  bool fits1, fits2;
};

void memory(Boundary b) {
  Window w = prefill();
  w.w1.maxg = w.w2.maxg = b.groups;
  const auto first = XgPlan<1>::smem(b.groups);
  const auto second = XgPlan<2>::smem(b.groups);
  if (first != b.bytes1 || second != b.bytes2 ||
      (first <= kXgSmemLimit) != b.fits1 || (second <= kXgSmemLimit) != b.fits2) {
    fprintf(stderr, "%s: W1/W2 bytes %u/%u, limit %u\n", b.label, first, second, kXgSmemLimit);
    exit(1);
  }
  printf("maxg=%u W1=%u W2=%u ", b.groups, first, second);
  check(b.label, w, b.fits1 && b.fits2, b.fits1);
}
}  // namespace

int main() {
  static_assert(kXgSmemLimit == 98304);
  const Window base = prefill();
  if (base.w1.maxg != 12 || base.w2.maxg != 12) return 1;
  memory({"120-row W25", 12, 76904, 79976, true, true});

  // Each test starts from a fresh copy. Only one operand of the predicate changes.
  auto refuse = [base](const char* label, auto change) {
    Window w = base;
    change(w);
    check(label, w, false, false);
  };
  refuse("n", [](Window& w) { w.w1.n -= 64; });
  refuse("k", [](Window& w) { w.w1.k -= 64; });
  refuse("record", [](Window& w) { w.w1.rec += 8; });
  refuse("stride", [](Window& w) { w.w1.stride += 8; });
  refuse("W1 codes", [](Window& w) { w.w1.off_codes += 8; });
  refuse("W2 codes", [](Window& w) { w.w2.off_codes += 8; });
  refuse("h", [](Window& w) { w.w1.h += 4; });
  refuse("y", [](Window& w) { w.w1.y += 2; });
  refuse("W1 scales", [](Window& w) { w.w1.off_scales += 2; });
  refuse("W2 scales", [](Window& w) { w.w2.off_scales += 2; });

  // Prevent over-strict 256-element, 32-byte or 8-byte checks.
  Window edge = base;
  edge.w1.n -= 128;
  edge.w1.k -= 128;
  edge.w1.rec += 16;
  edge.w1.stride += 16;
  edge.w1.off_codes += 16;
  edge.w2.off_codes += 16;
  edge.w1.h += 8;
  edge.w1.y += 4;
  edge.w1.off_scales += 4;
  edge.w2.off_scales += 4;
  check("minimum alignment", edge, true, true);

  // Independent byte counts, including the two prefix arrays. See README.
  memory({"W2 below", 2302, 95224, 98296, true, true});
  memory({"W2 equal", 2303, 95232, 98304, true, true});
  memory({"W2 above", 2304, 95240, 98312, true, false});
  memory({"W1 below", 2686, 98296, 101368, true, false});
  memory({"W1 equal", 2687, 98304, 101376, true, false});
  memory({"W1 above", 2688, 98312, 101384, false, false});
}
