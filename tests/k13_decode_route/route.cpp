/* route.cpp: Sparkplug's full head on the CPU, from K13's entry to its last launch, twice on one head and its activations.
 *
 *   route INPUTS OUTPUT SEED FILL
 *
 *   1. SPK_ROWS_ALL, `rows` rows
 *   2. SPK_ROWS_COMMIT with commit_row = the last of max(rows, 2) rows
 *
 * Each call has outputs of its own. All of the consumer is in other objects. K13's screen and L1's are not linked: K13 refers
 * to both, a full head calls neither, and here each ends the process. */
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <cuda_emu.h> /* the adapter's */

#include "api.h"
#include "sparkplug_m2.h"

#include "../k13_k03_route/launches.h"

RouteLog route_log;

#ifndef ROUTE_LINK_GATE /* without them the link has to name both */
extern "C" SpkStatus spk_m2_draft_head_screen(SpkRt*, const SpkHeadArgs*) { route_refuse("spk_m2_draft_head_screen (L1), not linked"); }
SpkStatus spk_head_q2_screen(SpkRt*, const SpkHeadArgs*) { route_refuse("spk_head_q2_screen (K13), not linked"); }
#endif

namespace {

struct Header {
  uint32_t v, k, rows, format, ops, reserved, stride, bytes;
};

constexpr size_t kGuard = 512;
alignas(128) thread_local uint8_t no_shared[4096]; /* the least for k_head_post, which asks for 0 bytes. K03 brings its own region */

struct Guarded {
  std::vector<uint8_t> all;
  Guarded(size_t bytes, int fill) : all(2 * kGuard + bytes, (uint8_t)fill) {}
  void* data() { return all.data() + kGuard; }
};

[[noreturn]] void die(const std::string& what) {
  fprintf(stderr, "k13_decode_route: %s\n", what.c_str());
  exit(3);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) die("arguments");
  std::ifstream in(argv[1], std::ios::binary);
  const std::string input((std::istreambuf_iterator<char>(in)), {});
  size_t at = 0;
  auto take = [&](void* to, size_t bytes) {
    if (bytes > input.size() - at) die("INPUTS is short");
    memcpy(to, input.data() + at, bytes);
    at += bytes;
  };
  Header h;
  take(&h, sizeof h);
  const uint32_t held = h.rows > 2u ? h.rows : 2u;
  std::vector<uint4> weights((h.bytes + 15u) / 16u);
  std::vector<uint16_t> x((size_t)held * h.k);
  std::vector<uint32_t> shortlist(h.v);
  take(weights.data(), h.bytes);
  take(x.data(), x.size() * 2);
  take(shortlist.data(), shortlist.size() * 4);
  if (at != input.size()) die("INPUTS is long");
  const std::string w_before((const char*)weights.data(), h.bytes);
  const std::vector<uint16_t> x_before = x;
  const std::vector<uint32_t> shortlist_before = shortlist;

  emu::require_build();
  emu::shared_region(no_shared, sizeof no_shared);
  emu::weights(weights.data(), weights.size() * 16);
  emu::B.rng = strtoull(argv[3], nullptr, 10);
  SpkRt* rt = emu::runtime(20);
  const int fill = atoi(argv[4]);
  std::string result;
  for (uint32_t call = 0; call < 2; call++) {
    Guarded logits(4ull * held * h.v, fill), picks(4ull * held, fill), control(sizeof(SpkStepCtl), fill);
    SpkStepCtl* ctl = (SpkStepCtl*)control.data();
    ctl->commit_row = held - 1u; /* call 1 must not look at it */
    ctl->flags_out = 0x100u;
    SpkHeadArgs a = {};
    a.head.dev = (uint8_t*)weights.data();
    a.head.bytes = h.bytes;
    a.head.format = h.format;
    a.head.n = h.v;
    a.head.k = h.k;
    a.head.stride_bytes = h.stride;
    a.shortlist = shortlist.data();
    a.x = x.data();
    a.logits = (float*)logits.data();
    a.argmax_out = (uint32_t*)picks.data();
    a.ctl = ctl;
    a.ops = h.ops;
    a.rows = call ? held : h.rows;
    a.row_sel = call ? SPK_ROWS_COMMIT : SPK_ROWS_ALL;
    a.reserved = h.reserved;
    const uint32_t status = spk_k_head_screen(rt, &a);
    if (status) die("status " + std::to_string(status) + ", " + rt->err);
    for (const Guarded* g : {&logits, &picks, &control}) result.append((const char*)g->all.data(), g->all.size());
  }
  if (memcmp(weights.data(), w_before.data(), h.bytes) || x != x_before || shortlist != shortlist_before) die("an input changed");
  std::ofstream out(argv[2], std::ios::binary);
  out << result << route_log.text;
  out.close();
  return out ? 0 : 3;
}
