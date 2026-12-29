// SPDX-License-Identifier: Apache-2.0
// The tiles of check.py from stdin, one warp each: the raw results to stdout. And calls that must stop.
#include "mma_gb10.h"
#include "mma_int.h"
#include "mma_exact.h"
#include "mma_s8.h"
#include "mxf4_emu.h"

#include <vector>

thread_local int p1::emu_rounding = 0;

namespace {
using Product = void (*)(int*, const uint32_t*, const uint32_t*, const int*);
alignas(16) uint8_t shared[4096];

int instruction(Product product, Product another, const char* mode, uint32_t tiles) {
  std::vector<uint32_t> in((size_t)tiles * 32u * 10u), out((size_t)tiles * 32u * 4u);
  if (fread(in.data(), 4u, in.size(), stdin) != in.size()) return 3;
  const auto is = [&](const char* name) { return !strcmp(mode, name); };
  emu::run_grid(dim3(tiles), dim3(32), 0, [&] {
    const uint32_t lane = emu::B.cur->tid.x, at = emu::B.idx.x * 32u + lane;
    if (lane == 31u && is("partial")) return;
    if (lane == 31u && is("mixed")) {
      emu::shuffle<0>(0xFFFFFFFFu, 1u, 1);
      return;
    }
    const uint32_t* w = &in[at * 10u];
    int d[6] = {35, 0, 0, 0, 0, 71};
    memcpy(d + 1, w + 6, 16);  // D is where C is
    const Product mine = lane == 31u && is("other") ? another : product;
    mine(is("null-d") ? nullptr : d + 1, is("null-a") ? nullptr : is("offset") ? (const uint32_t*)((const char*)w + 1) : w, is("null-b") ? nullptr : w + 4,
         is("null-c") ? nullptr : d + 1);
    if (d[0] != 35 || d[5] != 71) emu::stop("D overrun");
    memcpy(&out[at * 4u], d + 1, 16);
  });
  return fwrite(out.data(), 4u, out.size(), stdout) == out.size() ? 0 : 5;
}

// Every matrix product with null for each pointer, where no lane runs: it has to stop before it reads one.
void (*nowhere)() = nullptr;
void callback(emu::Lane* const[32]) { nowhere(); }
int no_lane(const char* name, bool in_callback) {
  static const struct { const char* name; void (*call)(); } calls[] = {
      {"s8s8", [] { emu::mma_s8(nullptr, nullptr, nullptr, nullptr); }},
      {"u8s8", [] { emu::mma_u8s8(nullptr, nullptr, nullptr, nullptr); }},
      {"u4s4", [] { emu::mma_u4s4(nullptr, nullptr, nullptr, nullptr); }},
      {"exact-fp16", [] { emu::mma_exact::fp16(nullptr, nullptr, nullptr); }},
      {"exact-bf16", [] { emu::mma_exact::mma_bf16(nullptr, nullptr, 0, 0); }},
      {"exact-bf16-acc", [] { emu::mma_exact::mma_bf16_acc(nullptr, nullptr, 0, 0); }},
      {"fp16", [] { emu::mma_fp16(nullptr, nullptr, nullptr); }},
      {"bf16", [] { emu::mma_gb10::bf16(nullptr, nullptr, nullptr); }},
      {"e4m3", [] { emu::mma_gb10::e4m3<1, 1, 2, 3>(nullptr, nullptr, nullptr, 0, 0); }},
      {"mxfp4", [] { p1::mma_mxf4_fragments<2, 1, 0, 3>(nullptr, nullptr, nullptr, 0, 0); }},
  };
  for (const auto& c : calls) {
    if (strcmp(c.name, name)) continue;
    nowhere = c.call;
    if (!in_callback) nowhere();
    emu::run_grid(1, 32, 0, [] { emu::warp_op(callback, nullptr, 0); });
  }
  return 2;
}
} // namespace

int main(int argc, char** argv) {
  emu::shared_region(shared, sizeof shared);
  if (argc == 3 && !strcmp(argv[1], "host")) return no_lane(argv[2], false);
  if (argc == 3 && !strcmp(argv[1], "callback")) return no_lane(argv[2], true);
  if (argc == 4 && !strcmp(argv[2], "u4s4")) return instruction(emu::mma_u4s4, emu::mma_u8s8, argv[1], atoi(argv[3]));
  if (argc == 4 && !strcmp(argv[2], "u8s8")) return instruction(emu::mma_u8s8, emu::mma_s8, argv[1], atoi(argv[3]));
  return 2;
}
