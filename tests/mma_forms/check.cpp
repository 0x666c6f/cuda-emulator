// SPDX-License-Identifier: Apache-2.0
// The matrix products of mma_sync.h for check.py, which gives lines of "name selector first count [seed]".
//   check run      the registers of D of each case, as the emulator has them
//   check inputs   the operands of each case
//   check names    for each line, the registers of D, A, B and C, or why a GB10 has no such instruction
//   check stop X   what must stop: a part by its name
#include <stdio.h>
#include <stdlib.h>

#include <string>
#include <vector>

#include "cases.h"
#include "cuda_builtins.h"
#include "mma_sync.h"

namespace {

using emu::mma::Form;
using emu::mma::Pick;

alignas(64) char shared[1 << 14];

void one(const Form& f, uint32_t selector, const cases::Lane& in, uint32_t* d) {
  const Pick a = {in.pick[0], in.pick[1]}, b = {in.pick[2], in.pick[3]};
  const bool sparse = f.sparse != Form::dense;
  if (sparse && f.scales) sync(f, d, in.a, in.b, in.c, in.metadata, selector, in.scale_a, a, in.scale_b, b);
  else if (sparse) sync(f, d, in.a, in.b, in.c, in.metadata, selector);
  else if (f.scales) sync(f, d, in.a, in.b, in.c, in.scale_a, a, in.scale_b, b);
  else sync(f, d, in.a, in.b, in.c);
}

int lists(const std::string& what) {
  char name[256];
  unsigned selector, first, count;
  unsigned long long seed;
  while (scanf("%255s %u %u %u %llu", name, &selector, &first, &count, &seed) == 5) {
    const Form f = emu::mma::form(name);
    if (what == "names") {
      if (f.refused) printf("%s\n", f.refused);
      else printf("%d %d %d %d\n", f.d_words(), f.a_words(), f.b_words(), f.c_words());
      continue;
    }
    if (f.refused) return fprintf(stderr, "%s: %s\n", name, f.refused), 1;
    std::vector<cases::Lane> in(size_t(count) * 32);
    for (unsigned c = 0; c < count; c++) cases::make(name, f, selector, first + c, seed, &in[size_t(c) * 32]);
    if (what == "inputs") {
      fwrite(in.data(), sizeof in[0], in.size(), stdout);
      continue;
    }
    const size_t words = size_t(f.d_words());
    std::vector<uint32_t> out(in.size() * words);
    const uint32_t warps = count % 8 ? 1 : 8;
    emu::run_grid({count / warps, 1, 1}, {32 * warps, 1, 1}, 0, [&] {
      const size_t lane = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      alignas(8) uint32_t d[8] = {};
      one(f, selector, in[lane], d);
      memcpy(&out[lane * words], d, 4 * words);
    });
    fwrite(out.data(), 4, out.size(), stdout);
  }
  return 0;
}

int stops(const std::string& what) {
  alignas(8) uint32_t d[8] = {}, a[8] = {}, b[8] = {}, c[8] = {};
  const auto warp = [](auto&& body) { emu::run_grid({1, 1, 1}, {32, 1, 1}, 0, body); };
  constexpr Form plain = emu::mma::form("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"), other = emu::mma::form("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"),
                 sparse = emu::mma::form("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32"),
                 any = emu::mma::form("mma.sp.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32"), wide = emu::mma::form("mma.sp.sync.aligned.m16n8k16.row.col.f32.tf32.tf32.f32"),
                 one = emu::mma::form("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.f32.e4m3.e4m3.f32.ue8m0"),
                 two = emu::mma::form("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.f32.e2m1.e2m1.f32.ue8m0"),
                 four = emu::mma::form("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3");
  if (what == "host") sync(plain, d, a, b, c);
  if (what == "refused") warp([&] { sync(emu::mma::form("mma.sp.sync.aligned.m16n8k64.row.col.f16.e4m3.e4m3.f16"), d, a, b, c, 0xEEEEEEEEu, 0); });
  if (what == "mixed") warp([&] { sync(threadIdx.x == 7 ? other : plain, d, a, b, c); });
  if (what == "absent") warp([&] { if (threadIdx.x != 7) sync(plain, d, a, b, c); });
  if (what == "null") warp([&] { sync(plain, d, a, nullptr, c); });
  if (what == "unaligned") warp([&] { sync(plain, d, a, reinterpret_cast<char*>(b) + 2, c); });
  if (what == "operands") warp([&] { sync(sparse, d, a, b, c); });
  if (what == "scales") warp([&] { sync(plain, d, a, b, c, 0, {0, 0}, 0, {0, 0}); });
  if (what == "equal") warp([&] { sync(any, d, a, b, c, 0xEEEEEE5Eu, 0); });
  if (what == "order") warp([&] { sync(sparse, d, a, b, c, 0xEEEEEE4Eu ^ 0x50u, 0); });
  if (what == "tf32") warp([&] { sync(wide, d, a, b, c, 0xE4E4E4C4u, 0); });
  if (what == "sparsity") warp([&] { sync(sparse, d, a, b, c, 0xEEEEEEEEu, 2); });
  if (what == "selectors") warp([&] { sync(sparse, d, a, b, c, 0xEEEEEEEEu, threadIdx.x == 9 ? 1 : 0); });
  if (what == "byte") warp([&] { sync(two, d, a, b, c, 0, {1, 0}, 0, {0, 0}); });
  if (what == "thread") warp([&] { sync(one, d, a, b, c, 0, {3, 2}, 0, {0, 0}); });
  if (what == "four") warp([&] { sync(four, d, a, b, c, 0, {0, 1}, 0, {2, 3}); });
  return 0;
}

}  // namespace

// By the names, in a kernel: what a wrapper around inline PTX has. A name that a GB10 has not does not compile.
static_assert(emu::mma::form("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0") ==
              emu::mma::form("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.f32.e4m3.e4m3.f32.ue8m0"));

int main(int argc, char** argv) {
  emu::shared_region(shared, sizeof shared);
  const std::string what = argc > 1 ? argv[1] : "";
  if (what == "stop" && argc == 3) return stops(argv[2]);
  if (what == "run" || what == "inputs" || what == "names") return lists(what);
  return 2;
}
