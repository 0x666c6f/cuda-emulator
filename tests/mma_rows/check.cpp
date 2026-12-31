// SPDX-License-Identifier: Apache-2.0
// The row instructions of mma_rows.h for check.py, which gives a name on each line.
//   check run [SEED]      the registers and the shared memory after each case
//   check inputs [SEED]   the cases
//   check names           for each name its registers, addresses and bytes of a row, or why a GB10 has no such instruction
//   check stop X          what must stop: a part by its name
#include <stdio.h>
#include <stdlib.h>

#include <string>
#include <vector>

#include "cases.h"
#include "cuda_builtins.h"
#include "mma_rows.h"

namespace {
using emu::mma::Rows;
using emu::mma::rows;

alignas(64) uint8_t shared[1 << 14];

void one(const Rows& f, const cases::Case& in, cases::Result& out, bool idle_writes) {
  const uint32_t l = threadIdx.x;
  for (uint32_t i = l; i < cases::kBytes / 4; i += 32) memcpy(shared + 4 * i, in.shared + 4 * i, 4);
  __syncwarp();
  uint8_t* const p = shared + in.offset[l];
  uint32_t r[4];
  memcpy(r, in.r[l], 16);
  if (f.what == Rows::load) ldmatrix(f, r, p);
  else if (f.what == Rows::store) {
    stmatrix(f, p, r);
    if (idle_writes && l >= uint32_t(f.addresses())) memcpy(p, r, 16);
  }
  else movmatrix(f, r[0], r[0]);
  __syncwarp();
  memcpy(out.r[l], r, 16);
  for (uint32_t i = l; i < cases::kBytes / 4; i += 32) memcpy(out.shared + 4 * i, shared + 4 * i, 4);
}

int lists(const std::string& what, uint64_t seed) {
  char name[256];
  while (scanf("%255s", name) == 1) {
    const Rows f = rows(name);
    if (what == "names") {
      if (f.refused) printf("%s\n", f.refused);
      else printf("%d %d %d\n", f.registers(), f.addresses(), f.bytes());
      continue;
    }
    if (f.refused) return fprintf(stderr, "%s: %s\n", name, f.refused), 1;
    std::vector<cases::Case> in(cases::kCases);
    for (uint32_t i = 0; i < cases::kCases; i++) cases::make(f, i, seed, in[i]);
    if (what == "inputs") {
      fwrite(in.data(), sizeof in[0], in.size(), stdout);
      continue;
    }
    std::vector<cases::Result> out(cases::kCases);
    emu::run_grid({cases::kCases, 1, 1}, {32, 1, 1}, cases::kBytes, [&] { one(f, in[blockIdx.x], out[blockIdx.x], seed & cases::kIdleWrites); });
    fwrite(out.data(), sizeof out[0], out.size(), stdout);
  }
  return 0;
}

int stops(const std::string& what) {
  const auto warp = [](auto&& body) { emu::run_grid({1, 1, 1}, {32, 1, 1}, 2048, body); };
  static constexpr Rows load = rows("ldmatrix.sync.aligned.m8n8.x4.shared.b16"), other = rows("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"), small = rows("ldmatrix.sync.aligned.m8n16.x1.s8.s4"),
                        store = rows("stmatrix.sync.aligned.m16n8.x2.trans.b8"), move = rows("movmatrix.sync.aligned.m8n8.trans.b16"), none = rows("ldmatrix.sync.aligned.m16n16.x4.trans.b8");
  uint32_t r[4] = {};
  if (what == "host") ldmatrix(load, r, shared);
  if (what == "host_move") movmatrix(move, r[0], r[0]);
  if (what == "refused") warp([&] { ldmatrix(none, r, shared); });
  if (what == "wrong_name") warp([&] { ldmatrix(store, r, shared); });
  if (what == "outside") warp([&] { ldmatrix(load, r, shared + 2048 - (threadIdx.x == 31 ? 0 : 16)); });
  if (what == "unaligned") warp([&] { ldmatrix(load, r, shared + 8); });
  if (what == "unaligned_store") warp([&] { stmatrix(store, shared + 16 * threadIdx.x + 8, r); });
  if (what == "unaligned_small") warp([&] { ldmatrix(small, r, shared + 4); });
  if (what == "mixed") warp([&] { ldmatrix(threadIdx.x == 9 ? other : load, r, shared); });
  if (what == "absent") warp([&] { if (threadIdx.x != 31) stmatrix(store, shared + 16 * threadIdx.x, r); });
  if (what == "far") warp([&] { ldmatrix(small, r, threadIdx.x < 8 ? shared + 8 : nullptr); });  // no fault: the last 24 lanes give no row
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  emu::shared_region(shared, sizeof shared);
  const std::string what = argc > 1 ? argv[1] : "";
  if (what == "stop" && argc == 3) return stops(argv[2]);
  if (what == "run" || what == "inputs" || what == "names") return lists(what, argc > 2 ? strtoull(argv[2], nullptr, 10) : 0);
  return 2;
}
