// SPDX-License-Identifier: Apache-2.0
// One mode definition for both test translation units. Collect raw outputs in fixed frame order.
#include <cfenv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include "api.h"
#include "cuda_builtins.h"
#include "mxf4_emu.h"

thread_local int p1::emu_rounding = 0;
int refusals(const char* name);

namespace {
static_assert(CUDA_EMULATOR_API == 1 && CUDA_EMULATOR_ABI == 2);
static_assert(sizeof(float) == 4 && sizeof(int) == 4 && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
struct Frame {
  float c[32][4];
};
static_assert(sizeof(Frame) == 512);
alignas(128) thread_local unsigned char guard[4096];

void setup() {
  emu::require_build();
  emu::shared_region(guard, sizeof guard);
  if (std::fegetround() != FE_TONEAREST) std::exit(2);
}

void tie(Frame& dst) {
  const unsigned l = threadIdx.x;
  // First reach 1 exactly so neither answer can be unchanged C. Then add two half-ULPs.
  const uint32_t v = l % 4 == 0 ? 1u : 0u;
  const uint32_t a[4] = {v, v, 0x22u * v, 0x22u * v}, b[2] = {2u * v, 0x22u * v};
  for (float& x : dst.c[l]) x = 0.5f;
  p1::mma_mxf4_fragments<0, 0, 0, 0>(dst.c[l], a, b, 0x7f7f677fu, 0x7f7f7f7fu);
}

void launch(Frame& f) {
  emu::run_grid(1, 32, 0, [&] { tie(f); });
}

void sequence(Frame* out) {
  // The caller supplies the initial mode. Do not initialize a new worker's mode here.
  launch(out[0]);
  p1::emu_rounding = 1;
  launch(out[1]);
  p1::emu_rounding = 0;
  launch(out[2]);
}

int ties() {
  Frame f[12]{};
  emu::run_grid(1, 32, 0, [&] {
    for (unsigned r = 0; r < 3; ++r) {
      if (threadIdx.x == 0) p1::emu_rounding = r & 1;
      __syncthreads();
      tie(f[r]);
      __syncthreads();
    }
  });
  sequence(f + 3);
  // Parent and worker each do 0,1,0. Serialize to catch even a race-free global mode.
  launch(f[6]);
  p1::emu_rounding = 1;
  std::thread worker([&] {
    setup();
    sequence(f + 9);
    if (emu::launch_count() != 3 || p1::emu_rounding != 0) std::exit(3);
  });
  worker.join();
  launch(f[7]);  // Parent must still see 1.
  p1::emu_rounding = 0;
  launch(f[8]);
  if (emu::launch_count() != 7) return 4;
  return std::fwrite(f, sizeof f, 1, stdout) == 1 ? 0 : 5;
}

int zero() {
  Frame f[8]{};
  for (int mode = 0; mode != 2; ++mode) {
    p1::emu_rounding = mode;
    for (unsigned mask = 0; mask < 4; ++mask) {
      emu::run_grid(1, 32, 0, [&] {
        const unsigned l = threadIdx.x;
        const uint32_t a[4] = {}, b[2] = {};
        // High selectors, row 10 in half 0 and column 5 in half 1.
        const uint32_t sa = (mask & 1) && l == 11 ? 0x7fff7f7fu : 0x7f7f7f7fu;
        const uint32_t sb = (mask & 2) && l == 23 ? 0xff7f7f7fu : 0x7f7f7f7fu;
        float* c = f[4 * mode + mask].c[l];
        for (unsigned r = 0; r < 4; ++r) c[r] = 1.0f + (4 * l + r + 1) / 256.0f;
        p1::mma_mxf4_fragments<2, 1, 2, 3>(c, a, b, sa, sb);
      });
    }
  }
  if (emu::launch_count() != 8) return 6;
  return std::fwrite(f, sizeof f, 1, stdout) == 1 ? 0 : 7;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  setup();
  const char* name = argv[1];
  if (!std::strcmp(name, "ties")) return ties();
  if (!std::strcmp(name, "zero")) return zero();
  return refusals(name);
}
