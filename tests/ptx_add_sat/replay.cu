// SPDX-License-Identifier: Apache-2.0
// replay.cu IN OUT: the six add.sat statements of libcu++ 3.5.0 (cuda/std/__numeric/saturating_add.h),
// with the same operand casts as cuda::std::saturating_add, in the column order of capture.cu.
// -DMUTANT swaps the signedness of the s32 and s8x4 statements to prove that the replay notices.
#include <cstdint>
#include <cstdio>
#include <vector>
#include "cuda_builtins.h"
#include "ptx_traps.h"

static uint32_t s32(int32_t x, int32_t y) {
  int32_t r;
#ifdef MUTANT
  asm("add.sat.u32 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(y));
#else
  asm("add.sat.s32 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(y));
#endif
  return uint32_t(r);
}
static uint32_t u32(uint32_t x, uint32_t y) {
  uint32_t r;
  asm("add.sat.u32 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(y));
  return r;
}
static uint32_t s8(int8_t x, int8_t y) {
  uint32_t r;
#ifdef MUTANT
  asm("add.sat.u8x4 %0, %1, %2;" : "=r"(r) : "r"(static_cast<uint32_t>(x)), "r"(static_cast<uint32_t>(y)));
#else
  asm("add.sat.s8x4 %0, %1, %2;" : "=r"(r) : "r"(static_cast<uint32_t>(x)), "r"(static_cast<uint32_t>(y)));
#endif
  return uint8_t(static_cast<int8_t>(r));
}
static uint32_t u8(uint8_t x, uint8_t y) {
  uint32_t r;
  asm("add.sat.u8x4 %0, %1, %2;" : "=r"(r) : "r"(uint32_t{x}), "r"(uint32_t{y}));
  return static_cast<uint8_t>(r);
}
static uint32_t s16(int16_t x, int16_t y) {
  uint32_t r;
  asm("add.sat.s16x2 %0, %1, %2;" : "=r"(r) : "r"(static_cast<uint32_t>(x)), "r"(static_cast<uint32_t>(y)));
  return uint16_t(static_cast<int16_t>(r));
}
static uint32_t u16(uint16_t x, uint16_t y) {
  uint32_t r;
  asm("add.sat.u16x2 %0, %1, %2;" : "=r"(r) : "r"(uint32_t{x}), "r"(uint32_t{y}));
  return static_cast<uint16_t>(r);
}

// cuda::add_overflow of libcu++ for uint32_t: the carry-out comes from immediates, `addc.u32 %1, 0, 0;`.
static uint32_t carry(uint32_t x, uint32_t y, uint32_t& sum) {
  int overflow;
  asm("add.cc.u32 %0, %2, %3;"
      "addc.u32 %1, 0, 0;"
      : "=r"(sum), "=r"(overflow)
      : "r"(x), "r"(y));
  return uint32_t(overflow);
}

int main(int argc, char** argv) {
  FILE* f = argc == 3 ? std::fopen(argv[1], "rb") : nullptr;
  if (!f) return 1;
  std::vector<uint32_t> in;
  uint32_t w;
  while (std::fread(&w, 4, 1, f) == 1) in.push_back(w);
  std::fclose(f);
  const size_t n = in.size() / 2;
  std::vector<uint32_t> out(6 * n);
  for (size_t i = 0; i < n; ++i) {
    const uint32_t a = in[2 * i], b = in[2 * i + 1];
    out[0 * n + i] = s32(int32_t(a), int32_t(b));
    out[1 * n + i] = u32(a, b);
    out[2 * n + i] = s8(int8_t(a), int8_t(b));
    out[3 * n + i] = u8(uint8_t(a), uint8_t(b));
    out[4 * n + i] = s16(int16_t(a), int16_t(b));
    out[5 * n + i] = u16(uint16_t(a), uint16_t(b));
  }
  std::vector<uint32_t> sums(2 * n);
  for (size_t i = 0; i < n; ++i) sums[2 * i + 1] = carry(in[2 * i], in[2 * i + 1], sums[2 * i]);
  FILE* o = std::fopen(argv[2], "wb");
  if (!o || std::fwrite(out.data(), 4, out.size(), o) != out.size() || std::fclose(o)) return 1;
  FILE* c = std::fopen("carry.bin", "wb");
  return !c || std::fwrite(sums.data(), 4, sums.size(), c) != sums.size() || std::fclose(c);
}
