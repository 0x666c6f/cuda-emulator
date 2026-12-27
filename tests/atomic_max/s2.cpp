// SPDX-License-Identifier: Apache-2.0 AND MIT
// MXFP4-S2 layout derived from spark.cu, Copyright (c) 2026 André Ginja. See NOTICE.
#include <algorithm>
#include <cstdio>
#include <cstring>

#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_ATOMIC_OR_U32
#define SPARKPLUG_EMU_ATOMIC_MAX_U32
#include "ptx_traps.h"
#include "common.cuh"
#include "cuda_builtins.h"
#include "../../adapters/sparkplug/s2_shared.h"
#include "k08_s2.cuh"

namespace {
using namespace s2;
#include "storage.inc"

constexpr unsigned records = 3, guard = 128;
static_assert(kFarWords == 128 && 8 * kFarWords == s2_pack_bytes);
static_assert(kPlane == 98304 && kRecord == 3342336 && kCodes == 1572864);
alignas(128) uint8_t input[guard + records * kRecord + guard];
alignas(128) uint8_t image[guard + records * kPlane + guard];
alignas(128) uint32_t alternate[1280];

void verify_guards(const uint8_t* buf, size_t size) {
  for (size_t i = 0; i < guard; ++i)
    if (buf[i] != 0xa5 || buf[size - 1 - i] != 0xa5) emu::stop("buffer guard");
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const char* mode = argv[1];
  bind_s2_shared();
  if (!strcmp(mode, "wrong")) emu::shared_region(alternate, sizeof alternate);
  if (!strcmp(mode, "short")) emu::shared_region(smem, sizeof smem - 1);
  require_s2_shared();
  const bool flip = !strcmp(mode, "flip");
  if (!flip && strcmp(mode, "normal")) return 2;

  constexpr size_t bytes = records * kRecord;
  memset(input, 0xa5, sizeof input);
  memset(image, 0xa5, sizeof image);
  auto* base = input + guard;
  if (fread(base, 1, bytes, stdin) != bytes || fgetc(stdin) != EOF || ferror(stdin)) return 2;
  const std::vector<uint8_t> original(base, base + bytes);
  uint32_t counts[6] = {17, 0, 0, 0, 0, 23};
  PackP p{base + kCodes, base + kCodes + kPlane + kCodes, kRecord, image + guard, kPlane, counts + 1};
  memset(p.image, 0, records * kPlane);
  emu::weights(base, bytes);
  emu::B.rng = 133;
  emu::run_grid(records, 256, s2_pack_bytes, [&] { k_s2_pack(p); });
  // Last byte of the final in-capacity W1 overflow row of record one.
  if (flip) p.image[kPlane + kOver + kOverRows * kG1 - 1] ^= 1;
  require_s2_shared();
  emu::run_grid(records, 256, 0, [&] { k_s2_check(p); });

  verify_guards(input, sizeof input);
  verify_guards(image, sizeof image);
  if (counts[0] != 17 || counts[5] != 23 || memcmp(base, original.data(), bytes)) return 1;
  if (fwrite(p.count, 1, 16, stdout) != 16 || fwrite(p.image, kPlane, records, stdout) != records) return 1;
  return fflush(stdout) == 0 ? 0 : 1;
}
