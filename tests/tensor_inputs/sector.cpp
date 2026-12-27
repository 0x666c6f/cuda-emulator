// Optional probe. check_sector.py supplies the pinned consumer function.
#include <array>
#include <cstdio>
#include <cstring>

#define SPARKPLUG_EMU_MAKE_UINT4
#include "api.h"
#include "cuda_builtins.h"
#include "tensor_inputs.h"

namespace {
constexpr unsigned max_bytes = 32 * 528;
alignas(128) std::array<uint8_t, max_bytes + 256> storage;
alignas(128) uint32_t rows[max_bytes / 4 + 8 + 4096 / 4];
std::array<unsigned, sizeof(storage) / 16> reads;
constexpr uint64_t marker = 0xa57e000000000001ull;

uint4 spk_ld_gather16(const void* ptr, uint64_t policy) {
  if (policy != marker) emu::stop("unexpected gather marker");
  uint4 v = emu::tensor_inputs::gather16(storage.data(), storage.size(), ptr);
  ++reads[(reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(storage.data())) / 16];
  return v;
}

#include <kv_rows_by_sector.inc>

bool check(unsigned hd, unsigned offset, unsigned pattern) {
  const unsigned bytes = 2 * hd + 8 * ((hd + 127) / 128);
  const unsigned size = 32 * bytes;
  const auto* kv = storage.data() + offset;
  int32_t positions[32];
  decltype(reads) expected_reads = {};
  std::array<uint8_t, max_bytes> expected = {};
  for (int i = 0; i < 32; ++i) {
    // All rows in reverse, duplicate selections with holes, or no rows.
    const int s = pattern == 0 ? 31 - i : pattern == 1 && i % 3 ? (i * 7) % 13 : -1;
    positions[i] = s;
    if (s < 0) continue;
    memcpy(expected.data() + i * bytes, kv + s * bytes, bytes);
    const unsigned start = offset + s * bytes;
    for (unsigned piece = start / 16; piece <= (start + bytes - 1) / 16; ++piece) ++expected_reads[piece];
  }
  reads.fill(0);
  emu::run_grid(1, 256, size + 32, [&] {
    kv_rows_by_sector(rows + 4, positions, kv, bytes, threadIdx.x / 32, threadIdx.x % 32, marker);
  });
  for (int i = 0; i < 4; ++i)
    if (rows[i] != 0xcdcdcdcdu || rows[4 + size / 4 + i] != 0xcdcdcdcdu) return false;
  return reads == expected_reads && memcmp(rows + 4, expected.data(), size) == 0;
}
}  // namespace

int main() {
  emu::require_build();
  emu::shared_region(rows, sizeof rows);
  uint32_t state = 0x739ab423u;
  for (auto& byte : storage) {
    state = state * 1664525u + 1013904223u;
    byte = uint8_t(state >> 24);
  }
  const auto original = storage;
  unsigned cases = 0;
  for (unsigned hd = 32; hd <= 256; hd += 32) {
    for (unsigned offset = 0; offset < 128; offset += 4) {
      for (unsigned pattern = 0; pattern < 3; ++pattern) {
        if (!check(hd, offset, pattern) || storage != original) {
          fprintf(stderr, "sector mismatch hd=%u offset=%u pattern=%u\n", hd, offset, pattern);
          return 1;
        }
        ++cases;
      }
    }
  }
  printf("%u sector cases, %u rows, output guards and per-piece read counts matched\n", cases, cases * 32);
  return 0;
}
