// Manual CPU probe. The generated includes are byte slices of the pinned prototype.
#include <cmath>
#include <math.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_emu.h>
#include "api.h"
#include "e4m3_pack.h"
#include "p1_linear.h"

namespace {
int signs = -1;
unsigned seen = 0, pairs = 0, launches = 0;

uint32_t convert(float lo, float hi) {
  ++pairs;
  if (!std::isnan(lo) && !std::isnan(hi)) return k04_e4m3::pack(lo, hi);
  // Only for the two exceptional words of the 96-block quantization case.
  // Enumerate all four assignments. No other instruction reads the stored codes.
  unsigned bit;
  if (blockIdx.x == 5 && threadIdx.x == 3 && !std::isnan(lo) && std::isnan(hi)) bit = 1;
  else if (blockIdx.x == 9 && threadIdx.x == 215 && std::isnan(lo) && !std::isnan(hi)) bit = 2;
  else emu::stop("unexpected nonfinite word");
  if (signs < 0) emu::stop(bit == 1 ? "unresolved sign row 5" : "unresolved sign row 9");
  if (seen & bit) emu::stop("repeated exceptional word");
  seen |= bit;
  const uint32_t nan = (signs & bit) ? 0xff : 0x7f;
  return bit == 1 ? k04_e4m3::code(lo) | (nan << 8) : nan | (k04_e4m3::code(hi) << 8);
}
}  // namespace

// Select the one plain asm at mxf8.cuh:281. The other three are asm volatile
// and retain the adapter's no_instruction trap. The entire header is hash checked.
#undef asm
#define asm(...) static_assert(__LINE__ == 281); r = convert(lo, hi)
#define __CUDACC__ 1
#define __CUDA_ARCH_SPECIFIC__ 1210
#include "mxf8.cuh"
static_assert(P8_HAS_MXF8 == 1);
#undef __CUDA_ARCH_SPECIFIC__
#undef __CUDACC__
#undef asm
#undef volatile

#include "inputs.inc"
#include "kernels.inc"
#undef spk_launch
#define spk_launch(rt, fn, grid, block, bytes, arg) do { \
  if (++launches != 1 || (grid) != 96 || (block) != 256 || (bytes) != 0) emu::stop("unexpected grid"); \
  emu::launch(rt, fn, grid, block, bytes, arg); \
} while (0)
#include "launcher.inc"

static bool send(const void* p, size_t n) { return fwrite(p, 1, n, stdout) == n; }

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  emu::require_build();
  alignas(128) static thread_local uint32_t guard[1024];
  emu::shared_region(guard, sizeof guard);  // Both launches request zero dynamic bytes.
  emu::B.rng = strtoul(argv[2], nullptr, 10);
  const char* mode = argv[1];
  if (!strcmp(mode, "inputs")) {
    auto v = floats();
    auto x = rows96();
    return !(send(v.data(), v.size() * 4) && send(x.data(), x.size() * 2));
  }
  if (!strcmp(mode, "pairs")) {
    const auto v = floats(), before = v;
    const unsigned n = v.size() / 2;
    std::vector<uint16_t> out(n + 64, 0xa5a5);
    emu::launch(nullptr, k_probe_cvt, (n + 255u) / 256u, 256, 0, v.data(), out.data() + 32, n);
    if (pairs != n || memcmp(v.data(), before.data(), v.size() * 4)) return 3;
    return !send(out.data(), out.size() * 2);
  }
  if (!strcmp(mode, "strict")) signs = -1;
  else if (strlen(mode) == 1 && *mode >= '0' && *mode <= '3') signs = *mode - '0';
  else if (strcmp(mode, "invalid")) return 2;
  auto x = rows96();
  alignas(64) uint32_t input[96 * 224];
  memcpy(input, x.data(), sizeof input);
  alignas(64) uint8_t buf[96 * 464 + 128];
  memset(buf, 0xa5, sizeof buf);
  auto q = buf + 64;
  auto rt = emu::runtime(16);
  if (!strcmp(mode, "invalid")) {
    if (spk_p1_mxf8_quant(rt, input, 96, 416, q) != SPK_E_INVALID ||
        spk_p1_mxf8_quant(rt, input, 0, 448, q) != SPK_E_INVALID ||
        spk_p1_mxf8_quant(rt, input + 1, 96, 448, q) != SPK_E_INVALID ||
        spk_p1_mxf8_quant(rt, input, 96, 448, q + 1) != SPK_E_INVALID ||
        launches || pairs || memcmp(input, x.data(), sizeof input)) return 4;
    for (auto v : buf) if (v != 0xa5) return 5;
    return 0;
  }
  if (spk_p1_mxf8_quant(rt, input, 96, 448, q) != SPK_OK || launches != 1 || pairs != 96 * 224 ||
      seen != 3 || memcmp(input, x.data(), sizeof input)) return 6;
  return !send(buf, sizeof buf);
}
