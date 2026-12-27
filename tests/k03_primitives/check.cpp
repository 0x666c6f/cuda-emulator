// The opt-ins SPARKPLUG_EMU_INT_AS_FLOAT and SPARKPLUG_EMU_TRAP against literal words.
#include <cstdio>
#include <cstring>
#include <type_traits>

#define SPARKPLUG_EMU_INT_AS_FLOAT
#define SPARKPLUG_EMU_TRAP
#include "cuda_builtins.h"

// The signatures of CUDA's crt/device_functions.h.
static_assert(std::is_same_v<decltype(&__int_as_float), float (*)(int)>);
static_assert(std::is_same_v<decltype(&__trap), void (*)()>);

namespace {
alignas(128) uint8_t region[8192]; // a launch wants a guard behind its shared memory, also when it uses none

uint32_t word(float v) {
  uint32_t w;
  std::memcpy(&w, &v, sizeof w);
  return w;
}

bool values() {
  struct Value {
    int from;
    float to;
  };
  // k03_batch.cu adds an integer to the bits of 1.5 * 2^23 and reads the sum as a float.
  const Value numbers[] = {
      {0x3f800000, 1.0f},           {-0x40800000, -1.0f},          {0x00000001, 0x1p-149f},
      {0x7f7fffff, 0x1.fffffep127f}, {0x4b400000, 12582912.0f},     {0x4b400000 + 1, 12582913.0f},
      {0x4b400000 - 1, 12582911.0f}, {0x4b400000 - 4194304, 0x1p23f}, {0x4b400000 + 4194303, 16777215.0f},
  };
  // Zeros and NaNs, where == says nothing about the bits: the word has to come back.
  const uint32_t words[] = {0x00000000u, 0x80000000u, 0x807fffffu, 0x7f800000u, 0xff800000u, 0x7fc00000u,
                            0x7fffffffu, 0xffffffffu, 0x7f800001u, 0xffa12345u};
  bool ok = true;
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 7) return;
    unsigned i = 0;
    for (const Value& v : numbers) {
      const float got = __int_as_float(v.from);
      if (ok && got != v.to) std::fprintf(stderr, "number %u: %a, not %a\n", i, got, v.to), ok = false;
      i++;
    }
    for (uint32_t w : words) {
      const uint32_t got = word(__int_as_float(w)); // unsigned converts, as in CUDA's math_constants.h
      if (ok && got != w) std::fprintf(stderr, "word %08x: %08x\n", w, got), ok = false;
    }
  });
  return ok;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  emu::shared_region(region, sizeof region);
  if (!std::strcmp(argv[1], "int_as_float")) return values() ? 0 : 1;
  if (!std::strcmp(argv[1], "trap_host")) __trap();
  if (!std::strcmp(argv[1], "trap_kernel"))
    emu::run_grid(2, 64, 0, [] {
      if (blockIdx.x == 1 && threadIdx.x == 39) __trap();
    });
  std::fprintf(stderr, "went on\n");
  return 2;
}
