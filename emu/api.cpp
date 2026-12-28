/* api.cpp — the layout this library was built with. */
#define CUDA_EMU_NO_KERNEL
#include "api.h"

extern "C" uint32_t cuda_emulator_layout(uint32_t* words, uint32_t n) {
  constexpr uint32_t have = sizeof emu::kLayout / sizeof emu::kLayout[0];
  for (uint32_t i = 0; i < n && i < have; i++) words[i] = emu::kLayout[i];
  return have;
}
