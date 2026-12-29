// SPDX-License-Identifier: Apache-2.0
// host CASES OP > words      kernel.h in the emulator, or with -DREFERENCE in reference.h
#include <stdio.h>
#include <stdlib.h>

#include <vector>
#ifdef REFERENCE
#include "reference.h"
#define LAUNCH(blocks, ...) reference::launch(blocks, [&] { __VA_ARGS__; })
#else
#define CUDA_EMU_ENABLE_ALL_SYNC
#define CUDA_EMU_ENABLE_ANY_SYNC
#define CUDA_EMU_ENABLE_BALLOT_INT
#define CUDA_EMU_ENABLE_MATCH_SYNC
#define CUDA_EMU_ENABLE_UNI_SYNC
#include "cuda_builtins.h"
alignas(16) static uint8_t region[8192];
#define LAUNCH(blocks, ...) emu::shared_region(region, sizeof region), emu::run_grid(blocks, 32, 0, [&] { __VA_ARGS__; })
#endif
#include "kernel.h"

int main(int argc, char** argv) {
  FILE* const f = argc == 3 ? fopen(argv[1], "rb") : nullptr;
  if (!f) return 2;
  std::vector<Case> cases;
  for (Case c; fread(&c, sizeof c, 1, f) == 1;) cases.push_back(c);
  std::vector<uint32_t> out(64 * cases.size(), kUnset);
  const uint32_t op = uint32_t(atoi(argv[2]));
  LAUNCH(uint32_t(cases.size() / kRounds), partial(cases.data(), out.data(), op));
  fwrite(out.data(), 4, out.size(), stdout);
}
