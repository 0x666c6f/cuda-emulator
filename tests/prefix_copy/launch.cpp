/* Copies a prefix and the suffix behind it out of one 40-token sequence, on the standalone emulator.
 * Reads the whole arena, runs one grid, writes the whole arena. It knows no expected bytes. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "api.h"
#include "cuda_builtins.h"

namespace {
constexpr uint32_t kTokens = 40, kBlocks = 2, kThreads = 32;
/* In words: a guard of 16 before, between and behind three slots of 40. */
constexpr uint32_t kSequence = 16, kPrefix = 72, kSuffix = 128, kArena = 184;
alignas(128) thread_local uint8_t shared[4096]; /* none is used; the emulator guards these bytes */

/* Each thread has one place in both slices. 24 of the 64 threads have none. */
__global__ void split_copy(const uint32_t* tokens, uint32_t* prefix, uint32_t* suffix, uint32_t split, uint32_t from) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < split) prefix[i] = tokens[i];
  if (i < kTokens - split) suffix[i] = tokens[from + i];
}

int fail(const char* reason) {
  fprintf(stderr, "prefix_copy: %s\n", reason);
  return 2;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return fail("expected SPLIT MODE");
  uint32_t split = 0;
  if (!strcmp(argv[1], "1")) split = 1;
  if (!strcmp(argv[1], "17")) split = 17;
  if (!strcmp(argv[1], "39")) split = 39;
  if (!split) return fail("unknown split");
  const bool early = !strcmp(argv[2], "early");
  if (!early && strcmp(argv[2], "clean")) return fail("unknown mode");

  uint32_t arena[kArena];
  if (fread(arena, 1, sizeof arena, stdin) != sizeof arena || fgetc(stdin) != EOF || ferror(stdin))
    return fail("invalid input length or read error");

  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  /* The fault: the suffix is read from one token too early. Every read stays inside the sequence. */
  emu::run_grid(kBlocks, kThreads, 0, [&] {
    split_copy(arena + kSequence, arena + kPrefix, arena + kSuffix, split, early ? split - 1 : split);
  });

  if (fwrite(arena, 1, sizeof arena, stdout) != sizeof arena || fflush(stdout) != 0) return fail("write error");
  return 0;
}
