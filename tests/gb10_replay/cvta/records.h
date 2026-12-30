#include <stdio.h>
#include <string.h>
// launches: kernel with variables or not, blocks, threads of a block, bytes of shared memory
struct Launch { int variables, blocks, block, bytes; };
static const Launch kLaunches[] = {{1, 1, 32, 16}, {1, 6, 96, 1000}, {1, 5, 256, 40000}, {0, 1, 64, 1}, {0, 7, 96, 4096}, {0, 4, 32, 48000}};
constexpr int kMost = 5 * 256;
constexpr unsigned long long kEmpty = 0xEEEEEEEEEEEEEEEE;
static bool put(const void* p, size_t n) { return fwrite(p, 1, n, stdout) == n; }
// head of a launch, its offsets, then its bases
static bool record(int number, const Launch& l, const unsigned long long* offsets, const unsigned long long* bases) {
  const int head[8] = {0x41545643, number, l.variables, l.blocks, l.block, l.bytes, OBJECTS, COLUMNS};
  return put(head, sizeof head) && put(offsets, sizeof *offsets * OBJECTS * COLUMNS * l.blocks * l.block) && put(bases, sizeof *bases * OBJECTS * l.blocks);
}
