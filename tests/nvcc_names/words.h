// The inputs, and the output of both builds.
#include <stdint.h>
#include <stdio.h>

constexpr int kBlocks = 32, kBlock = 128, kThreads = kBlocks * kBlock, kWords = 2 * kThreads;
#define NAME(name, value) name,
static const char* const kNames[] = {SLOTS(NAME)};
#undef NAME
constexpr int kSlots = sizeof kNames / sizeof *kNames;

// Every pair of 24 words with special numbers of all formats, then words of a fixed sequence.
static void inputs(unsigned long long* in) {
  static const unsigned long long w[24] = {0, 1, ~0ull, 0x8000000000000000, 0x7ff0000000000000, 0xfff0000000000000, 0x7ff0000000000001, 0xfff8000000000123, 0x3ff0000000000000, 0x000fffffffffffff, 0x7fefffffffffffff,
                                           0x7f8000007f800000, 0xff800000ff800000, 0x7f8000017fa00001, 0xffc00000ffc00000, 0x3f8000003f800000, 0x0080000000800000, 0x007fffff807fffff, 0x7f7fffff7f7fffff,
                                           0x7c007c007c007c00, 0xfc00fc00fc00fc00, 0x7c017d017e01fc01, 0x3c0004000001bc00, 0x7bff03ff83ff8001};
  uint64_t s = 20261229;
  for (int k = 0; k < kThreads; k++) {
    for (int j = 0; j < 2; j++) {
      s = s * 6364136223846793005u + 1442695040888963407u;
      in[2 * k + j] = k < 576 ? w[j ? k % 24 : k / 24] : (s ^ s >> 29) * 0x9e3779b97f4a7c15u;
    }
  }
}

static int written(const unsigned long long* out, int sum) {
  for (int s = 0; s < kSlots; s++) {
    fwrite(kNames[s], 1, strlen(kNames[s]) + 1, stdout);
    fwrite(out + s * kThreads, 8, kThreads, stdout);
  }
  const unsigned long long all = sum;
  fwrite("sum", 1, 4, stdout);
  for (int k = 0; k < kThreads; k++) fwrite(&all, 8, 1, stdout);
  return 0;
}
