// The input, the same for both builds, and the output.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "capture.h"

constexpr int kCases = 1001, kBlocks = 16, kBlock = 128, kThreads = kBlocks * kBlock;
// The kernel of the clusters: 8 blocks in two clusters of 2 x 1 x 2, and 8 blocks without a cluster dimension.
constexpr int kHalf = kThreads / 2;

static void inputs(unsigned long long* in) {
  static const unsigned long long w[24] = {0, 1, ~0ull, 0x8000000000000000, 0x7ff0000000000000, 0xfff0000000000000, 0x7ff0000000000001, 0xfff8000000000123, 0x3ff0000000000000, 0x000fffffffffffff, 0x7fefffffffffffff,
                                           0x7f8000007f800000, 0xff800000ff800000, 0x7f8000017fa00001, 0xffc00000ffc00000, 0x3f8000003f800000, 0x0080000000800000, 0x007fffff807fffff, 0x7f7fffff7f7fffff,
                                           0x7c007c007c007c00, 0xfc00fc00fc00fc00, 0x7c017d017e01fc01, 0x3c0004000001bc00, 0x7bff03ff83ff8001};
  uint64_t s = 20261229;
  for (int t = 0; t < kThreads; t++) {
    for (int k = 0; k < 4; k++) {
      s = s * 6364136223846793005u + 1442695040888963407u;
      const uint64_t r = (s ^ s >> 29) * 0x9e3779b97f4a7c15u;
      in[4 * t + k] = t < 576 && k < 3 ? w[k == 0 ? t / 24 : k == 1 ? t % 24 : r >> 40 & 1 ? r % 24 : (t * 7 + t / 24) % 24] : r;
    }
    // Numbers that are near each other, so that sums cancel and products stay in range: every fourth thread behind the special ones.
    if (t >= 576 && t % 4 == 0) in[4 * t + 1] = in[4 * t] ^ (in[4 * t + 1] & 0x800f000f800f000f), in[4 * t + 2] = in[4 * t] ^ (in[4 * t + 2] & 0x8000800380008003);
    // FP32 numbers in the range of FP16, twice in a word: as FP64 that is the range of FP32. And FP64 numbers in the range of FP16.
    for (int k = 0; k < 3 && t >= 576; k++) {
      unsigned long long& v = in[4 * t + k];
      if (t % 4 == 1) v = (v & 0x807fffff807fffff) | (112 + (v >> 23 & 31)) << 23 | (112 + (v >> 55 & 31)) << 55;
      if (t % 4 == 2) v = (v & 0x800fffffffffffff) | (1003 + (v >> 52 & 31)) << 52;
    }
  }
}

// The file of answers, which capture.py reads and describes.
static uint64_t fnv(const void* p, size_t bytes, uint64_t h = 0xCBF29CE484222325) {
  for (size_t i = 0; i < bytes; i += 8) {
    uint64_t w;
    memcpy(&w, (const char*)p + i, 8);
    h = (h ^ w) * 0x100000001B3;
  }
  return h;
}
static bool put(const void* p, size_t bytes) { return fwrite(p, 1, bytes, stdout) == bytes; }
static bool answers(const unsigned long long* in, const unsigned long long* out) {
  static_assert(sizeof kColumns == kCases, "capture.h is of other declarations");
  static uint64_t hashes[kCases];
  const uint32_t size[2] = {kCases, kThreads};
  const uint64_t given = fnv(in, 32 * size_t(kThreads));
  bool ok = put("EMUCAP01", 8) && put(size, 8) && put(kSource, 32) && put(&given, 8);
  for (uint32_t i = 0; i < kCases; i++) {
    uint32_t head[4] = {0, i, kColumns[i], kThreads};
    memcpy(head, "CASE", 4);
    const void* words = out + size_t(2) * i * kThreads;
    const size_t bytes = size_t(8) * kColumns[i] * kThreads;
    hashes[i] = fnv(words, bytes, fnv(head, sizeof head));
    ok = ok && put(head, sizeof head) && put(words, bytes) && put(&hashes[i], 8);
  }
  uint32_t end[2] = {0, kCases};
  memcpy(end, "DONE", 4);
  const uint64_t all = fnv(hashes, sizeof hashes);
  return ok && put(end, 8) && put(&all, 8) && !fflush(stdout);
}
