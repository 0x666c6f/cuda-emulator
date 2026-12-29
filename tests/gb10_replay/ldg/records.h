// The input and the file of answers, the same for both builds. capture.py works both out again on its own.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "source.h"

constexpr int kBlocks = 8, kBlock = 128, kThreads = kBlocks * kBlock;

// Component j of an array: first special numbers of its width, then words of a fixed sequence. 23 are prime to the step between two lanes, so neighbors differ.
static uint64_t component(uint32_t j, int bytes) {
  static const uint16_t s16[23] = {0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x3c00, 0xbc00, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7c01, 0xfc01, 0x7e00, 0xfe01, 0x7fff, 0x007f, 0x0080, 0x7f80, 0xff80, 0x7f81, 0xffc1};
  static const uint32_t s32[23] = {0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007fffff, 0x807fffff, 0x00800000, 0x80800000, 0x3f800000, 0xbf800000, 0x7f7fffff, 0xff7fffff,
                                   0x7f800000, 0xff800000, 0x7f800001, 0xff800001, 0x7fc00000, 0xffc00000, 0x7fffffff, 0xffffffff, 0x7fa12345, 0xffc54321, 0x01020304};
  static const uint64_t s64[23] = {0, 0x8000000000000000, 1, 0x8000000000000001, 0x000fffffffffffff, 0x800fffffffffffff, 0x0010000000000000, 0x8010000000000000, 0x3ff0000000000000, 0xbff0000000000000, 0x7fefffffffffffff,
                                   0xffefffffffffffff, 0x7ff0000000000000, 0xfff0000000000000, 0x7ff0000000000001, 0xfff0000000000001, 0x7ff8000000000000, 0xfff8000000000000, 0x7fffffffffffffff, 0xffffffffffffffff,
                                   0x7ff4000012345678, 0xfff8000087654321, 0x0102030405060708};
  if (bytes == 1) return (j * 167 + 13) & 255;  // all 256 codes in turn
  if (j < 92) {
    const uint32_t k = (j + j / 23) % 23;
    return bytes == 2 ? s16[k] : bytes == 4 ? s32[k] : s64[k];
  }
  uint64_t v = (j + 1) * 0x9e3779b97f4a7c15u;
  v = (v ^ v >> 30) * 0xbf58476d1ce4e5b9u;
  v = (v ^ v >> 27) * 0x94d049bb133111ebu;
  return (v ^ v >> 31) >> (64 - 8 * bytes);
}
static void inputs(void* to, int n, int bytes) {
  for (int j = 0; j < n * kThreads; j++) {
    const uint64_t v = component(j, bytes);
    memcpy((char*)to + size_t(j) * bytes, &v, bytes);  // little end first, as on both machines
  }
}

static bool put(const void* p, size_t n) { return fwrite(p, 1, n, stdout) == n; }
static uint64_t fnv(const void* p, size_t n, uint64_t h) {
  for (size_t i = 0; i < n; i++) h = (h ^ ((const unsigned char*)p)[i]) * 0x100000001B3;
  return h;
}
static uint64_t sums = 0xCBF29CE484222325;
static uint32_t records = 0;
static bool head() {
  const uint32_t threads = kThreads;
  return put("LDGCAP01", 8) && put(kSource, 32) && put(&threads, 4);
}
#ifndef OMIT
#define OMIT -1
#endif
// name in 12 bytes, number, bytes of an element, threads, the elements by thread, and a hash of all of it
static bool record(const char* name, uint32_t number, uint32_t size, const void* out) {
  if (int(number) == OMIT) return true;  // a control
  struct { char mark[4], name[12]; uint32_t number, size, threads; } h = {{'L', 'O', 'A', 'D'}, {}, number, size, kThreads};
  memcpy(h.name, name, strlen(name));
  const uint64_t sum = fnv(out, size_t(size) * kThreads, fnv(&h, sizeof h, 0xCBF29CE484222325));
  sums = fnv(&sum, 8, sums), records++;
  return put(&h, sizeof h) && put(out, size_t(size) * kThreads) && put(&sum, 8);
}
static bool end() { return put("DONE", 4) && put(&records, 4) && put(&sums, 8) && !fflush(stdout); }
