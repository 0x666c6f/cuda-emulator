#include <stdio.h>
#include <string.h>

#include "source.h"

constexpr int kColumns = 24, kThreads = kBlocks * kBlock;
static uint64_t fnv(const void* p, size_t bytes, uint64_t h) {
  for (size_t i = 0; i < bytes; i += 4) {
    uint32_t w;
    memcpy(&w, (const char*)p + i, 4);
    h = (h ^ w) * 0x100000001B3;
  }
  return h;
}
#define NAME(name, T, value) "any " #name, "all " #name, "predicate " #name,
static const char* const kNames[] = {TYPES(NAME)};
// the digest of the input and the kernel, then for each column its name in 20 bytes, number, threads, the words and a hash of these
static bool answers(const unsigned* out) {
  const auto put = [](const void* p, size_t n) { return fwrite(p, 1, n, stdout) == n; };
  bool ok = put("MATCAP01", 8) && put(kSource, 32);
  for (uint32_t d = 0; d < kColumns; d++) {
    struct { char name[20]; uint32_t number, threads; } h = {{}, d, kThreads};
    memcpy(h.name, kNames[d], strlen(kNames[d]));
    const uint64_t sum = fnv(out + size_t(d) * kThreads, 4 * kThreads, fnv(&h, sizeof h, 0xCBF29CE484222325));
    ok = ok && put(&h, sizeof h) && put(out + size_t(d) * kThreads, 4 * kThreads) && put(&sum, 8);
  }
  return ok && !fflush(stdout);
}
static bool input(const char* path, word_t* words, unsigned* masks) {
  FILE* f = fopen(path, "rb");
  const bool ok = f && fread(words, 8, kThreads, f) == kThreads && fread(masks, 4, kThreads, f) == kThreads && fgetc(f) == EOF;
  if (f) fclose(f);
  return ok;
}
