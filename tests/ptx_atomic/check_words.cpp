// SPDX-License-Identifier: Apache-2.0
// Independent pairs of 64-bit words. No 128-bit type or emulator headers.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct W { uint64_t lo, hi; };
static bool operator==(W a, W b) { return a.lo == b.lo && a.hi == b.hi; }
static void need(bool ok, const char* message) {
  if (ok) return;
  fprintf(stderr, "%s\n", message);
  std::exit(1);
}
static FILE* file(const char* name, const char* mode) {
  FILE* f = fopen(name, mode);
  need(f, name);
  return f;
}
static void finish(FILE* f) {
  need(fgetc(f) == EOF && !ferror(f) && !fclose(f), "extra or unreadable records");
}
template <int n>
static void read_words(FILE* f, W (&v)[n]) {
  need(fread(v, sizeof(W), n, f) == n, "short input");
}

static void ordered(bool wrong) {
  FILE* src = file("atomic.in", "rb");
  FILE* dst = file("atomic.out", "rb");
  unsigned low = 0, high = 0, failures = 0, swapped = 0;
  for (unsigned i = 0; i < 16384; ++i) {
    W x[6];
    read_words(src, x);
    const auto init = x[0], a = x[2], b = x[3], c = x[4];
    const W left{init.lo ^ 0x71a5194c02a655efull, init.hi}, right{~init.lo, ~init.hi};
    const W last = x[5] == c ? a : c;
    const W selected = x[1] == init ? a : init;
    low += x[1].lo == init.lo && x[1].hi != init.hi;
    high += x[1].hi == init.hi && x[1].lo != init.lo;
    for (unsigned j = 0; j < 44; ++j) {
      W w[7];
      read_words(dst, w);
      W prior = selected, current = b;
      if (wrong && j == 0) prior = init.lo == x[1].lo ? a : init;
      if (wrong && j == 1) current = {b.hi, b.lo};
      failures += !(prior == selected);
      swapped += !(current == b);
      const W after = current == b ? c : current;
      const W actual_last = x[5] == after ? a : after;
      need(w[0] == init && w[1] == prior && w[2] == current && w[3] == after && w[4] == actual_last, "update or return");
      need(w[5] == left && w[6] == right, "touched a neighbor");
    }
    W scratch[3];
    read_words(dst, scratch);
    need(scratch[0] == left && scratch[1] == last && scratch[2] == right, "scratch guard");
  }
  finish(src);
  finish(dst);
  need(low == 4096 && high == 4096, "missing half-match case");
  if (wrong) need(failures && swapped, "ineffective control");
  printf("720896 chains, %u low-only and %u high-only input matches, %u half and %u reversed differences\n",
         low, high, failures, swapped);
}

static void contended() {
  FILE* src = file("history.in", "rb");
  FILE* dst = file("history.out", "rb");
  FILE* normalized = file("normalized.out", "wb");
  unsigned other = 0, paths = 0;
  for (unsigned i = 0; i < 1536; ++i) {
    W x[130], w[259];
    read_words(src, x);
    read_words(dst, w);
    need(!(x[0] == x[1]), "non-distinct update");
    const W guard{0xa5a5a5a5a5a5a5a5ull, 0xa5a5a5a5a5a5a5a5ull};
    need(w[256] == x[1] && w[258] == (i % 2 ? guard : w[257]), "bad phase result");
    W canonical[258];
    unsigned first = 0, later = 1;
    for (unsigned j = 0; j != 128; ++j) {
      if (w[j] == x[0]) {
        ++first;
        canonical[0] = w[j];
      } else {
        need(later < 128, "no CAS winner");
        canonical[later++] = w[j];
      }
      need(w[j] == x[0] || w[j] == x[1], "torn compare");
      need(!(x[j+2] == x[1]), "tag aliases starting state");
      for (unsigned k = 0; k < j; ++k) need(!(x[j+2] == x[k+2]), "duplicate tag");
    }
    need(first == 1, "CAS winner count");
    other += !(w[0] == x[0]);
    W tail = w[257];
    bool used[128] = {};
    for (unsigned k = 0; k != 128; ++k) {
      unsigned j = 0;
      while (j != 128 && !(tail == x[j+2])) ++j;
      need(j < 128 && !used[j], "exchange chain");
      used[j] = true;
      canonical[129+j] = tail;
      paths += j != 127 - k;
      tail = w[128+j];
    }
    need(tail == x[1], "chain did not start at the successful CAS");
    // All return values have now been verified. Store the validated old
    // words as a multiset in the corresponding input's tag order.
    canonical[128] = tail;
    canonical[257] = w[256];
    need(fwrite(canonical, sizeof(W), 258, normalized) == 258, "short write");
  }
  finish(src);
  finish(dst);
  need(!fclose(normalized), "bad normalized stream");
  printf("1536 valid chains of 128 lanes, %u nonzero CAS winners, %u exchange positions outside lane order\n", other, paths);
}
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  if (!strcmp(argv[1], "ordered")) ordered(false);
  else if (!strcmp(argv[1], "fault")) ordered(true);
  else if (!strcmp(argv[1], "contended")) contended();
  else return 2;
}
