// SPDX-License-Identifier: Apache-2.0
// The order of the launches and what is printed of each, for program.cu and driver.cpp
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "record.h"

struct Host {
  Record* record;                                    // memory of the host that kernels write
  void (*launch)(const char* kernel, int part);      // and waits. The launch or the wait may fail
  int (*error)();                                    // of these
  void (*fill)(const unsigned char*);                // the bytes of the room
  void (*read)(unsigned char*);
};

inline void run(const Host& host, const char* kernel, int part) {
  unsigned char old[ROOM], now[ROOM];
  for (int i = 0; i < ROOM; i++) old[i] = i < 128 ? 1 + i : 255;
  host.fill(old);
  host.record->lines = 0;
  host.launch(kernel, part);
  const int e = host.error(), lines = host.record->lines;
  printf("%s %d: %d", kernel, part, e);
  if (e) printf("\n"), exit(1);
  for (int i = 0; i < lines; i++) {
    const Line& at = host.record->line[i];
    if (lines > 1000) printf(at.error == at.last && at.value == 0x61cb7c91 && i ? "" : "%s%d=%x:%x", i ? " " : "\n  ", i, at.error, int(at.value));  // names and texts, but for the many codes without one
    else printf("%s%d/%d(%lld)", i % 16 ? " " : "\n  ", at.error, at.last, at.value);
  }
  printf("\n");
  if (strcmp(kernel, "work")) return;
  host.read(now);
  printf("  changed");
  for (int i = 0, n; i < ROOM; i += n) {  // runs of bytes that count up, or are the same
    n = 1;
    if (now[i] == old[i]) continue;
    const int step = i + 1 < ROOM && now[i + 1] != old[i + 1] ? now[i + 1] - now[i] : 9;
    while ((step == 0 || step == 1) && i + n < ROOM && now[i + n] != old[i + n] && now[i + n] - now[i + n - 1] == step) n++;
    printf(" %d+%d:%d%s", i, n, now[i], n > 1 && step ? ".." : "");
  }
  printf("\n");
}

/* All, or the one with a number */
inline void run_all(const Host& host, int one) {
  const struct {
    const char* kernel;
    int parts;
  } all[] = {{"device", 12}, {"functions", 10}, {"heap", 1}, {"work", 29}};
  int i = 0;
  for (const auto& k : all)
    for (int part = 0; part < k.parts; part++, i++)
      if (one < 0 || one == i) run(host, k.kernel, part);
}
