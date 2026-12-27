// SPDX-License-Identifier: Apache-2.0
#include "prefetch_l2.h"

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int which = atoi(argv[1]);
  static uint8_t shared[4096 + 32], data[34];
  memset(data, 0xA5, sizeof data);
  emu::shared_region(shared, sizeof shared);
  const emu::PrefetchRange global{data + 1, 32};
  if (which == 6) global.hint(data + 1);
  emu::run_grid(1, 32, 32, [&] {
    switch (which) {
      case 0: global.hint(data + 1 + emu::B.cur->tid.x); break;
      case 1: global.hint(nullptr); break;
      case 2: global.hint(data); break;
      case 3: global.hint(data + 33); break;
      case 4: emu::PrefetchRange{shared, 32}.hint(shared); break;
      case 5: emu::PrefetchRange{data, SIZE_MAX}.hint(data); break;
      default: break;
    }
  });
  for (auto v : data)
    if (v != 0xA5) return 1;
  return 0;
}
