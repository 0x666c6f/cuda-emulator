// SPDX-License-Identifier: Apache-2.0
// Two files with a kernel each. The arguments say which one launches, and whether its kernel has the race.
#include "../pair.h"

int other(bool race);

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const bool race = !strcmp(argv[2], "race");
  return strcmp(argv[1], "other") ? pair(race) : other(race);
}
