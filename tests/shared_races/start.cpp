// SPDX-License-Identifier: Apache-2.0
// Launches the kernel of pair.h before all constructors, in one of priority 200, in one without a priority, or in main.
#include "pair.h"

namespace {
int count, launches, result;
char** arguments;
void launch(const char* when) {
  if (count != 3 || strcmp(arguments[1], when)) return;
  launches++;
  result = pair(!strcmp(arguments[2], "race"));
}
void first(int argc, char** argv, char**) {
  count = argc;
  arguments = argv;
  launch("first");
}
[[gnu::used, gnu::section(".preinit_array")]] void (*const before_all)(int, char**, char**) = first;
[[gnu::constructor(200)]] void early() { launch("early"); }
[[gnu::constructor]] void constructor() { launch("constructor"); }
}  // namespace

int main() {
  launch("main");
  return launches == 1 ? result : 2;
}
