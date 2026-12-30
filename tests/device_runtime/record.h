// SPDX-License-Identifier: Apache-2.0
// What a kernel writes down: a call's error, the last error behind it, and a value
#pragma once
struct Line {
  int error, last;
  long long value;
};
struct Record {
  int lines;
  Line line[1100];
};
constexpr int ROOM = 256;  // bytes that copies and sets work on
