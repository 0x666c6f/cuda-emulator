// One operation and its results, as bits. Two source files fill it, each with its own copy of the inline functions.
#ifndef WORDS_H
#define WORDS_H
#include <cstdint>
#include <vector>

struct Words {
  char op;           // 's': square root of a. 'p': a is the high operand of the packed instruction, b the low one
  uint32_t a, b;
  uint32_t out[3];   // s: root, 0, 0.  p: scalar of a, scalar of b, packed
};

void host(std::vector<Words> &cases);    // host.cpp: the new header alone, in four rounding modes
void kernel(std::vector<Words> &cases);  // kernel.cpp: a grid, with the whole emulator
#endif
