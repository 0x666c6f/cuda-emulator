// SPDX-License-Identifier: Apache-2.0
// `sq += acc * acc` over two values in three ways of rounding, as FP32 words. Fed and judged by check.py.
//
//   scalar A B     the words of A and B in hex: prints one rounding, two roundings, FP64 and then FP32
//   scalar sweep   prints the first pair of whole numbers, B up to 4097 and A up to 4096, that tells one from two
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float once(float sq, float v) { return fmaf(v, v, sq); }
static float twice(float sq, float v) { return sq += v * v; }  // the kernel's text
static float fp64(float sq, float v) { return (float)((double)v * v + sq); }

static uint32_t word(float v) {
  uint32_t w;
  memcpy(&w, &v, 4);
  return w;
}
static float value(const char* hex) {
  const uint32_t w = strtoul(hex, nullptr, 16);
  float v;
  memcpy(&v, &w, 4);
  return v;
}

int main(int argc, char** argv) {
  if (argc == 3) {
    const float a = value(argv[1]), b = value(argv[2]);
    printf("%08x %08x %08x\n", word(once(once(0, a), b)), word(twice(twice(0, a), b)), word(fp64(fp64(0, a), b)));
    return 0;
  }
  if (argc != 2 || strcmp(argv[1], "sweep")) return 2;
  for (int b = 1; b <= 4097; b++)
    for (int a = 0; a <= 4096; a++)
      if (once(once(0, a), b) != twice(twice(0, a), b)) return printf("%d %d\n", a, b), 0;
  return 1;
}
