// SPDX-License-Identifier: Apache-2.0
// fast_math sample                 each function in turn: its name, and the 2^20 answers for the sample
// fast_math every FUNCTION PART    the 2^28 answers of a function for the inputs from PART * 2^28 on
// fast_math host                   as sample, with the C library's functions in their place: check.py has to refuse it
// With device.cu (see README.md) the answers are the GPU's.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "calls.h"

#define X(name, e) #name,
static const char* const kNames[] = {FUNCTIONS(X)};
#undef X
constexpr int kFunctions = sizeof kNames / sizeof *kNames;

#ifdef WITH_DEVICE
void answers(uint32_t* out, uint32_t from, uint32_t count, int f, bool all);
#else
#include "fast_math.h"
static float answer(int f, float x, float y) {
  float s = 0, c = 0;
  int k = 0;
#define X(name, e) if (f == k++) return e;
  FUNCTIONS(X)
#undef X
  abort();
}
static void answers(uint32_t* out, uint32_t from, uint32_t count, int f, bool all) {
  const bool two = f == kFunctions - 1;
  for (uint32_t i = 0; i < count; ++i) {
    const Words in = all ? every(from + i, two) : sample(from + i, two);
    out[i] = emu::bits<uint32_t>(answer(f, emu::bits<float>(in.x), emu::bits<float>(in.y)));
  }
}
static void host(uint32_t* out, int f) {
  for (uint32_t i = 0; i < kSample; ++i) {
    const Words in = sample(i, f == kFunctions - 1);
    const float x = emu::bits<float>(in.x), y = emu::bits<float>(in.y);
    const float v[] = {sinf(x), cosf(x), tanf(x), sinf(x), cosf(x), expf(x), exp10f(x), logf(x), log2f(x), log10f(x), tanhf(x), powf(x, y)};
    static_assert(sizeof v / sizeof *v == kFunctions, "one for each function");
    out[i] = emu::bits<uint32_t>(emu::result(v[f]));
  }
}
// The addresses and types are those of CUDA's declarations.
float (*const kOne[])(float) = {__sinf, __cosf, __tanf, __expf, __exp10f, __logf, __log2f, __log10f, __tanhf};
float (*const kTwo)(float, float) = __powf;
void (*const kBoth)(float, float*, float*) = __sincosf;
#endif

int main(int argc, char** argv) {
  if (argc == 4 && !strcmp(argv[1], "every")) {
    std::vector<uint32_t> out(1u << 24);
    const int f = atoi(argv[2]), part = atoi(argv[3]);
    if (f < 0 || f >= kFunctions || part < 0 || part > 15) return 2;
    for (uint32_t i = 0; i < 16; ++i) {
      answers(out.data(), uint32_t(part) << 28 | i << 24, 1u << 24, f, true);
      if (fwrite(out.data(), 4, out.size(), stdout) != out.size()) return 1;
    }
    return 0;
  }
  const bool library = argc == 2 && !strcmp(argv[1], "host");
  if (!library && (argc != 2 || strcmp(argv[1], "sample"))) return 2;
  std::vector<uint32_t> out(kSample);
  for (int f = 0; f < kFunctions; ++f) {
#ifndef WITH_DEVICE
    if (library) host(out.data(), f);
    else
#endif
      answers(out.data(), 0, kSample, f, false);
    puts(kNames[f]);
    if (fwrite(out.data(), 4, kSample, stdout) != kSample) return 1;
  }
}
