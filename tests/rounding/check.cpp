// SPDX-License-Identifier: Apache-2.0
// rounding_functions inputs COUNT    the inputs as they are in memory
// rounding_functions FROM COUNT      each function in turn: its name, and the 64-bit answers of the emulator for those inputs
// With device.cu (see README.md): compares every answer with the GPU's, and gives the GPU's.
#include <fenv.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "cuda_builtins.h"
#include "rounding.h"
#include "calls.h"

static uint64_t answer(int f, const Input& in) {
  const float x = emu::bits<float>(in.s[0]), y = emu::bits<float>(in.s[1]), z = emu::bits<float>(in.s[2]);
  const double u = emu::bits<double>(in.d[0]), v = emu::bits<double>(in.d[1]), w = emu::bits<double>(in.d[2]);
  const uint64_t p = in.p;
  switch (f) {
#define S(f, a) case k##f: return emu::bits<uint32_t>(f a);
#define D(f, a) case k##f: return emu::bits<uint64_t>(f a);
#define I(f, a) case k##f: return (uint32_t)f a;
#define L(f, a) case k##f: return (uint64_t)f a;
    CALLS
#undef S
#undef D
#undef I
#undef L
  }
  abort();
}
#define S(f, a) #f,
#define D(f, a) #f,
#define I(f, a) #f,
#define L(f, a) #f,
static const char* const kNames[] = {CALLS};
#ifdef WITH_DEVICE
void device_answers(const Input* in, uint64_t* out, uint32_t n, int f);
#endif

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const uint64_t from = strtoull(argv[1], nullptr, 0), count = strtoull(argv[2], nullptr, 0);
  std::vector<Input> in(count);
  std::vector<uint64_t> out(count);
  for (uint64_t i = 0; i < count; ++i) in[i] = input(from + i);
  if (!strcmp(argv[1], "inputs")) return fwrite(in.data(), sizeof(Input), count, stdout) != count;
  uint64_t wrong = 0, host = 0;
  const int modes[4] = {FE_TONEAREST, FE_TOWARDZERO, FE_UPWARD, FE_DOWNWARD};
  for (int f = 0; f < kFunctions; ++f) {
    for (uint64_t i = 0; i < count; ++i) out[i] = answer(f, in[i]);
    fesetround(modes[1 + f % 3]);  // the rounding of the host has no part in an answer
    for (uint64_t i = 0; i < count; i += 7) host += answer(f, in[i]) != out[i];
    fesetround(FE_TONEAREST);
#ifdef WITH_DEVICE
    static std::vector<uint64_t> gpu(count);
    device_answers(in.data(), gpu.data(), uint32_t(count), f);
    uint64_t unlike = 0;
    for (uint64_t i = 0; i < count; ++i)
      if (gpu[i] != out[i] && ++unlike <= 3)
        fprintf(stderr, "%s of input %llu (%08X %08X %08X; %016llX %016llX %016llX; %016llX): GPU %016llX, here %016llX\n", kNames[f], (unsigned long long)(from + i), in[i].s[0], in[i].s[1], in[i].s[2],
                (unsigned long long)in[i].d[0], (unsigned long long)in[i].d[1], (unsigned long long)in[i].d[2], (unsigned long long)in[i].p, (unsigned long long)gpu[i], (unsigned long long)out[i]);
    if (unlike) fprintf(stderr, "%s: %llu unlike\n", kNames[f], (unsigned long long)unlike);
    wrong += unlike;
    out = gpu;
#endif
    printf("%s\n", kNames[f]);
    fwrite(out.data(), 8, count, stdout);
  }
#ifdef WITH_DEVICE
  fprintf(stderr, "%llu unlike the GPU\n", (unsigned long long)wrong);
#endif
  fprintf(stderr, "%d functions, %llu answers each, %llu that depend on the rounding of the host\n", int(kFunctions), (unsigned long long)count, (unsigned long long)host);
  return wrong || host;
}
