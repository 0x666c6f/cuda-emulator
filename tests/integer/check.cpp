// SPDX-License-Identifier: Apache-2.0
// integer_functions FROM COUNT      each function in turn: its name, and the 64-bit answers of the emulator for those inputs
// With device.cu (see README.md): compares every answer with the GPU's, and prints the digests of golden.txt.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "cuda_builtins.h"
#include "integer.h"
#include "calls.h"

static uint64_t answer(int f, const Input& in) {
  const uint32_t a = in.a, b = in.b, c = in.c;
  const unsigned long long p = (unsigned long long)in.b << 32 | in.a, q = (unsigned long long)in.d << 32 | in.c;
  bool h = false, l = false;
  uint64_t r = 0;
  switch (f) {
#define CALL(f, e) case k##f: return (e);
    CALLS
#undef CALL
  }
  abort();
}
#define CALL(f, e) #f,
static const char* const kNames[] = {CALLS};
#undef CALL
#ifdef WITH_DEVICE
void device_answers(const Input* in, uint64_t* out, uint32_t n, int f);
#endif

int main(int argc, char** argv) {
  if (argc == 2 && !strcmp(argv[1], "integer_base")) return int(__fns(1, 32, 1));  // has to stop
  if (argc != 3) return 2;
  const uint64_t from = strtoull(argv[1], nullptr, 0), count = strtoull(argv[2], nullptr, 0);
  std::vector<Input> in(count);
  std::vector<uint64_t> out(count);
  for (uint64_t i = 0; i < count; ++i) in[i] = input(from + i);
  uint64_t wrong = 0;
  for (int f = 0; f < kFunctions; ++f) {
    for (uint64_t i = 0; i < count; ++i) out[i] = answer(f, in[i]);
#ifdef WITH_DEVICE
    static std::vector<uint64_t> gpu(count);
    device_answers(in.data(), gpu.data(), uint32_t(count), f);
    uint64_t unlike = 0;
    for (uint64_t i = 0; i < count; ++i)
      if (gpu[i] != out[i] && !unlike++)
        fprintf(stderr, "%s(%08X %08X %08X %08X): GPU %016llX, here %016llX\n", kNames[f], in[i].a, in[i].b, in[i].c, in[i].d, (unsigned long long)gpu[i], (unsigned long long)out[i]);
    if (unlike) fprintf(stderr, "%s: %llu unlike\n", kNames[f], (unsigned long long)unlike);
    wrong += unlike;
    out = gpu;  // the digests are of the GPU's answers
#endif
    printf("%s\n", kNames[f]);
    fwrite(out.data(), 8, count, stdout);
  }
  fprintf(stderr, "%d functions, %llu answers each\n", int(kFunctions), (unsigned long long)count);
#ifdef WITH_DEVICE
  fprintf(stderr, "%llu unlike the GPU\n", (unsigned long long)wrong);
#endif
  return wrong != 0;
}
