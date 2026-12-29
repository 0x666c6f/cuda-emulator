// SPDX-License-Identifier: Apache-2.0
// half_functions and, with TEST_BF16 defined, bf16_functions
// half_functions inputs COUNT    the inputs as they are in memory
// half_functions FROM COUNT      each function in turn: its name, and the 64-bit answers of the emulator for those inputs
// With device.cu (see README.md): compares every answer with the GPU's, and gives the GPU's.
#include <fenv.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "cuda_builtins.h"
#ifdef TEST_BF16
#include "cuda_bf16.h"
typedef __nv_bfloat16 One;
typedef __nv_bfloat162 Two;
#else
#include "half.h"
typedef half One;
typedef half2 Two;
#endif
#include "calls.h"

template <class T> static uint64_t word(T v) {
  uint64_t r = 0;
  memcpy(&r, &v, sizeof v);
  return r;
}
static Two pair(const uint16_t* h) { return {emu::of_word<One>(h[0]), emu::of_word<One>(h[1])}; }
static uint64_t answer(int f, const Input& in) {
  const Two A = pair(in.h), B = pair(in.h + 2), C = pair(in.h + 4);
  const One a = A.x, b = B.x, c = C.x;
  const float s = emu::bits<float>(in.s[0]), t = emu::bits<float>(in.s[1]);
  const double d = emu::bits<double>(in.d);
  const uint64_t p = in.p;
  switch (f) {
#define X(f, a) case k_##f: return word(f a);
    CALLS
#undef X
  }
  abort();
}
#define X(f, a) #f,
static const char* const kNames[] = {CALLS};
#undef X
#ifdef WITH_DEVICE
void device_answers(const Input* in, uint64_t* out, uint32_t n, int f);
#endif

// Each operator is the function that CUDA has behind it.
static int operators(const std::vector<Input>& in) {
  int wrong = 0;
  for (const Input& i : in) {
    const Two A = pair(i.h), B = pair(i.h + 2);
    const One a = A.x, b = B.x, one = emu::of_word<One>(ONE);
    const Two ones = {one, one};
#define SAME(x, y) wrong += word(x) != word(y);
#define DIV __hdiv
#define DIV2 __h2div
#define BOTH(T, n, a, b, one, q)                                                                                                 \
  {                                                                                                                              \
    SAME(a + b, __hadd##n(a, b)) SAME(a - b, __hsub##n(a, b)) SAME(a * b, __hmul##n(a, b)) SAME(a / b, DIV##n(a, b)) SAME(-a, __hneg##n(a)) SAME(+a, a)   \
    SAME(a == b, __h##q##eq##n(a, b)) SAME(a != b, __h##q##neu##n(a, b)) SAME(a < b, __h##q##lt##n(a, b))                        \
    SAME(a > b, __h##q##gt##n(a, b)) SAME(a <= b, __h##q##le##n(a, b)) SAME(a >= b, __h##q##ge##n(a, b))                         \
    T v = a; SAME(v += b, a + b) SAME(v, a + b) v = a; SAME(v -= b, a - b) SAME(v, a - b) v = a; SAME(v *= b, a * b) SAME(v, a * b) v = a; SAME(v /= b, a / b) SAME(v, a / b) \
    v = a; SAME(++v, a + one) SAME(v, a + one) v = a; SAME(--v, a - one) SAME(v, a - one)                                         \
    v = a; SAME(v++, a) SAME(v, a + one) v = a; SAME(v--, a) SAME(v, a - one)                                                    \
  }
    BOTH(One, , a, b, one, )
    BOTH(Two, 2, A, B, ones, b)
  }
  return wrong;
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const uint64_t from = strtoull(argv[1], nullptr, 0), count = strtoull(argv[2], nullptr, 0);
  std::vector<Input> in(count);
  std::vector<uint64_t> out(count);
  for (uint64_t i = 0; i < count; ++i) in[i] = input(from + i);
  if (!strcmp(argv[1], "inputs")) return fwrite(in.data(), sizeof(Input), count, stdout) != count;
  uint64_t wrong = operators(in), host = 0;
  if (wrong) fprintf(stderr, "%llu wrong operators\n", (unsigned long long)wrong);
  const int modes[4] = {FE_TONEAREST, FE_TOWARDZERO, FE_UPWARD, FE_DOWNWARD};
  for (int f = 0; f < kFunctions; ++f) {
    for (uint64_t i = 0; i < count; ++i) out[i] = answer(f, in[i]);
    fesetround(modes[1 + f % 3]);
    if (M == 7 || (!strstr(kNames[f], "float2half_rn") && !strstr(kNames[f], "half2_rn") && strcmp(kNames[f], "__float2half")))  // these are API 1's, which rounds as the host does
      for (uint64_t i = 0; i < count; i += 7) host += answer(f, in[i]) != out[i];
    fesetround(FE_TONEAREST);
#ifdef WITH_DEVICE
    static std::vector<uint64_t> gpu(count);
    device_answers(in.data(), gpu.data(), uint32_t(count), f);
    uint64_t unlike = 0;
    for (uint64_t i = 0; i < count; ++i)
      if (gpu[i] != out[i] && ++unlike <= 3)
        fprintf(stderr, "%s of input %llu (%04X%04X %04X%04X %04X%04X; %08X %08X; %016llX; %016llX): GPU %llX, here %llX\n", kNames[f], (unsigned long long)(from + i), in[i].h[1], in[i].h[0],
                in[i].h[3], in[i].h[2], in[i].h[5], in[i].h[4], in[i].s[0], in[i].s[1], (unsigned long long)in[i].d, (unsigned long long)in[i].p, (unsigned long long)gpu[i], (unsigned long long)out[i]);
    if (unlike) fprintf(stderr, "%s: %llu unlike\n", kNames[f], (unsigned long long)unlike);
    wrong += unlike;
    out = gpu;
#endif
    printf("%s\n", kNames[f]);
    fwrite(out.data(), 8, count, stdout);
  }
  fprintf(stderr, "%d functions, %llu answers each, %llu wrong, %llu that depend on the rounding of the host\n", int(kFunctions), (unsigned long long)count, (unsigned long long)wrong, (unsigned long long)host);
  return wrong || host;
}
