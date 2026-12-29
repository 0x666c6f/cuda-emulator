// SPDX-License-Identifier: Apache-2.0
// atomics FROM COUNT      each function in turn, in global and in shared memory: its name, and two 64-bit words for each input, the word before and behind
// With device.cu (see README.md): compares every answer with the GPU's, and prints the digests of golden.txt.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#define CUDA_EMU_ATOMICS
#include "cuda_builtins.h"
#include "calls.h"

static const char* const kNames[] = {NAMES};
#undef CALL
#ifndef SHOWN
#define SHOWN 3  // differences to print of each function
#endif
constexpr int kFunctions = sizeof kNames / sizeof *kNames;
alignas(16) static uint64_t region[2048];
#ifdef WITH_DEVICE
void device_answers(const Input* in, uint64_t* out, uint32_t n, int f, bool shared);
#endif

static int stops(const char* what) {
  static uint32_t word;
  static const uint32_t weights[4] = {};
  const auto lane = [&](auto body) { emu::run_grid(1, 32, 64, [&] { if (!threadIdx.x) body(); }); };
  emu::shared_region(region, sizeof region);
  if (!strcmp(what, "atomics_host")) atomicMin(&word, 1u);
  if (!strcmp(what, "atomics_null")) lane([] { atomicInc((uint32_t*)nullptr, 1u); });
  if (!strcmp(what, "atomics_unaligned")) lane([] { atomicCAS_block((unsigned long long*)((char*)region + 4), 1ull, 2ull); });
  if (!strcmp(what, "atomics_guard")) lane([] { atomicAdd_system((double*)region + 8, 1.0); });
  if (!strcmp(what, "atomics_weights")) emu::weights(weights, sizeof weights), lane([] { atomicExch((float*)weights + 3, 1.0f); });
  return 0;
}

int main(int argc, char** argv) {
  if (argc == 2) return stops(argv[1]);
  if (argc != 3) return 2;
  const uint64_t from = strtoull(argv[1], nullptr, 0), count = strtoull(argv[2], nullptr, 0);
  std::vector<Input> in(count);
  std::vector<uint64_t> out(2 * count);
  for (uint64_t i = 0; i < count; ++i) in[i] = input(from + i);
  emu::shared_region(region, sizeof region);
  uint64_t wrong = 0;
  for (int f = 0; f < kFunctions; ++f)
    for (const bool shared : {false, true}) {
      static uint64_t words[32];
      emu::run_grid(1, 32, 256, [&] {
        uint64_t* const word = (shared ? region : words) + threadIdx.x;
        for (uint64_t i = threadIdx.x; i < count; i += 32) {
          *word = in[i].word;
          out[2 * i] = called(f, word, in[i]);
          out[2 * i + 1] = *word;
        }
      });
#ifdef WITH_DEVICE
      static std::vector<uint64_t> gpu(2 * count);
      device_answers(in.data(), gpu.data(), uint32_t(count), f, shared);
      uint64_t unlike = 0;
      for (uint64_t i = 0; i < count; ++i)
        if ((gpu[2 * i] != out[2 * i] || gpu[2 * i + 1] != out[2 * i + 1]) && unlike++ < SHOWN)
          fprintf(stderr, "%s, %s: %016llX with %016llX (%016llX): GPU %016llX %016llX, here %016llX %016llX\n", kNames[f], shared ? "shared" : "global", (unsigned long long)in[i].word,
                  (unsigned long long)in[i].value, (unsigned long long)in[i].compare, (unsigned long long)gpu[2 * i], (unsigned long long)gpu[2 * i + 1], (unsigned long long)out[2 * i],
                  (unsigned long long)out[2 * i + 1]);
      if (unlike) fprintf(stderr, "%s, %s: %llu unlike\n", kNames[f], shared ? "shared" : "global", (unsigned long long)unlike);
      wrong += unlike;
      out = gpu;  // the digests are of the GPU's answers
#endif
      printf("%s, %s\n", kNames[f], shared ? "shared" : "global");
      fwrite(out.data(), 16, count, stdout);
    }
  fprintf(stderr, "%d functions in two memories, %llu answers each\n", kFunctions, (unsigned long long)count);
#ifdef WITH_DEVICE
  fprintf(stderr, "%llu unlike the GPU\n", (unsigned long long)wrong);
#endif
  return wrong != 0;
}
