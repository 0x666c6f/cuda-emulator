// SPDX-License-Identifier: Apache-2.0
// atomics_wide FROM COUNT   each function in turn, in global and in shared memory: a line with its name, and the 16 bytes before and behind for each input. COUNT is a multiple of 256
// With device.cu (see README.md): compares every answer with the GPU's, and gives the GPU's.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#define CUDA_EMU_ATOMICS
#include "cuda_builtins.h"
#include <cuda_bf16.h>
#include "calls.h"

static const char* const kNames[] = {NAMES};
#undef CALL
constexpr int kFunctions = sizeof kNames / sizeof *kNames;
alignas(16) static Words region[1024];
#ifdef WITH_DEVICE
void device_answers(const Input* in, Answer* out, uint32_t n, int f, bool shared, bool same_inputs);
#endif

static int stops(const char* what) {
  static const uint4 weights = {};
  alignas(16) static uint32_t global[4];
  const auto lane = [&](auto body) { emu::run_grid(1, 32, 64, [&] { if (!threadIdx.x) body(); }); };
  emu::shared_region(region, sizeof region);
  if (!strcmp(what, "atomics_wide_host")) atomicAdd((half2*)region, half2{});
  if (!strcmp(what, "atomics_wide_unaligned")) lane([] { atomicAdd((float2*)(global + 1), float2{}); });
  if (!strcmp(what, "atomics_wide_unaligned128")) lane([] { atomicCAS((uint4*)((char*)region + 8), uint4{}, uint4{}); });
  if (!strcmp(what, "atomics_wide_float2")) lane([] { atomicAdd((float2*)region, float2{}); });
  if (!strcmp(what, "atomics_wide_guard")) lane([] { atomicExch_block((uint4*)region + 4, uint4{}); });
  if (!strcmp(what, "atomics_wide_weights")) emu::weights(&weights, sizeof weights), lane([] { atomicAdd((__nv_bfloat16*)&weights + 3, __nv_bfloat16{}); });
  return 0;
}

int main(int argc, char** argv) {
  if (argc == 2) return stops(argv[1]);
  if (argc != 3) return 2;
  const uint64_t from = strtoull(argv[1], nullptr, 0), count = strtoull(argv[2], nullptr, 0);
  if (!count || count % 256) return 2;
  std::vector<Input> in(count);
  std::vector<Answer> out(count);
  for (uint64_t i = 0; i < count; ++i) in[i] = input(from + i);
  emu::shared_region(region, sizeof region);
  uint64_t wrong = 0;
  for (int f = 0; f < kFunctions; ++f)
    for (const bool shared : {false, true}) {
      if (shared && !in_shared(f)) continue;
      static Words words[32];
      emu::run_grid(1, 32, 512, [&] {
        Words* const word = (shared ? region : words) + threadIdx.x;
        for (uint64_t i = threadIdx.x; i < count; i += 32) {
          *word = in[i].word;
          out[i].before = called(f, word, in[i]);
          out[i].behind = *word;
        }
      });
#ifdef WITH_DEVICE
      static std::vector<Answer> gpu(count);
      device_answers(in.data(), gpu.data(), uint32_t(count), f, shared, f || shared);
      uint64_t unlike = 0;
      for (uint64_t i = 0; i < count; ++i) {
        if (!memcmp(&gpu[i], &out[i], sizeof gpu[i]) || unlike++ >= 4) continue;
        const Words* const show[] = {&in[i].word, &in[i].value, &gpu[i].before, &gpu[i].behind, &out[i].before, &out[i].behind};
        const char* const what[] = {"", " with ", ": GPU ", " ", ", here ", " "};
        fprintf(stderr, "%s, %s: ", kNames[f], shared ? "shared" : "global");
        for (int k = 0; k < 6; ++k) fprintf(stderr, "%s%016llX%016llX", what[k], (unsigned long long)show[k]->at[1], (unsigned long long)show[k]->at[0]);
        fprintf(stderr, "\n");
      }
      if (unlike) fprintf(stderr, "%s, %s: %llu unlike\n", kNames[f], shared ? "shared" : "global", (unsigned long long)unlike);
      wrong += unlike;
      out = gpu;
#endif
      printf("%s, %s\n", kNames[f], shared ? "shared" : "global");
      fwrite(out.data(), sizeof(Answer), count, stdout);
    }
  fprintf(stderr, "%d functions in two memories, %llu answers each\n", kFunctions, (unsigned long long)count);
#ifdef WITH_DEVICE
  fprintf(stderr, "%llu unlike the GPU\n", (unsigned long long)wrong);
#endif
  return wrong != 0;
}
