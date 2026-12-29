// SPDX-License-Identifier: Apache-2.0
// The launches, for device.cu and check.cpp. Each brings its own Buffer and LAUNCH.
#include <stdio.h>
#include <string.h>
#include <vector>

template <class T>
static void print(const char* name, const std::vector<T>& v) {
  const uint8_t* const b = (const uint8_t*)v.data();
  for (size_t i = 0; i < v.size() * sizeof(T); i += 32) {
    printf("%s %zu ", name, i);
    for (size_t j = i; j < i + 32 && j < v.size() * sizeof(T); ++j) printf("%02x", b[j]);
    printf("\n");
  }
}
template <class T, class Launch>
static void answers(const char* name, size_t n, const Launch& launch) {
  Buffer<T> out(n);
  launch(out.d);
  std::vector<T> host(n);
  out.get(host.data());
  print(name, host);
}
int main() {
  std::vector<uint32_t> programs(kPrograms * kSteps), words(4 * 4096 + 64);
  write_programs(programs.data());
  for (size_t i = 0; i < words.size(); ++i) words[i] = mixed(i + 1);
  Buffer<uint32_t> p(programs.size(), programs.data()), w(words.size(), words.data());
  const uint8_t* const bytes = (const uint8_t*)w.d;
#ifndef CUDA_EMU_SHARED_RACES  // one thread of a block runs: no race can be, and the check would take most of its time here
  answers<Step>("states", kPrograms * kSteps, [&](Step* out) { LAUNCH(states, kPrograms, 32, 32, p.d, (const uint64_t*)w.d, out); });
#endif
  answers<uint64_t>("copies", 8 * 2 * kCopies, [&](uint64_t* out) { LAUNCH(copies, 8, 32, 16 * kCopies, bytes, out); });
  answers<uint64_t>("copies80", 8 * 2 * kCopies, [&](uint64_t* out) { LAUNCH(copies80, 8, 32, 16 * kCopies, bytes, out); });
  answers<uint8_t>("objects", kObjects * kObjectBytes, [&](uint8_t* out) { LAUNCH(objects, 1, 32, kObjects * kObjectBytes, bytes, out); });
  answers<uint32_t>("batches", 16 * 64, [&](uint32_t* out) { LAUNCH(batches, 16, 64, kStages * 16 * 64, w.d, out); });
  answers<uint32_t>("wait", 8 * 96, [&](uint32_t* out) { LAUNCH(exchange<0>, 8, 96, 8 * kBuffer + 16, w.d, out); });
  answers<uint32_t>("try_wait", 8 * 96, [&](uint32_t* out) { LAUNCH(exchange<1>, 8, 96, 8 * kBuffer + 16, w.d, out); });
  answers<uint32_t>("try_wait_parity", 8 * 96, [&](uint32_t* out) { LAUNCH(exchange<2>, 8, 96, 8 * kBuffer + 16, w.d, out); });
  answers<uint32_t>("timed_wait", 8 * 96, [&](uint32_t* out) { LAUNCH(exchange<3>, 8, 96, 8 * kBuffer + 16, w.d, out); });
  answers<uint32_t>("timed_wait_parity", 8 * 96, [&](uint32_t* out) { LAUNCH(exchange<4>, 8, 96, 8 * kBuffer + 16, w.d, out); });
  answers<uint32_t>("spaces", 11 * 32, [&](uint32_t* out) { LAUNCH(spaces, 1, 32, 128, w.d, out); });
}
