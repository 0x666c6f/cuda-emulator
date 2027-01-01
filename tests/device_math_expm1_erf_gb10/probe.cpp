// SPDX-License-Identifier: Apache-2.0
// Replay the frozen GB10 words for cuda_emu_expm1f and cuda_emu_erff.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "device_math.h"

namespace {
constexpr std::size_t kRows = 65536;
constexpr std::size_t kColumns = 29;
constexpr std::size_t kExpm1Column = 14;
constexpr std::size_t kErfColumn = 20;

float from_word(std::uint32_t word) {
  float value;
  std::memcpy(&value, &word, sizeof value);
  return value;
}

std::uint32_t to_word(float value) {
  std::uint32_t word;
  std::memcpy(&word, &value, sizeof word);
  return word;
}

bool read_words(const char* path, std::vector<std::uint32_t>& words) {
  FILE* file = std::fopen(path, "rb");
  if (!file) return false;
  const std::size_t got = std::fread(words.data(), sizeof(std::uint32_t), words.size(), file);
  const bool ok = got == words.size() && std::fgetc(file) == EOF && !std::ferror(file);
  std::fclose(file);
  return ok;
}

std::uint32_t expm1_word(float x) {
  return to_word(cuda_emu_expm1f(x));
}

std::uint32_t erf_word(float x) {
  return to_word(cuda_emu_erff(x));
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  std::vector<std::uint32_t> inputs(kRows * 2), expected(kRows * kColumns);
  if (!read_words(argv[1], inputs) || !read_words(argv[2], expected)) return 2;

  std::size_t expm1_bad = 0, erf_bad = 0;
  for (std::size_t row = 0; row < kRows; ++row) {
    const float x = from_word(inputs[2 * row]);
    expm1_bad += expm1_word(x) != expected[row * kColumns + kExpm1Column];
    erf_bad += erf_word(x) != expected[row * kColumns + kErfColumn];
  }
  std::printf("expm1f mismatches: %zu\nerff mismatches: %zu\n", expm1_bad, erf_bad);
  return expm1_bad || erf_bad ? 1 : 0;
}
