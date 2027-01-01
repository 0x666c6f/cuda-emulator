// SPDX-License-Identifier: Apache-2.0
#include "gb10_math.h"
#include "../rounding/calls.h"
#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3) return 1;
  auto& state = emu::Gb10Math::local();
  std::vector<unsigned char> data(state.bytes), steps(emu::Gb10ApproxFtz::bytes);
  if (std::fread(data.data(), 1, data.size(), stdin) != data.size() ||
      std::fread(steps.data(), 1, steps.size(), stdin) != steps.size() ||
      std::fgetc(stdin) != EOF) return 2;
  auto load = [&] { return state.load(data.data(), data.size(), steps.data(), steps.size()); };
  if (!load()) return 3;
  data[data.size() / 2] ^= 1;
  if (load()) return 4;
  if (argc == 3 && !std::strcmp(argv[2], "stale")) return __sin2pif(1) != 0;
  data[data.size() / 2] ^= 1;
  steps.back() ^= 1;
  if (load()) return 5;
  steps.back() ^= 1;
  if (!load()) return 6;
  if (argc == 3) {
    if (std::strcmp(argv[2], "divide")) return 7;
    for (unsigned i = 0; i < (1u << 18); ++i) {
      Input a = input(i);
      if (i >= 65536 && i % 4 == 0)
        a.s[1] = (a.s[1] & 0x80000000u) | ((i & 4 ? 0x7e800000u : 0x00800000u) + (i >> 3) % 8193 - 4096);
      float x = emu::bits<float>(a.s[0]), y = emu::bits<float>(a.s[1]);
      double u = emu::bits<double>(a.d[0]), v = emu::bits<double>(a.d[1]);
      const uint64_t row[] = {emu::bits<uint32_t>(__fdividef(x, y)), emu::bits<uint32_t>(fdividef(x, y)),
                              emu::bits<uint64_t>(fdivide(u, v))};
      if (std::fwrite(row, sizeof row, 1, stdout) != 1) return 8;
    }
    return std::fflush(stdout) != 0;
  }
  FILE* f = std::fopen(argv[1], "r");
  if (!f) return 9;
  for (uint32_t bin = 0; bin < 512; ++bin) {
    uint64_t h = 14695981039346656037ull, k = h;
    for (uint32_t i = 0; i < (1u << 23); ++i) {
      const float x = emu::bits<float>((bin << 23) | i);
      float a, b;
      __sincos2pif(x, &a, &b);
      const uint32_t s = emu::bits<uint32_t>(__sin2pif(x)), c = emu::bits<uint32_t>(__cos2pif(x));
      if (emu::bits<uint32_t>(a) != s || emu::bits<uint32_t>(b) != c) return 10;
      h = (h ^ s) * 1099511628211ull;
      k = (k ^ c) * 1099511628211ull;
    }
    unsigned long long a, b;
    if (std::fscanf(f, "%llx %llx", &a, &b) != 2 || h != a || k != b) {
      std::fprintf(stderr, "cycle mismatch in bin %u\n", bin);
      return 11;
    }
  }
  char extra;
  if (std::fscanf(f, " %c", &extra) != EOF || std::ferror(f) || std::fclose(f)) return 12;
  std::puts("4294967296 encodings matched all 1024 GB10 column digests");
}
