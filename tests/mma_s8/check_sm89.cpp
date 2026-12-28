// Recorded RTX 4060 Ti (sm_89, CUDA 13.5) parity for emu::mma_s8.
#include "api.h"
#include "cuda_builtins.h"
#include "mma_s8.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {
alignas(128) thread_local uint8_t shared[4096];

std::vector<uint32_t> read_words(std::ifstream& in, const std::string& key, size_t n) {
  std::string line;
  if (!std::getline(in, line) || line.compare(0, key.size() + 1, key + " ") != 0) emu::stop("sm89.txt: unexpected key");
  const std::string s = line.substr(key.size() + 1);
  if (s.size() != n * 8) emu::stop("sm89.txt: unexpected length");
  std::vector<uint32_t> w(n);
  for (size_t i = 0; i < n; ++i) w[i] = static_cast<uint32_t>(std::stoul(s.substr(i * 8, 8), nullptr, 16));
  return w;
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  if (argc != 2) return fprintf(stderr, "check_sm89 sm89.txt\n"), 2;
  std::ifstream in(argv[1]);
  if (!in) return fprintf(stderr, "cannot open %s\n", argv[1]), 2;
  size_t sections = 0, diffs = 0;
  for (std::string tag; std::getline(in, tag);) {
    const auto a = read_words(in, "a", 128);
    const auto b = read_words(in, "b", 64);
    const auto c = read_words(in, "c", 128);
    const auto want = read_words(in, "d", 128);
    std::vector<uint32_t> got(128);
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t x[4], y[2];
      int v[4], d[4];
      memcpy(x, &a[l * 4], 16);
      memcpy(y, &b[l * 2], 8);
      memcpy(v, &c[l * 4], 16);
      emu::mma_s8(d, x, y, v);
      memcpy(&got[l * 4], d, 16);
    });
    size_t d = 0;
    for (size_t i = 0; i < 128; ++i) d += (got[i] != want[i]);
    printf("%-12s %zu/128 diff\n", tag.c_str(), d);
    diffs += d;
    ++sections;
  }
  return (sections == 2 && diffs == 0) ? 0 : 1;
}
