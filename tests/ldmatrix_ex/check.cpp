// Checks for opt-in emu::ldmatrix_ex variants against RTX 4060 Ti (sm_89) captures.
#include "api.h"
#include "cuda_builtins.h"
#include "ldmatrix_ex.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {
alignas(128) thread_local uint8_t shared[4096 + 512];

std::vector<uint32_t> read_hex(std::ifstream& in, const std::string& key, size_t words, size_t chars_per_word) {
  std::string line;
  if (!std::getline(in, line) || line.compare(0, key.size() + 1, key + " ") != 0) emu::stop("sm89.txt: unexpected key");
  const std::string s = line.substr(key.size() + 1);
  if (s.size() != words * chars_per_word) emu::stop("sm89.txt: unexpected length");
  std::vector<uint32_t> w(words);
  for (size_t i = 0; i < words; ++i) w[i] = static_cast<uint32_t>(std::stoul(s.substr(i * chars_per_word, chars_per_word), nullptr, 16));
  return w;
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "ldmatrix_ex_host") {
    uint32_t r[1] = {};
    emu::ldmatrix_ex::x1(r, shared);
    return 2;
  }
  if (mode == "ldmatrix_ex_unaligned") {
    emu::run_grid(1, 32, 512, [&] {
      uint32_t r[1] = {};
      emu::ldmatrix_ex::x1(r, shared + 2);
    });
    return 2;
  }
  if (mode != "device" || argc != 3) return fprintf(stderr, "check device sm89.txt | ldmatrix_ex_host | ldmatrix_ex_unaligned\n"), 2;

  std::ifstream in(argv[2]);
  if (!in) return fprintf(stderr, "cannot open %s\n", argv[2]), 2;
  const auto src = read_hex(in, "src", 256, 4);
  const auto w_x1 = read_hex(in, "x1", 32, 8);
  const auto w_x2 = read_hex(in, "x2", 64, 8);
  const auto w_x1t = read_hex(in, "x1t", 32, 8);
  const auto w_x2t = read_hex(in, "x2t", 64, 8);
  const auto w_x4t = read_hex(in, "x4t", 128, 8);

  uint32_t g_x1[32], g_x2[64], g_x1t[32], g_x2t[64], g_x4t[128];
  emu::run_grid(1, 32, 512, [&] {
    uint16_t* sm = reinterpret_cast<uint16_t*>(shared);
    const uint32_t l = threadIdx.x;
    for (int i = 0; i < 8; ++i) sm[l * 8 + i] = static_cast<uint16_t>(src[l * 8 + i]);
    __syncwarp();
    const void* row = sm + l * 8;
    emu::ldmatrix_ex::x1(&g_x1[l], row);
    emu::ldmatrix_ex::x2(&g_x2[l * 2], row);
    emu::ldmatrix_ex::x1_trans(&g_x1t[l], row);
    emu::ldmatrix_ex::x2_trans(&g_x2t[l * 2], row);
    emu::ldmatrix_ex::x4_trans(&g_x4t[l * 4], row);
  });

  int d1 = 0, d2 = 0, d1t = 0, d2t = 0, d4t = 0;
  for (size_t i = 0; i < 32; ++i) { d1 += (g_x1[i] != w_x1[i]); d1t += (g_x1t[i] != w_x1t[i]); }
  for (size_t i = 0; i < 64; ++i) { d2 += (g_x2[i] != w_x2[i]); d2t += (g_x2t[i] != w_x2t[i]); }
  for (size_t i = 0; i < 128; ++i) d4t += (g_x4t[i] != w_x4t[i]);
  printf("x1=%d x2=%d x1t=%d x2t=%d x4t=%d\n", d1, d2, d1t, d2t, d4t);
  return (d1 || d2 || d1t || d2t || d4t) ? 1 : 0;
}
