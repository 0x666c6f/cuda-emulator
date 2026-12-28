// Integer and binary MMA checks against real RTX 4060 Ti (sm_89) captures and edge cases.
//   check device sm89.txt   all 7 instructions (u8s8, s8u8, u8u8, s4s4, u4s4, b1_xor, b1_and)
//   check edges             aliasing D==C, wrapping overflow, extreme values
#include "api.h"
#include "cuda_builtins.h"
#include "mma_int.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {
alignas(128) thread_local uint8_t shared[4096];

int failures = 0;
void expect(bool ok, const std::string& what) {
  if (!ok) {
    fprintf(stderr, "mma_int: %s\n", what.c_str());
    ++failures;
  }
}

using MmaFn = void (*)(int[4], const uint32_t[4], const uint32_t[2], const int[4]);

MmaFn by_name(const std::string& tag) {
  if (tag == "u8s8") return emu::mma_int::u8s8;
  if (tag == "s8u8") return emu::mma_int::s8u8;
  if (tag == "u8u8") return emu::mma_int::u8u8;
  if (tag == "s4s4") return emu::mma_int::s4s4;
  if (tag == "u4s4") return emu::mma_int::u4s4;
  if (tag == "s4u4") return emu::mma_int::s4u4;
  if (tag == "u4u4") return emu::mma_int::u4u4;
  if (tag == "b1_xor") return emu::mma_int::bmma_xor;
  if (tag == "b1_and") return emu::mma_int::bmma_and;
  if (tag == "s8s8_sat") return emu::mma_int::s8s8_sat;
  if (tag == "u8s8_sat") return emu::mma_int::u8s8_sat;
  if (tag == "s8u8_sat") return emu::mma_int::s8u8_sat;
  if (tag == "u8u8_sat") return emu::mma_int::u8u8_sat;
  if (tag == "s4s4_sat") return emu::mma_int::s4s4_sat;
  if (tag == "u4s4_sat") return emu::mma_int::u4s4_sat;
  if (tag == "s4u4_sat") return emu::mma_int::s4u4_sat;
  if (tag == "u4u4_sat") return emu::mma_int::u4u4_sat;
  emu::stop("mma_int: unknown section in sm89.txt");
}

std::vector<uint32_t> read_words(std::ifstream& in, const std::string& key, size_t n) {
  std::string line;
  if (!std::getline(in, line) || line.compare(0, key.size() + 1, key + " ") != 0) emu::stop("sm89.txt: unexpected key");
  const std::string s = line.substr(key.size() + 1);
  if (s.size() != n * 8) emu::stop("sm89.txt: unexpected length");
  std::vector<uint32_t> w(n);
  for (size_t i = 0; i < n; ++i) w[i] = static_cast<uint32_t>(std::stoul(s.substr(i * 8, 8), nullptr, 16));
  return w;
}

void device(const char* path, size_t want_sections) {
  std::ifstream in(path);
  if (!in) emu::stop("cannot open sm89.txt");
  size_t sections = 0;
  for (std::string tag; std::getline(in, tag);) {
    MmaFn fn = by_name(tag);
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
      fn(d, x, y, v);
      memcpy(&got[l * 4], d, 16);
    });
    int diff = 0;
    for (size_t i = 0; i < 128; ++i) diff += (got[i] != want[i]);
    printf("%-8s %d/128 diff\n", tag.c_str(), diff);
    expect(diff == 0, tag + " mismatch vs sm_89");
    ++sections;
  }
  expect(sections == want_sections, "unexpected section count");
}

void sparse(const char* path) {
  std::ifstream in(path);
  if (!in) emu::stop("cannot open sm89_sp.txt");
  bool found = false;
  for (std::string tag; std::getline(in, tag);) {
    const auto a = read_words(in, "a", 128);
    const auto b = read_words(in, "b", 128);
    const auto e = read_words(in, "e", 32);
    const auto c = read_words(in, "c", 128);
    const auto want = read_words(in, "d", 128);
    if (tag != "sp_s8_k64") continue;
    found = true;
    std::vector<uint32_t> got(128);
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t x[4], y[4];
      int v[4], d[4];
      memcpy(x, &a[l * 4], 16);
      memcpy(y, &b[l * 4], 16);
      memcpy(v, &c[l * 4], 16);
      emu::mma_int::sp_s8_k64(d, x, y, v, e[l]);
      memcpy(&got[l * 4], d, 16);
    });
    int diff = 0;
    for (size_t i = 0; i < 128; ++i) diff += (got[i] != want[i]);
    printf("sp_s8_k64 %d/128 diff\n", diff);
    expect(diff == 0, "sp_s8_k64 mismatch vs sm_89");
  }
  expect(found, "sp_s8_k64 missing");
}

void edges() {
  // Wrapping overflow and D == C aliasing across k32, k64, and b1.
  int out[128] = {};
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    uint32_t b[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    int d[4] = {0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF};
    emu::mma_int::u8u8(d, a, b, d);
    memcpy(&out[threadIdx.x * 4], d, 16);
  });
  const uint32_t wrap_u8 = 0x7FFFFFFFu + 32u * 255u * 255u;
  expect(static_cast<uint32_t>(out[0]) == wrap_u8, "u8u8 wrap and alias");

  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {0x77777777u, 0x77777777u, 0x77777777u, 0x77777777u};
    uint32_t b[2] = {0x77777777u, 0x77777777u};
    int d[4] = {10, 10, 10, 10};
    emu::mma_int::s4s4(d, a, b, d);
    memcpy(&out[threadIdx.x * 4], d, 16);
  });
  expect(out[0] == 10 + 64 * 49, "s4s4 7*7*64 + 10");

  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    uint32_t b[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    int d[4] = {0, 0, 0, 0};
    emu::mma_int::s4u4(d, a, b, d);
    memcpy(&out[threadIdx.x * 4], d, 16);
  });
  expect(out[0] == -1 * 15 * 64, "s4u4 -1*15*64");

  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    uint32_t b[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    int d[4] = {0, 0, 0, 0};
    emu::mma_int::u4u4(d, a, b, d);
    memcpy(&out[threadIdx.x * 4], d, 16);
  });
  expect(out[0] == 15 * 15 * 64, "u4u4 15*15*64");

  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    uint32_t b[2] = {0x00000000u, 0x00000000u};
    int d[4] = {5, 5, 5, 5};
    emu::mma_int::bmma_xor(d, a, b, d);
    memcpy(&out[threadIdx.x * 4], d, 16);
  });
  expect(out[0] == 5 + 256, "b1 xor all-diff");

  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    uint32_t b[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    int d[4] = {5, 5, 5, 5};
    emu::mma_int::bmma_and(d, a, b, d);
    memcpy(&out[threadIdx.x * 4], d, 16);
  });
  expect(out[0] == 5 + 256, "b1 and all-ones");
}

void reject_host() {
  uint32_t a[4] = {}, b[2] = {};
  int d[4] = {}, c[4] = {};
  emu::mma_int::u8s8(d, a, b, c);
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "device" && argc == 3) device(argv[2], 9);
  else if (mode == "sat" && argc == 3) device(argv[2], 8);
  else if (mode == "sparse" && argc == 3) sparse(argv[2]);
  else if (mode == "edges") edges();
  else if (mode == "mma_int_host") reject_host();
  else return fprintf(stderr, "check device sm89.txt | sat sm89_sat.txt | sparse sm89_sp.txt | edges | mma_int_host\n"), 2;
  return failures ? 1 : 0;
}
