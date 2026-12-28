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
alignas(128) thread_local uint8_t shared[16384];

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
  for (int i = 0; i < 128; ++i) expect(static_cast<uint32_t>(out[i]) == wrap_u8, "u8u8 wrap and alias");

  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {0x77777777u, 0x77777777u, 0x77777777u, 0x77777777u};
    uint32_t b[2] = {0x77777777u, 0x77777777u};
    int d[4] = {10, 10, 10, 10};
    emu::mma_int::s4s4(d, a, b, d);
    memcpy(&out[threadIdx.x * 4], d, 16);
  });
  for (int i = 0; i < 128; ++i) expect(out[i] == 10 + 64 * 49, "s4s4 7*7*64 + 10");

  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    uint32_t b[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    int d[4] = {0, 0, 0, 0};
    emu::mma_int::s4u4(d, a, b, d);
    memcpy(&out[threadIdx.x * 4], d, 16);
  });
  for (int i = 0; i < 128; ++i) expect(out[i] == -1 * 15 * 64, "s4u4 -1*15*64");

  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    uint32_t b[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    int d[4] = {0, 0, 0, 0};
    emu::mma_int::u4u4(d, a, b, d);
    memcpy(&out[threadIdx.x * 4], d, 16);
  });
  for (int i = 0; i < 128; ++i) expect(out[i] == 15 * 15 * 64, "u4u4 15*15*64");

  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    uint32_t b[2] = {0x00000000u, 0x00000000u};
    int d[4] = {5, 5, 5, 5};
    emu::mma_int::bmma_xor(d, a, b, d);
    memcpy(&out[threadIdx.x * 4], d, 16);
  });
  for (int i = 0; i < 128; ++i) expect(out[i] == 5 + 256, "b1 xor all-diff");

  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    uint32_t b[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    int d[4] = {5, 5, 5, 5};
    emu::mma_int::bmma_and(d, a, b, d);
    memcpy(&out[threadIdx.x * 4], d, 16);
  });
  for (int i = 0; i < 128; ++i) expect(out[i] == 5 + 256, "b1 and all-ones");

  // Layer 1 pass-boundary checks verified on RTX 4060 Ti (sm_89, CUDA 13.5).
  for (int kp : {16, 32}) {
    int got = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a[4] = {}, b[4] = {};
      int c[4] = {}, d[4] = {};
      if (l == 0) { c[0] = 0x7FFFFFFF; a[0] = 1u; b[0] = 1u; }
      const uint32_t t = (uint32_t)(kp % 32) / 8u, reg = 2u * (uint32_t)(kp / 32);
      if (l == t) { a[reg] = 0xFFu; b[reg] = 1u; }
      emu::mma_int::sp_s8s8_sat_k64(d, a, b, c, 0x44444444u);
      if (l == 0) got = d[0];
    });
    expect(got == (kp == 32 ? 0x7FFFFFFE : 0x7FFFFFFF), "sp_s8s8_sat_k64 2xK=32 boundary");
  }
  for (int kp : {32, 64}) {
    int got = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a[4] = {}, b[4] = {};
      int c[4] = {}, d[4] = {};
      if (l == 0) { c[0] = 0x7FFFFFFF; a[0] = 1u; b[0] = 1u; }
      const uint32_t t = (uint32_t)(kp % 64) / 16u, reg = 2u * (uint32_t)(kp / 64);
      if (l == t) { a[reg] = 0xFu; b[reg] = 1u; }
      emu::mma_int::sp_s4s4_sat_k128(d, a, b, c, 0x44444444u);
      if (l == 0) got = d[0];
    });
    expect(got == (kp == 64 ? 0x7FFFFFFE : 0x7FFFFFFF), "sp_s4s4_sat_k128 2xK=64 boundary");
  }
  for (int kp : {4, 8}) {
    int got = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a[2] = {}, b = 0;
      int c[4] = {}, d[4] = {};
      if (l == 0) { c[0] = 0x7FFFFFFF; a[0] = 1u; b = 1u; }
      if (l == (uint32_t)(kp / 4)) { a[0] = 0xFFu; b = 1u; }
      emu::mma_int::k16_s8s8_sat(d, a, b, c);
      if (l == 0) got = d[0];
    });
    expect(got == 0x7FFFFFFF, "k16_s8s8_sat single K=16 pass");
  }
  for (int kp : {8, 16}) {
    int got = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a[2] = {}, b = 0;
      int c[4] = {}, d[4] = {};
      if (l == 0) { c[0] = 0x7FFFFFFF; a[0] = 1u; b = 1u; }
      if (l == (uint32_t)(kp / 8)) { a[0] = 0xFu; b = 1u; }
      emu::mma_int::k32_s4s4_sat(d, a, b, c);
      if (l == 0) got = d[0];
    });
    expect(got == 0x7FFFFFFF, "k32_s4s4_sat single K=32 pass");
  }
  // Negative INT32_MIN saturation boundaries (verified on sm_89).
  for (int kp : {16, 32}) {
    int got = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a[4] = {}, b[4] = {}; int c[4] = {};
      if (l == 0) { c[0] = -2147483647 - 1; a[0] = 0xFFu; b[0] = 1u; }
      const uint32_t t = (uint32_t)(kp % 32) / 8u, reg = 2u * (uint32_t)(kp / 32);
      if (l == t) { a[reg] = 1u; b[reg] = 1u; }
      emu::mma_int::sp_s8s8_sat_k64(c, a, b, c, 0x44444444u);  // also tests D == C aliasing
      if (l == 0) got = c[0];
    });
    expect(got == (kp == 32 ? -2147483647 : (-2147483647 - 1)), "sp_s8s8_sat_k64 neg INT32_MIN 2xK=32");
  }
  for (int kp : {32, 64}) {
    int got = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a[4] = {}, b[4] = {}; int c[4] = {};
      if (l == 0) { c[0] = -2147483647 - 1; a[0] = 0xFu; b[0] = 1u; }
      const uint32_t t = (uint32_t)(kp % 64) / 16u, reg = 2u * (uint32_t)(kp / 64);
      if (l == t) { a[reg] = 1u; b[reg] = 1u; }
      emu::mma_int::sp_s4s4_sat_k128(c, a, b, c, 0x44444444u);  // also tests D == C aliasing
      if (l == 0) got = c[0];
    });
    expect(got == (kp == 64 ? -2147483647 : (-2147483647 - 1)), "sp_s4s4_sat_k128 neg INT32_MIN 2xK=64");
  }
  // D == C aliasing on m8_b1_xor, m8_b1_and (all 64 outputs), plus single-pass short/m8 sat boundaries (verified on sm_89).
  {
    int m8x[64] = {}, m8a[64] = {};
    emu::run_grid(1, 32, 0, [&] {
      int d[2] = {7, 9};
      emu::mma_int::m8_b1_xor(d, 0xFFFFFFFFu, 0u, d);
      m8x[threadIdx.x * 2] = d[0]; m8x[threadIdx.x * 2 + 1] = d[1];
      d[0] = 3; d[1] = 4;
      emu::mma_int::m8_b1_and(d, 0xFFFFFFFFu, 0xFFFFFFFFu, d);
      m8a[threadIdx.x * 2] = d[0]; m8a[threadIdx.x * 2 + 1] = d[1];
    });
    for (int l = 0; l < 32; ++l) {
      expect(m8x[l * 2] == 7 + 128 && m8x[l * 2 + 1] == 9 + 128, "m8_b1_xor alias and all-diff");
      expect(m8a[l * 2] == 3 + 128 && m8a[l * 2 + 1] == 4 + 128, "m8_b1_and alias and all-ones");
    }
  }
  for (int kp : {8, 16}) {
    int neg = 0, pos = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a[2] = {}, b[2] = {}; int c[4] = {};
      if (l == 0) { c[0] = -2147483647 - 1; a[0] = 0xFFu; b[0] = 1u; }
      if (l == static_cast<uint32_t>(kp / 8)) { a[0] = 1u; b[0] = 1u; }
      emu::mma_int::sp_s8_sat_k32(c, a, b, c, 0x44444444u, 0u);
      if (l == 0) neg = c[0];
      uint32_t ap[2] = {}, bp[2] = {}; int cp[4] = {};
      if (l == 0) { cp[0] = 0x7FFFFFFF; ap[0] = 1u; bp[0] = 1u; }
      if (l == static_cast<uint32_t>(kp / 8)) { ap[0] = 0xFFu; bp[0] = 1u; }
      emu::mma_int::sp_s8_sat_k32(cp, ap, bp, cp, 0x44444444u, 0u);
      if (l == 0) pos = cp[0];
    });
    expect(neg == (-2147483647 - 1) && pos == 0x7FFFFFFF, "sp_s8_sat_k32 single-pass boundary");
  }
  for (int kp : {16, 32}) {
    int neg = 0, pos = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a[2] = {}, b[2] = {}; int c[4] = {};
      if (l == 0) { c[0] = -2147483647 - 1; a[0] = 0xFu; b[0] = 1u; }
      if (l == static_cast<uint32_t>(kp / 16)) { a[0] = 1u; b[0] = 1u; }
      emu::mma_int::sp_s4_sat_k64(c, a, b, c, 0x44444444u, 0u);
      if (l == 0) neg = c[0];
      uint32_t ap[2] = {}, bp[2] = {}; int cp[4] = {};
      if (l == 0) { cp[0] = 0x7FFFFFFF; ap[0] = 1u; bp[0] = 1u; }
      if (l == static_cast<uint32_t>(kp / 16)) { ap[0] = 0xFu; bp[0] = 1u; }
      emu::mma_int::sp_s4_sat_k64(cp, ap, bp, cp, 0x44444444u, 0u);
      if (l == 0) pos = cp[0];
    });
    expect(neg == (-2147483647 - 1) && pos == 0x7FFFFFFF, "sp_s4_sat_k64 single-pass boundary");
  }
  for (int kp : {4, 8}) {
    int g8 = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a0 = l == 0 ? 1u : (l == static_cast<uint32_t>(kp / 4) ? 0xFFu : 0u);
      uint32_t b0 = l == 0 ? 1u : (l == static_cast<uint32_t>(kp / 4) ? 1u : 0u);
      int d[2] = {l == 0 ? 0x7FFFFFFF : 0, 0};
      emu::mma_int::m8_k16_s8s8_sat(d, a0, b0, d);
      if (l == 0) g8 = d[0];
    });
    expect(g8 == 0x7FFFFFFF, "m8_k16_s8s8_sat single-pass boundary");
  }
  for (int kp : {8, 16}) {
    int g4 = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a4 = l == 0 ? 1u : (l == static_cast<uint32_t>(kp / 8) ? 0xFu : 0u);
      uint32_t b4 = l == 0 ? 1u : (l == static_cast<uint32_t>(kp / 8) ? 1u : 0u);
      int d4[2] = {l == 0 ? 0x7FFFFFFF : 0, 0};
      emu::mma_int::m8_k32_s4s4_sat(d4, a4, b4, d4);
      if (l == 0) g4 = d4[0];
    });
    expect(g4 == 0x7FFFFFFF, "m8_k32_s4s4_sat single-pass boundary");
  }
}

void extra_device(const char* path) {
  std::ifstream in(path);
  if (!in) emu::stop("cannot open sm89_layer1_extra.txt");
  size_t sections = 0, total_diff = 0;
  for (std::string tag; std::getline(in, tag);) {
    const bool is_sp = tag.rfind("sp_", 0) == 0;
    const bool is_m8 = tag.rfind("d_m8n8", 0) == 0;
    const size_t na = is_sp ? 64 : (is_m8 ? 32 : 64);
    const size_t nb = is_sp ? 64 : 32;
    const size_t nc = is_m8 ? 64 : 128;
    const auto a = read_words(in, "a", na), b = read_words(in, "b", nb);
    const auto e = is_sp ? read_words(in, "e", 32) : std::vector<uint32_t>{};
    const auto c = read_words(in, "c", nc), want = read_words(in, "d", nc);
    const uint32_t psel = (is_sp && tag.size() >= 3 && tag[tag.size() - 2] == 'p') ? static_cast<uint32_t>(tag.back() - '0') : 0u;
    std::vector<uint32_t> e_use = e;
    if (is_sp) {
      for (uint32_t l = 0; l < 32; ++l)
        if ((l % 4) != 2u * psel && (l % 4) != 2u * psel + 1u) e_use[l] = 0u;
    }
    std::vector<uint32_t> got(nc);
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      if (is_sp) {
        uint32_t x[2] = {a[l * 2], a[l * 2 + 1]}, y[2] = {b[l * 2], b[l * 2 + 1]};
        int d[4]; memcpy(d, &c[l * 4], 16);
        if (tag.rfind("sp_u8s8_k32_", 0) == 0) emu::mma_int::sp_u8s8_k32(d, x, y, d, e_use[l], psel);
        else if (tag.rfind("sp_s8u8_k32_", 0) == 0) emu::mma_int::sp_s8u8_k32(d, x, y, d, e_use[l], psel);
        else if (tag.rfind("sp_u8u8_k32_", 0) == 0) emu::mma_int::sp_u8u8_k32(d, x, y, d, e_use[l], psel);
        else if (tag.rfind("sp_u8s8_sat_k32_", 0) == 0) emu::mma_int::sp_u8s8_sat_k32(d, x, y, d, e_use[l], psel);
        else if (tag.rfind("sp_s8u8_sat_k32_", 0) == 0) emu::mma_int::sp_s8u8_sat_k32(d, x, y, d, e_use[l], psel);
        else if (tag.rfind("sp_u8u8_sat_k32_", 0) == 0) emu::mma_int::sp_u8u8_sat_k32(d, x, y, d, e_use[l], psel);
        else if (tag.rfind("sp_u4s4_k64_", 0) == 0) emu::mma_int::sp_u4s4_k64(d, x, y, d, e_use[l], psel);
        else if (tag.rfind("sp_s4u4_k64_", 0) == 0) emu::mma_int::sp_s4u4_k64(d, x, y, d, e_use[l], psel);
        else if (tag.rfind("sp_u4u4_k64_", 0) == 0) emu::mma_int::sp_u4u4_k64(d, x, y, d, e_use[l], psel);
        else if (tag.rfind("sp_u4s4_sat_k64_", 0) == 0) emu::mma_int::sp_u4s4_sat_k64(d, x, y, d, e_use[l], psel);
        else if (tag.rfind("sp_s4u4_sat_k64_", 0) == 0) emu::mma_int::sp_s4u4_sat_k64(d, x, y, d, e_use[l], psel);
        else if (tag.rfind("sp_u4u4_sat_k64_", 0) == 0) emu::mma_int::sp_u4u4_sat_k64(d, x, y, d, e_use[l], psel);
        else emu::stop("unknown extra sparse int tag");
        memcpy(&got[l * 4], d, 16);
      } else if (is_m8) {
        int d[2] = {static_cast<int>(c[l * 2]), static_cast<int>(c[l * 2 + 1])};
        if (tag == "d_m8n8k16_u8s8_sat") emu::mma_int::m8_k16_u8s8_sat(d, a[l], b[l], d);
        else if (tag == "d_m8n8k16_s8u8_sat") emu::mma_int::m8_k16_s8u8_sat(d, a[l], b[l], d);
        else if (tag == "d_m8n8k16_u8u8_sat") emu::mma_int::m8_k16_u8u8_sat(d, a[l], b[l], d);
        else if (tag == "d_m8n8k32_u4s4_sat") emu::mma_int::m8_k32_u4s4_sat(d, a[l], b[l], d);
        else if (tag == "d_m8n8k32_s4u4_sat") emu::mma_int::m8_k32_s4u4_sat(d, a[l], b[l], d);
        else if (tag == "d_m8n8k32_u4u4_sat") emu::mma_int::m8_k32_u4u4_sat(d, a[l], b[l], d);
        else emu::stop("unknown extra m8 tag");
        got[l * 2] = static_cast<uint32_t>(d[0]); got[l * 2 + 1] = static_cast<uint32_t>(d[1]);
      } else {
        uint32_t x[2] = {a[l * 2], a[l * 2 + 1]}; int d[4]; memcpy(d, &c[l * 4], 16);
        if (tag == "d_m16n8k16_u8s8_sat") emu::mma_int::k16_u8s8_sat(d, x, b[l], d);
        else if (tag == "d_m16n8k16_s8u8_sat") emu::mma_int::k16_s8u8_sat(d, x, b[l], d);
        else if (tag == "d_m16n8k32_u4s4_sat") emu::mma_int::k32_u4s4_sat(d, x, b[l], d);
        else if (tag == "d_m16n8k32_s4u4_sat") emu::mma_int::k32_s4u4_sat(d, x, b[l], d);
        else emu::stop("unknown extra m16 tag");
        memcpy(&got[l * 4], d, 16);
      }
    });
    size_t d = 0;
    for (size_t i = 0; i < nc; ++i) d += (got[i] != want[i]);
    total_diff += d;
    ++sections;
  }
  printf("layer1_extra %zu sections, %zu total diff\n", sections, total_diff);
  expect(sections == 22 && total_diff == 0, "layer1_extra mismatch vs sm_89");
}

void layer1_device(const char* path) {
  std::ifstream in(path);
  if (!in) emu::stop("cannot open sm89_layer1.txt");
  size_t sections = 0, total_diff = 0;
  for (std::string tag; std::getline(in, tag);) {
    const bool is_sp = tag.rfind("sp_", 0) == 0;
    const bool is_m8 = tag.rfind("d_m8n8", 0) == 0;
    const bool is_short_sp = tag.find("_k32_p") != std::string::npos || tag.find("_k64_p") != std::string::npos;
    const size_t na = is_sp ? (is_short_sp ? 64 : 128) : (is_m8 ? 32 : 64);
    const size_t nb = is_sp ? (is_short_sp ? 64 : 128) : 32;
    const size_t nc = is_m8 ? 64 : 128;
    const auto a = read_words(in, "a", na);
    const auto b = read_words(in, "b", nb);
    const auto e = is_sp ? read_words(in, "e", 32) : std::vector<uint32_t>{};
    const auto c = read_words(in, "c", nc);
    const auto want = read_words(in, "d", nc);
    const uint32_t psel = (is_short_sp && tag.size() >= 3 && tag[tag.size() - 2] == 'p') ? static_cast<uint32_t>(tag.back() - '0') : 0u;
    std::vector<uint32_t> got(nc);
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      if (is_sp && is_short_sp) {
        uint32_t x[2] = {a[l * 2], a[l * 2 + 1]}, y[2] = {b[l * 2], b[l * 2 + 1]};
        int v[4], d[4]; memcpy(v, &c[l * 4], 16);
        if (tag.rfind("sp_s8_k32_", 0) == 0) emu::mma_int::sp_s8_k32(d, x, y, v, e[l], psel);
        else if (tag.rfind("sp_s8_sat_k32_", 0) == 0) emu::mma_int::sp_s8_sat_k32(d, x, y, v, e[l], psel);
        else if (tag.rfind("sp_s4_k64_", 0) == 0) emu::mma_int::sp_s4_k64(d, x, y, v, e[l], psel);
        else if (tag.rfind("sp_s4_sat_k64_", 0) == 0) emu::mma_int::sp_s4_sat_k64(d, x, y, v, e[l], psel);
        else emu::stop("unknown short sparse int tag");
        memcpy(&got[l * 4], d, 16);
      } else if (is_sp) {
        uint32_t x[4], y[4]; int v[4], d[4];
        memcpy(x, &a[l * 4], 16); memcpy(y, &b[l * 4], 16); memcpy(v, &c[l * 4], 16);
        if (tag == "sp_s8s8_k64") emu::mma_int::sp_s8_k64(d, x, y, v, e[l]);
        else if (tag == "sp_u8s8_k64") emu::mma_int::sp_u8s8_k64(d, x, y, v, e[l]);
        else if (tag == "sp_s8u8_k64") emu::mma_int::sp_s8u8_k64(d, x, y, v, e[l]);
        else if (tag == "sp_u8u8_k64") emu::mma_int::sp_u8u8_k64(d, x, y, v, e[l]);
        else if (tag == "sp_s8s8_sat_k64") emu::mma_int::sp_s8s8_sat_k64(d, x, y, v, e[l]);
        else if (tag == "sp_u8s8_sat_k64") emu::mma_int::sp_u8s8_sat_k64(d, x, y, v, e[l]);
        else if (tag == "sp_s8u8_sat_k64") emu::mma_int::sp_s8u8_sat_k64(d, x, y, v, e[l]);
        else if (tag == "sp_u8u8_sat_k64") emu::mma_int::sp_u8u8_sat_k64(d, x, y, v, e[l]);
        else if (tag == "sp_s4s4_k128") emu::mma_int::sp_s4s4_k128(d, x, y, v, e[l]);
        else if (tag == "sp_u4s4_k128") emu::mma_int::sp_u4s4_k128(d, x, y, v, e[l]);
        else if (tag == "sp_s4u4_k128") emu::mma_int::sp_s4u4_k128(d, x, y, v, e[l]);
        else if (tag == "sp_u4u4_k128") emu::mma_int::sp_u4u4_k128(d, x, y, v, e[l]);
        else if (tag == "sp_s4s4_sat_k128") emu::mma_int::sp_s4s4_sat_k128(d, x, y, v, e[l]);
        else if (tag == "sp_u4s4_sat_k128") emu::mma_int::sp_u4s4_sat_k128(d, x, y, v, e[l]);
        else if (tag == "sp_s4u4_sat_k128") emu::mma_int::sp_s4u4_sat_k128(d, x, y, v, e[l]);
        else if (tag == "sp_u4u4_sat_k128") emu::mma_int::sp_u4u4_sat_k128(d, x, y, v, e[l]);
        else emu::stop("unknown sparse int tag");
        memcpy(&got[l * 4], d, 16);
      } else if (is_m8) {
        int v[2] = {static_cast<int>(c[l * 2]), static_cast<int>(c[l * 2 + 1])}, d[2];
        if (tag == "d_m8n8k16_s8s8") emu::mma_int::m8_k16_s8s8(d, a[l], b[l], v);
        else if (tag == "d_m8n8k16_u8s8") emu::mma_int::m8_k16_u8s8(d, a[l], b[l], v);
        else if (tag == "d_m8n8k16_s8u8") emu::mma_int::m8_k16_s8u8(d, a[l], b[l], v);
        else if (tag == "d_m8n8k16_u8u8") emu::mma_int::m8_k16_u8u8(d, a[l], b[l], v);
        else if (tag == "d_m8n8k16_s8s8_sat") emu::mma_int::m8_k16_s8s8_sat(d, a[l], b[l], v);
        else if (tag == "d_m8n8k32_s4s4") emu::mma_int::m8_k32_s4s4(d, a[l], b[l], v);
        else if (tag == "d_m8n8k32_u4s4") emu::mma_int::m8_k32_u4s4(d, a[l], b[l], v);
        else if (tag == "d_m8n8k32_s4u4") emu::mma_int::m8_k32_s4u4(d, a[l], b[l], v);
        else if (tag == "d_m8n8k32_u4u4") emu::mma_int::m8_k32_u4u4(d, a[l], b[l], v);
        else if (tag == "d_m8n8k32_s4s4_sat") emu::mma_int::m8_k32_s4s4_sat(d, a[l], b[l], v);
        else if (tag == "d_m8n8k128_b1_xor") emu::mma_int::m8_b1_xor(d, a[l], b[l], v);
        else if (tag == "d_m8n8k128_b1_and") emu::mma_int::m8_b1_and(d, a[l], b[l], v);
        else emu::stop("unknown m8n8 tag");
        got[l * 2] = static_cast<uint32_t>(d[0]); got[l * 2 + 1] = static_cast<uint32_t>(d[1]);
      } else {
        uint32_t x[2] = {a[l * 2], a[l * 2 + 1]};
        int v[4], d[4]; memcpy(v, &c[l * 4], 16);
        if (tag == "d_m16n8k16_s8s8") emu::mma_int::k16_s8s8(d, x, b[l], v);
        else if (tag == "d_m16n8k16_u8s8") emu::mma_int::k16_u8s8(d, x, b[l], v);
        else if (tag == "d_m16n8k16_s8u8") emu::mma_int::k16_s8u8(d, x, b[l], v);
        else if (tag == "d_m16n8k16_u8u8") emu::mma_int::k16_u8u8(d, x, b[l], v);
        else if (tag == "d_m16n8k16_s8s8_sat") emu::mma_int::k16_s8s8_sat(d, x, b[l], v);
        else if (tag == "d_m16n8k16_u8u8_sat") emu::mma_int::k16_u8u8_sat(d, x, b[l], v);
        else if (tag == "d_m16n8k32_s4s4") emu::mma_int::k32_s4s4(d, x, b[l], v);
        else if (tag == "d_m16n8k32_u4s4") emu::mma_int::k32_u4s4(d, x, b[l], v);
        else if (tag == "d_m16n8k32_s4u4") emu::mma_int::k32_s4u4(d, x, b[l], v);
        else if (tag == "d_m16n8k32_u4u4") emu::mma_int::k32_u4u4(d, x, b[l], v);
        else if (tag == "d_m16n8k32_s4s4_sat") emu::mma_int::k32_s4s4_sat(d, x, b[l], v);
        else if (tag == "d_m16n8k32_u4u4_sat") emu::mma_int::k32_u4u4_sat(d, x, b[l], v);
        else emu::stop("unknown m16n8 short int tag");
        memcpy(&got[l * 4], d, 16);
      }
    });
    size_t d = 0;
    for (size_t i = 0; i < nc; ++i) d += (got[i] != want[i]);
    printf("%-22s %zu/%zu diff\n", tag.c_str(), d, nc);
    total_diff += d;
    ++sections;
  }
  expect(sections == 46 && total_diff == 0, "layer1_device mismatch vs sm_89");
}

void reject_sp_s8_k32_psel2() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[2] = {}, b[2] = {}; int c[4] = {}, d[4] = {};
    emu::mma_int::sp_s8_k32(d, a, b, c, 0x44444444u, 2u);
  });
}

void reject_sp_s4_k128_psel1() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[4] = {}; int c[4] = {}, d[4] = {};
    emu::mma_int::sp_s4s4_k128(d, a, b, c, 0x44444444u, 1u);
  });
}
void reject_int_null() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[4] = {}; int c[4] = {};
    emu::mma_int::sp_s8_k64(nullptr, a, b, c, 0x44444444u);
  });
}
void reject_int_unaligned() {
  emu::run_grid(1, 32, 0, [&] {
    alignas(16) uint8_t buf[32] = {};
    uint32_t a[4] = {}, b[4] = {}; int c[4] = {};
    emu::mma_int::sp_s8_k64(reinterpret_cast<int*>(buf + 2), a, b, c, 0x44444444u);
  });
}
void reject_int_psel_disagree() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[2] = {}, b[2] = {}; int c[4] = {}, d[4] = {};
    emu::mma_int::sp_s8_k32(d, a, b, c, 0x44444444u, threadIdx.x == 1 ? 1u : 0u);
  });
}
void reject_sp_s4_dup_meta() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[4] = {}; int c[4] = {}, d[4] = {};
    emu::mma_int::sp_s4s4_k128(d, a, b, c, 0x44444440u, 0u);
  });
}

void reject_host() {
  uint32_t a[4] = {}, b[2] = {};
  int d[4] = {}, c[4] = {};
  emu::mma_int::u8s8(d, a, b, c);
}
void compat() {
  uint32_t ref_u8[128] = {}, ref_sp8[128] = {}, ref_sp4[128] = {}, ref_s32[128] = {}, ref_m8[64] = {}, ref_b1x[128] = {}, ref_b1a[128] = {};
  uint32_t got_u8[2][2][128] = {}, got_sp8[2][2][128] = {}, got_sp4[2][2][128] = {}, got_s32[2][2][128] = {}, got_m8[2][2][64] = {}, got_b1x[2][2][128] = {}, got_b1a[2][2][128] = {};
  uint32_t* ds = reinterpret_cast<uint32_t*>(shared);
  emu::run_grid(1, 32, 0, [&] {
    const uint32_t l = threadIdx.x;
    uint32_t a[4] = {0x01020304u ^ l, 0xF0E1D2C3u, 0x11223344u, 0x807F01FFu ^ l};
    uint32_t b[4] = {0x02040608u, 0x10203040u ^ l, 0xFF01FE02u, 0x05060708u};
    int c[4] = {static_cast<int>(l), -3, 17, 0}, d[4] = {};
    emu::mma_int::u8s8(d, a, b, c);
    memcpy(&ref_u8[l * 4], d, 16);
    emu::mma_int::sp_s8_k64(d, a, b, c, 0xE4E4E4E4u, 0u);
    memcpy(&ref_sp8[l * 4], d, 16);
    emu::mma_int::sp_s4s4_k128(d, a, b, c, 0x4E4E4E4Eu, 0u);
    memcpy(&ref_sp4[l * 4], d, 16);
    uint32_t a2[2] = {a[0], a[1]}, b2[2] = {b[0], b[1]};
    emu::mma_int::sp_s8_k32(d, a2, b2, c, 0x4E4E4E4Eu, 1u);
    memcpy(&ref_s32[l * 4], d, 16);
    int dm[2] = {7, -9};
    emu::mma_int::m8_b1_xor(dm, a[0], b[0], dm);
    memcpy(&ref_m8[l * 2], dm, 8);
    int db1[4] = {1, 2, 3, 4};
    emu::mma_int::k128_b1_xor(db1, a2, b2[0], db1);
    memcpy(&ref_b1x[l * 4], db1, 16);
    emu::mma_int::k128_b1_and(db1, a2, b2[0], db1);
    memcpy(&ref_b1a[l * 4], db1, 16);
  });
  emu::run_grid(2, 64, 2048, [&] {
    const uint32_t blk = blockIdx.x, w = threadIdx.x / 32u, l = threadIdx.x % 32u;
    ds[threadIdx.x * 4] = 0x01020304u ^ l;
    ds[threadIdx.x * 4 + 1] = 0xF0E1D2C3u;
    ds[threadIdx.x * 4 + 2] = 0x11223344u;
    ds[threadIdx.x * 4 + 3] = 0x807F01FFu ^ l;
    __syncthreads();
    uint32_t a[4] = {ds[threadIdx.x * 4], ds[threadIdx.x * 4 + 1], ds[threadIdx.x * 4 + 2], ds[threadIdx.x * 4 + 3]};
    uint32_t b[4] = {0x02040608u, 0x10203040u ^ l, 0xFF01FE02u, 0x05060708u};
    int c[4] = {static_cast<int>(l), -3, 17, 0}, d[4] = {};
    emu::mma_int::u8s8(d, a, b, c);
    memcpy(&got_u8[blk][w][l * 4], d, 16);
    emu::mma_int::sp_s8_k64(d, a, b, c, 0xE4E4E4E4u, 0u);
    memcpy(&got_sp8[blk][w][l * 4], d, 16);
    emu::mma_int::sp_s4s4_k128(d, a, b, c, 0x4E4E4E4Eu, 0u);
    memcpy(&got_sp4[blk][w][l * 4], d, 16);
    uint32_t a2[2] = {a[0], a[1]}, b2[2] = {b[0], b[1]};
    emu::mma_int::sp_s8_k32(d, a2, b2, c, 0x4E4E4E4Eu, 1u);
    memcpy(&got_s32[blk][w][l * 4], d, 16);
    int dm[2] = {7, -9};
    emu::mma_int::m8_b1_xor(dm, a[0], b[0], dm);
    memcpy(&got_m8[blk][w][l * 2], dm, 8);
    int db1[4] = {1, 2, 3, 4};
    emu::mma_int::k128_b1_xor(db1, a2, b2[0], db1);
    memcpy(&got_b1x[blk][w][l * 4], db1, 16);
    emu::mma_int::k128_b1_and(db1, a2, b2[0], db1);
    memcpy(&got_b1a[blk][w][l * 4], db1, 16);
  });
  for (int blk = 0; blk < 2; ++blk)
    for (int w = 0; w < 2; ++w) {
      for (int i = 0; i < 128; ++i) {
        expect(got_u8[blk][w][i] == ref_u8[i], "compat u8s8 mismatch");
        expect(got_sp8[blk][w][i] == ref_sp8[i], "compat sp_s8_k64 mismatch");
        expect(got_sp4[blk][w][i] == ref_sp4[i], "compat sp_s4s4_k128 mismatch");
        expect(got_s32[blk][w][i] == ref_s32[i], "compat sp_s8_k32 mismatch");
        expect(got_b1x[blk][w][i] == ref_b1x[i], "compat k128_b1_xor mismatch");
        expect(got_b1a[blk][w][i] == ref_b1a[i], "compat k128_b1_and mismatch");
      }
      for (int i = 0; i < 64; ++i) expect(got_m8[blk][w][i] == ref_m8[i], "compat m8_b1_xor mismatch");
    }
}
void reject_sp_s4_k64_psel2() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[2] = {}, b[2] = {}; int c[4] = {}, d[4] = {};
    emu::mma_int::sp_s4_k64(d, a, b, c, 0x44444444u, 2u);
  });
}
void reject_sp_s8_k64_psel1() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[4] = {}; int c[4] = {}, d[4] = {};
    emu::mma_int::sp_s8_k64(d, a, b, c, 0x44444444u, 1u);
  });
}
void reject_sp_s8_k32_dup_meta() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[2] = {}, b[2] = {}; int c[4] = {}, d[4] = {};
    emu::mma_int::sp_s8_k32(d, a, b, c, 0x44444440u, 0u);
  });
}
void reject_sp_s4_dup_meta_high() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[4] = {}; int c[4] = {}, d[4] = {};
    const uint32_t meta = threadIdx.x == 31 ? 0x44444440u : 0x44444444u;
    emu::mma_int::sp_s4s4_k128(d, a, b, c, meta, 0u);
  });
}
void reject_k16_s8s8_null() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[2] = {}; int c[4] = {};
    emu::mma_int::k16_s8s8(nullptr, a, 0u, c);
  });
}
void reject_m8_k16_s8s8_null() {
  emu::run_grid(1, 32, 0, [&] {
    int c[2] = {};
    emu::mma_int::m8_k16_s8s8(nullptr, 0u, 0u, c);
  });
}
void reject_m8_b1_xor_unaligned() {
  emu::run_grid(1, 32, 0, [&] {
    alignas(16) uint8_t buf[16] = {};
    int c[2] = {};
    emu::mma_int::m8_b1_xor(reinterpret_cast<int*>(buf + 2), 0u, 0u, c);
  });
}
void reject_int_partial_warp() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[4] = {}; int c[4] = {}, d[4] = {};
    if (threadIdx.x < 31) emu::mma_int::sp_s8_k64(d, a, b, c, 0x44444444u, 0u);
  });
}
void b1_device(const char* path) {
  std::ifstream in(path);
  if (!in) emu::stop("cannot open sm89_layer1_b1.txt");
  size_t sections = 0, diff = 0;
  for (std::string tag; std::getline(in, tag);) {
    const auto a = read_words(in, "a", 64), b = read_words(in, "b", 32);
    const auto c = read_words(in, "c", 128), want = read_words(in, "d", 128);
    std::vector<uint32_t> got(128);
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t x[2] = {a[l * 2], a[l * 2 + 1]};
      int d[4]; memcpy(d, &c[l * 4], 16);
      if (tag == "d_m16n8k128_b1_xor") emu::mma_int::k128_b1_xor(d, x, b[l], d);
      else if (tag == "d_m16n8k128_b1_and") emu::mma_int::k128_b1_and(d, x, b[l], d);
      else emu::stop("unknown b1 tag");
      memcpy(&got[l * 4], d, 16);
    });
    for (size_t i = 0; i < 128; ++i) diff += (got[i] != want[i]);
    ++sections;
  }
  printf("layer1_b1 %zu sections, %zu diff\n", sections, diff);
  expect(sections == 2 && diff == 0, "layer1_b1 mismatch vs sm_89");
}
void rule_oracle(const char* sat_path, const char* l1_path) {
  // Wrong-model discriminators directly on REAL sm_89 captures:
  // 1) wrapping mod 2^32 and 1xK single-pass must FAIL on sm89_sat.txt (s8s8_sat, s4s4_sat).
  size_t sat_wrap_diff = 0, sat_1p_diff = 0;
  {
    std::ifstream in(sat_path);
    if (!in) emu::stop("cannot open sm89_sat.txt");
    for (std::string tag; std::getline(in, tag);) {
      const auto a = read_words(in, "a", 128), b = read_words(in, "b", 64);
      const auto c = read_words(in, "c", 128), want = read_words(in, "d", 128);
      if (tag != "s8s8_sat" && tag != "s4s4_sat") continue;
      const bool is_s4 = tag == "s4s4_sat";
      const uint32_t K = is_s4 ? 64u : 32u, EPW = is_s4 ? 8u : 4u;
      int mat_a[16][64] = {}, mat_b[8][64] = {};
      for (uint32_t l = 0; l < 32; ++l) {
        const uint32_t g = l / 4, t = l % 4;
        for (uint32_t h = 0; h < 2; ++h)
          for (uint32_t i = 0; i < EPW; ++i) {
            const uint32_t k = (K / 2) * h + EPW * t + i;
            mat_a[g][k] = is_s4 ? emu::mma_int::detail::nibble(a[l * 4 + 2 * h], i, true) : emu::mma_int::detail::byte(a[l * 4 + 2 * h], i, true);
            mat_a[g + 8][k] = is_s4 ? emu::mma_int::detail::nibble(a[l * 4 + 2 * h + 1], i, true) : emu::mma_int::detail::byte(a[l * 4 + 2 * h + 1], i, true);
            mat_b[g][k] = is_s4 ? emu::mma_int::detail::nibble(b[l * 2 + h], i, true) : emu::mma_int::detail::byte(b[l * 2 + h], i, true);
          }
      }
      for (uint32_t l = 0; l < 32; ++l)
        for (uint32_t j = 0; j < 4; ++j) {
          const uint32_t row = l / 4 + 8 * (j / 2), col = 2 * (l % 4) + j % 2;
          uint32_t wsum = c[l * 4 + j];
          int64_t ssum = static_cast<int32_t>(c[l * 4 + j]);
          for (uint32_t k = 0; k < K; ++k) { wsum += uint32_t(mat_a[row][k] * mat_b[col][k]); ssum += int64_t(mat_a[row][k]) * mat_b[col][k]; }
          ssum = ssum > INT32_MAX ? INT32_MAX : (ssum < INT32_MIN ? INT32_MIN : ssum);
          sat_wrap_diff += (wsum != want[l * 4 + j]);
          sat_1p_diff += (static_cast<uint32_t>(static_cast<int32_t>(ssum)) != want[l * 4 + j]);
        }
    }
  }
  // 2) non-bytepair (base_k + i0 + sub) must FAIL on real sm89_layer1.txt sp_s4s4_k128.
  size_t non_bp_diff = 0;
  {
    std::ifstream in(l1_path);
    if (!in) emu::stop("cannot open sm89_layer1.txt");
    for (std::string tag; std::getline(in, tag);) {
      const bool is_sp = tag.rfind("sp_", 0) == 0, is_m8 = tag.rfind("d_m8n8", 0) == 0;
      const bool is_short = tag.find("_k32_p") != std::string::npos || tag.find("_k64_p") != std::string::npos;
      const auto a = read_words(in, "a", is_sp ? (is_short ? 64 : 128) : (is_m8 ? 32 : 64));
      const auto b = read_words(in, "b", is_sp ? (is_short ? 64 : 128) : 32);
      const auto e = is_sp ? read_words(in, "e", 32) : std::vector<uint32_t>{};
      const auto c = read_words(in, "c", is_m8 ? 64 : 128), want = read_words(in, "d", is_m8 ? 64 : 128);
      if (tag != "sp_s4s4_k128") continue;
      int ma[16][128] = {}, mb[8][128] = {};
      for (uint32_t l = 0; l < 32; ++l) {
        const uint32_t g = l / 4, t = l % 4;
        for (uint32_t h = 0; h < 2; ++h)
          for (uint32_t rr = 0; rr < 2; ++rr)
            for (uint32_t p = 0; p < 2; ++p) {
              const uint32_t sel = (e[g * 4 + 2 * h + rr] >> (8 * t + 4 * p)) & 0xFu;
              const uint32_t i0 = sel & 3u, i1 = (sel >> 2) & 3u, bk = 64 * h + 16 * t + 8 * p;
              for (uint32_t sub = 0; sub < 2; ++sub) {
                ma[g + 8 * rr][bk + i0 + sub] = emu::mma_int::detail::nibble(a[l * 4 + 2 * h + rr], 4 * p + sub, true);
                ma[g + 8 * rr][bk + i1 + sub] = emu::mma_int::detail::nibble(a[l * 4 + 2 * h + rr], 4 * p + 2 + sub, true);
              }
            }
        for (uint32_t reg = 0; reg < 4; ++reg)
          for (uint32_t j = 0; j < 8; ++j) mb[g][32 * reg + 8 * t + j] = emu::mma_int::detail::nibble(b[l * 4 + reg], j, true);
      }
      for (uint32_t l = 0; l < 32; ++l)
        for (uint32_t j = 0; j < 4; ++j) {
          uint32_t s = c[l * 4 + j];
          for (uint32_t k = 0; k < 128; ++k) s += uint32_t(ma[l / 4 + 8 * (j / 2)][k] * mb[2 * (l % 4) + j % 2][k]);
          non_bp_diff += (s != want[l * 4 + j]);
        }
    }
  }
  printf("int_oracle sat_wrap_diff=%zu sat_1p_diff=%zu non_bytepair_diff=%zu\n", sat_wrap_diff, sat_1p_diff, non_bp_diff);
  expect(sat_wrap_diff > 0 && sat_1p_diff > 0 && non_bp_diff > 0, "int wrong-model oracle failed to distinguish");
}
void places() {
  static constexpr uint8_t kPairs[12] = {0x4, 0x8, 0xC, 0x1, 0x9, 0xD, 0x2, 0x6, 0xE, 0x3, 0x7, 0xB};
  uint64_t rng = 0x94D049BB133111EFull;
  auto draw = [&](uint32_t n) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return static_cast<int>((rng >> 33) % n); };
  // All 128 outputs across all 12 ordered 2:4 pairs for sp_s8_k64/u8s8/s8u8/u8u8 and sp_s4_k128 (all 4 signs).
  int ad8[16][64] = {}, bd8[8][64] = {}, ad4[16][128] = {}, bd4[8][128] = {}, cd[16][8] = {};
  uint32_t a8w[32][4] = {}, b8w[32][4] = {}, a4w[32][4] = {}, b4w[32][4] = {}, meta[32] = {};
  for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) cd[m][n] = draw(201) - 100;
  for (uint32_t l = 0; l < 32; ++l) {
    const uint32_t g = l / 4, t = l % 4;
    for (uint32_t h = 0; h < 2; ++h)
      for (uint32_t rr = 0; rr < 2; ++rr)
        for (uint32_t p = 0; p < 2; ++p) {
          const uint8_t pr = kPairs[(g * 3 + h * 5 + rr * 7 + t + p * 2) % 12];
          meta[g * 4 + 2 * h + rr] |= uint32_t(pr) << (8 * t + 4 * p);
          const uint32_t i0 = pr & 3u, i1 = (pr >> 2) & 3u;
          const int x0 = draw(15) + 1, x1 = draw(15) + 1;  // positive fits both s8/u8
          a8w[l][2 * h + rr] |= (uint32_t(x0) << (8 * (2 * p))) | (uint32_t(x1) << (8 * (2 * p + 1)));
          ad8[g + 8 * rr][32 * h + 8 * t + 4 * p + i0] = x0;
          ad8[g + 8 * rr][32 * h + 8 * t + 4 * p + i1] = x1;
          for (uint32_t sub = 0; sub < 2; ++sub) {
            const int n0 = draw(7) + 1, n1 = draw(7) + 1;  // positive fits both s4/u4
            a4w[l][2 * h + rr] |= (uint32_t(n0) << (4 * (4 * p + sub))) | (uint32_t(n1) << (4 * (4 * p + 2 + sub)));
            ad4[g + 8 * rr][64 * h + 16 * t + 8 * p + 2 * i0 + sub] = n0;
            ad4[g + 8 * rr][64 * h + 16 * t + 8 * p + 2 * i1 + sub] = n1;
          }
        }
    for (uint32_t reg = 0; reg < 4; ++reg) {
      for (uint32_t j = 0; j < 4; ++j) { const int v = draw(15) + 1; b8w[l][reg] |= uint32_t(v) << (8 * j); bd8[g][16 * reg + 4 * t + j] = v; }
      for (uint32_t j = 0; j < 8; ++j) { const int v = draw(7) + 1; b4w[l][reg] |= uint32_t(v) << (4 * j); bd4[g][32 * reg + 8 * t + j] = v; }
    }
  }
  int o8[4][16][8] = {}, o4[4][16][8] = {};
  emu::run_grid(1, 32, 0, [&] {
    const uint32_t l = threadIdx.x, g = l / 4, t = l % 4;
    int c[4], d[4];
    for (uint32_t r = 0; r < 4; ++r) c[r] = cd[g + 8 * (r / 2)][2 * t + r % 2];
    emu::mma_int::sp_s8_k64(d, a8w[l], b8w[l], c, meta[l]); for (int r = 0; r < 4; ++r) o8[0][g + 8 * (r / 2)][2 * t + r % 2] = d[r];
    emu::mma_int::sp_u8s8_k64(d, a8w[l], b8w[l], c, meta[l]); for (int r = 0; r < 4; ++r) o8[1][g + 8 * (r / 2)][2 * t + r % 2] = d[r];
    emu::mma_int::sp_s8u8_k64(d, a8w[l], b8w[l], c, meta[l]); for (int r = 0; r < 4; ++r) o8[2][g + 8 * (r / 2)][2 * t + r % 2] = d[r];
    emu::mma_int::sp_u8u8_k64(d, a8w[l], b8w[l], c, meta[l]); for (int r = 0; r < 4; ++r) o8[3][g + 8 * (r / 2)][2 * t + r % 2] = d[r];
    emu::mma_int::sp_s4s4_k128(d, a4w[l], b4w[l], c, meta[l]); for (int r = 0; r < 4; ++r) o4[0][g + 8 * (r / 2)][2 * t + r % 2] = d[r];
    emu::mma_int::sp_u4s4_k128(d, a4w[l], b4w[l], c, meta[l]); for (int r = 0; r < 4; ++r) o4[1][g + 8 * (r / 2)][2 * t + r % 2] = d[r];
    emu::mma_int::sp_s4u4_k128(d, a4w[l], b4w[l], c, meta[l]); for (int r = 0; r < 4; ++r) o4[2][g + 8 * (r / 2)][2 * t + r % 2] = d[r];
    emu::mma_int::sp_u4u4_k128(d, a4w[l], b4w[l], c, meta[l]); for (int r = 0; r < 4; ++r) o4[3][g + 8 * (r / 2)][2 * t + r % 2] = d[r];
  });
  for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) {
    int s8 = cd[m][n], s4 = cd[m][n];
    for (int k = 0; k < 64; ++k) s8 += ad8[m][k] * bd8[n][k];
    for (int k = 0; k < 128; ++k) s4 += ad4[m][k] * bd4[n][k];
    for (int q = 0; q < 4; ++q) {
      expect(o8[q][m][n] == s8, "places sp_s8_k64 mismatch");
      expect(o4[q][m][n] == s4, "places sp_s4_k128 mismatch");
    }
  }
  // m16n8k128 b1 xor/and across all 128 outputs.
  uint32_t ab[16][4], bb[8][4];
  for (int m = 0; m < 16; ++m) for (int k = 0; k < 4; ++k) ab[m][k] = static_cast<uint32_t>(draw(0x7FFFFFFF));
  for (int n = 0; n < 8; ++n) for (int k = 0; k < 4; ++k) bb[n][k] = static_cast<uint32_t>(draw(0x7FFFFFFF));
  int ox[16][8] = {}, oa[16][8] = {};
  emu::run_grid(1, 32, 0, [&] {
    const uint32_t l = threadIdx.x, g = l / 4, t = l % 4;
    uint32_t x[2] = {ab[g][t], ab[g + 8][t]}; int c[4], d[4];
    for (uint32_t r = 0; r < 4; ++r) c[r] = cd[g + 8 * (r / 2)][2 * t + r % 2];
    emu::mma_int::k128_b1_xor(d, x, bb[g][t], c); for (int r = 0; r < 4; ++r) ox[g + 8 * (r / 2)][2 * t + r % 2] = d[r];
    emu::mma_int::k128_b1_and(d, x, bb[g][t], c); for (int r = 0; r < 4; ++r) oa[g + 8 * (r / 2)][2 * t + r % 2] = d[r];
  });
  for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) {
    int sx = cd[m][n], sa = cd[m][n];
    for (int k = 0; k < 4; ++k) sx += __builtin_popcount(ab[m][k] ^ bb[n][k]), sa += __builtin_popcount(ab[m][k] & bb[n][k]);
    expect(ox[m][n] == sx && oa[m][n] == sa, "places k128_b1 mismatch");
  }
  // Short sparse sp_s8_k32 & sp_s4_k64 (psel 0..1, poisoned unselected lanes) + dense k16/k32/m8_k16/m8_k32/m8_b1.
  for (uint32_t psel = 0; psel < 2; ++psel) {
    int s8a[16][32] = {}, s8b[8][32] = {}, s4a[16][64] = {}, s4b[8][64] = {};
    uint32_t w8a[32][2] = {}, w8b[32][2] = {}, w4a[32][2] = {}, w4b[32][2] = {}, ms[32] = {};
    for (uint32_t l = 0; l < 32; ++l) {
      const uint32_t g = l / 4, t = l % 4;
      for (uint32_t rr = 0; rr < 2; ++rr)
        for (uint32_t p = 0; p < 2; ++p) {
          const uint8_t pr = kPairs[(g * 3 + rr * 5 + t * 2 + p + psel) % 12];
          ms[g * 4 + 2 * psel + rr] |= uint32_t(pr) << (8 * t + 4 * p);
          const uint32_t i0 = pr & 3u, i1 = (pr >> 2) & 3u;
          const int x0 = draw(15) + 1, x1 = draw(15) + 1;
          w8a[l][rr] |= (uint32_t(x0) << (8 * (2 * p))) | (uint32_t(x1) << (8 * (2 * p + 1)));
          s8a[g + 8 * rr][8 * t + 4 * p + i0] = x0; s8a[g + 8 * rr][8 * t + 4 * p + i1] = x1;
          for (uint32_t sub = 0; sub < 2; ++sub) {
            const int n0 = draw(7) + 1, n1 = draw(7) + 1;
            w4a[l][rr] |= (uint32_t(n0) << (4 * (4 * p + sub))) | (uint32_t(n1) << (4 * (4 * p + 2 + sub)));
            s4a[g + 8 * rr][16 * t + 8 * p + 2 * i0 + sub] = n0; s4a[g + 8 * rr][16 * t + 8 * p + 2 * i1 + sub] = n1;
          }
        }
      for (uint32_t reg = 0; reg < 2; ++reg) {
        for (uint32_t j = 0; j < 4; ++j) { const int v = draw(15) + 1; w8b[l][reg] |= uint32_t(v) << (8 * j); s8b[g][16 * reg + 4 * t + j] = v; }
        for (uint32_t j = 0; j < 8; ++j) { const int v = draw(7) + 1; w4b[l][reg] |= uint32_t(v) << (4 * j); s4b[g][32 * reg + 8 * t + j] = v; }
      }
    }
    int r8s[16][8] = {}, r4s[16][8] = {};
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x, g = l / 4, t = l % 4;
      int c[4], d[4]; for (uint32_t r = 0; r < 4; ++r) c[r] = cd[g + 8 * (r / 2)][2 * t + r % 2];
      emu::mma_int::sp_s8_k32(d, w8a[l], w8b[l], c, ms[l], psel); for (int r = 0; r < 4; ++r) r8s[g + 8 * (r / 2)][2 * t + r % 2] = d[r];
      emu::mma_int::sp_s4_k64(d, w4a[l], w4b[l], c, ms[l], psel); for (int r = 0; r < 4; ++r) r4s[g + 8 * (r / 2)][2 * t + r % 2] = d[r];
    });
    for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) {
      int sum8 = cd[m][n], sum4 = cd[m][n];
      for (int k = 0; k < 32; ++k) sum8 += s8a[m][k] * s8b[n][k];
      for (int k = 0; k < 64; ++k) sum4 += s4a[m][k] * s4b[n][k];
      expect(r8s[m][n] == sum8 && r4s[m][n] == sum4, "places sp_short mismatch");
    }
  }
  {
    int da8[16][16] = {}, db8[8][16] = {}, da4[16][32] = {}, db4[8][32] = {};
    uint32_t wa8[32][2] = {}, wb8[32] = {}, wa4[32][2] = {}, wb4[32] = {};
    for (uint32_t l = 0; l < 32; ++l) {
      const uint32_t g = l / 4, t = l % 4;
      for (uint32_t j = 0; j < 4; ++j) {
        const int a0 = draw(15) + 1, a1 = draw(15) + 1, b0 = draw(15) + 1;
        wa8[l][0] |= uint32_t(a0) << (8 * j); wa8[l][1] |= uint32_t(a1) << (8 * j); wb8[l] |= uint32_t(b0) << (8 * j);
        da8[g][4 * t + j] = a0; da8[g + 8][4 * t + j] = a1; db8[g][4 * t + j] = b0;
      }
      for (uint32_t j = 0; j < 8; ++j) {
        const int a0 = draw(7) + 1, a1 = draw(7) + 1, b0 = draw(7) + 1;
        wa4[l][0] |= uint32_t(a0) << (4 * j); wa4[l][1] |= uint32_t(a1) << (4 * j); wb4[l] |= uint32_t(b0) << (4 * j);
        da4[g][8 * t + j] = a0; da4[g + 8][8 * t + j] = a1; db4[g][8 * t + j] = b0;
      }
    }
    int rk16[16][8] = {}, rk32[16][8] = {}, rm16[8][8] = {}, rm32[8][8] = {}, rmx[8][8] = {}, rma[8][8] = {};
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x, g = l / 4, t = l % 4;
      int c[4], d[4], dm[2]; for (uint32_t r = 0; r < 4; ++r) c[r] = cd[g + 8 * (r / 2)][2 * t + r % 2];
      emu::mma_int::k16_s8s8(d, wa8[l], wb8[l], c); for (int r = 0; r < 4; ++r) rk16[g + 8 * (r / 2)][2 * t + r % 2] = d[r];
      emu::mma_int::k32_s4s4(d, wa4[l], wb4[l], c); for (int r = 0; r < 4; ++r) rk32[g + 8 * (r / 2)][2 * t + r % 2] = d[r];
      emu::mma_int::m8_k16_s8s8(dm, wa8[l][0], wb8[l], c); rm16[g][2 * t] = dm[0]; rm16[g][2 * t + 1] = dm[1];
      emu::mma_int::m8_k32_s4s4(dm, wa4[l][0], wb4[l], c); rm32[g][2 * t] = dm[0]; rm32[g][2 * t + 1] = dm[1];
      emu::mma_int::m8_b1_xor(dm, ab[g][t], bb[g][t], c); rmx[g][2 * t] = dm[0]; rmx[g][2 * t + 1] = dm[1];
      emu::mma_int::m8_b1_and(dm, ab[g][t], bb[g][t], c); rma[g][2 * t] = dm[0]; rma[g][2 * t + 1] = dm[1];
    });
    for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) {
      int s16 = cd[m][n], s32 = cd[m][n];
      for (int k = 0; k < 16; ++k) s16 += da8[m][k] * db8[n][k];
      for (int k = 0; k < 32; ++k) s32 += da4[m][k] * db4[n][k];
      expect(rk16[m][n] == s16 && rk32[m][n] == s32, "places k16/k32 mismatch");
      if (m < 8) {
        int sx = cd[m][n], sa = cd[m][n];
        for (int k = 0; k < 4; ++k) sx += __builtin_popcount(ab[m][k] ^ bb[n][k]), sa += __builtin_popcount(ab[m][k] & bb[n][k]);
        expect(rm16[m][n] == s16 && rm32[m][n] == s32 && rmx[m][n] == sx && rma[m][n] == sa, "places m8 mismatch");
      }
    }
  }
}
void reject_k128_b1_null() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[2] = {}; int c[4] = {};
    emu::mma_int::k128_b1_xor(nullptr, a, 0u, c);
  });
}
void reject_k128_b1_host() {
  uint32_t a[2] = {}; int c[4] = {}, d[4] = {};
  emu::mma_int::k128_b1_and(d, a, 0u, c);
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "device" && argc == 3) device(argv[2], 9);
  else if (mode == "sat" && argc == 3) device(argv[2], 8);
  else if (mode == "sparse" && argc == 3) sparse(argv[2]);
  else if (mode == "layer1" && argc == 3) layer1_device(argv[2]);
  else if (mode == "extra" && argc == 3) extra_device(argv[2]);
  else if (mode == "b1" && argc == 3) b1_device(argv[2]);
  else if (mode == "rule" && argc == 4) rule_oracle(argv[2], argv[3]);
  else if (mode == "places") places();
  else if (mode == "edges") edges();
  else if (mode == "compat") compat();
  else if (mode == "k128_b1_null") reject_k128_b1_null();
  else if (mode == "k128_b1_host") reject_k128_b1_host();
  else if (mode == "mma_int_host") reject_host();
  else if (mode == "sp_s8_k32_psel2") reject_sp_s8_k32_psel2();
  else if (mode == "sp_s4_k128_psel1") reject_sp_s4_k128_psel1();
  else if (mode == "mma_int_null") reject_int_null();
  else if (mode == "mma_int_unaligned") reject_int_unaligned();
  else if (mode == "mma_int_psel_disagree") reject_int_psel_disagree();
  else if (mode == "sp_s4_dup_meta") reject_sp_s4_dup_meta();
  else if (mode == "sp_s4_k64_psel2") reject_sp_s4_k64_psel2();
  else if (mode == "sp_s8_k64_psel1") reject_sp_s8_k64_psel1();
  else if (mode == "sp_s8_k32_dup_meta") reject_sp_s8_k32_dup_meta();
  else if (mode == "sp_s4_dup_meta_high") reject_sp_s4_dup_meta_high();
  else if (mode == "k16_s8s8_null") reject_k16_s8s8_null();
  else if (mode == "m8_k16_s8s8_null") reject_m8_k16_s8s8_null();
  else if (mode == "m8_b1_xor_unaligned") reject_m8_b1_xor_unaligned();
  else if (mode == "mma_int_partial_warp") reject_int_partial_warp();
  else return fprintf(stderr, "check device sm89.txt | sat sm89_sat.txt | sparse sm89_sp.txt | layer1 file | extra file | edges | compat | mma_int_host\n"), 2;
  return failures ? 1 : 0;
}
