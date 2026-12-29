// The tensor sums of a GB10: its own words, its rule by hand, and the places of the operands. See README.md.
//   check device gb10.txt   every word that a GB10 wrote, and that no other accumulation gives them
//   check rule              sums worked out by hand, one for each step of the rule, for FP16, BF16 and block-scaled E4M3
//   check places            which element goes where, with sums that every order and rounding leaves alone
//   check kept              exceptional values and existing boundary behavior
//   check underflow         captured GB10 alignment and signed-zero cases in E4M3 and BF16
#include "api.h"
#include "cuda_builtins.h"
#include "mma_gb10.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {
alignas(128) thread_local uint8_t shared[4096]; /* nothing but the emulator's guard */
using Bytes = std::vector<uint8_t>;
using emu::bits;

int failures = 0;
void expect(bool good, const std::string& what) {
  if (!good) fprintf(stderr, "mma_gb10: %s\n", what.c_str()), failures++;
}
std::string hex(float v) {
  char s[48];
  snprintf(s, sizeof s, "%08x (%a)", bits<uint32_t>(v), v);
  return s;
}

/* ---------- one instruction from whole matrices, by the maps that the PTX ISA gives ---------- */

struct Out {
  float d[16][8];
};
// 16 rows and 8 columns of K two-byte elements, K = 16. c == nullptr: zeros.
template <bool BF16>
Out k16(const uint16_t (&a)[16][16], const uint16_t (&b)[8][16], const Out* c = nullptr) {
  Out o;
  emu::run_grid(1, 32, 0, [&] {
    const uint32_t g = threadIdx.x / 4, t = threadIdx.x % 4;
    uint32_t x[4], y[2];
    float v[4];
    for (uint32_t r = 0; r < 4; r++) {
      const uint16_t* row = a[g + 8 * (r % 2)] + 8 * (r / 2) + 2 * t;
      x[r] = row[0] | (uint32_t)row[1] << 16;
      v[r] = c ? c->d[g + 8 * (r / 2)][2 * t + r % 2] : 0.0f;
    }
    for (uint32_t r = 0; r < 2; r++) y[r] = b[g][8 * r + 2 * t] | (uint32_t)b[g][8 * r + 2 * t + 1] << 16;
    BF16 ? emu::mma_gb10::bf16(v, x, y) : emu::mma_fp16(v, x, y);
    for (uint32_t r = 0; r < 4; r++) o.d[g + 8 * (r / 2)][2 * t + r % 2] = v[r];
  });
  return o;
}
// The same for E4M3 bytes, K = 32, a scale for each row and each column. The selectors say which lanes and bytes hold them; all others hold other scales.
template <uint32_t BA, uint32_t TA, uint32_t BB, uint32_t TB>
Out k32(const uint8_t (&a)[16][32], const uint8_t (&b)[8][32], const uint8_t (&sa)[16], const uint8_t (&sb)[8], const Out* c = nullptr) {
  Out o;
  emu::run_grid(1, 32, 0, [&] {
    const uint32_t g = threadIdx.x / 4, t = threadIdx.x % 4;
    uint32_t x[4], y[2], p = 0x51525354u, q = 0x61626364u;
    float v[4];
    for (uint32_t r = 0; r < 4; r++) memcpy(&x[r], a[g + 8 * (r % 2)] + 16 * (r / 2) + 4 * t, 4), v[r] = c ? c->d[g + 8 * (r / 2)][2 * t + r % 2] : 0.0f;
    for (uint32_t r = 0; r < 2; r++) memcpy(&y[r], b[g] + 16 * r + 4 * t, 4);
    if (t / 2 == TA) p = (p & ~(255u << (8 * BA))) | (uint32_t)sa[g + 8 * (t % 2)] << (8 * BA);
    if (t == TB) q = (q & ~(255u << (8 * BB))) | (uint32_t)sb[g] << (8 * BB);
    emu::mma_gb10::e4m3<BA, TA, BB, TB>(v, x, y, p, q);
    for (uint32_t r = 0; r < 4; r++) o.d[g + 8 * (r / 2)][2 * t + r % 2] = v[r];
  });
  return o;
}

/* ---------- the accumulations, in FP64 and not with the emulator's integers ---------- */

struct Way {
  const char* name;
  bool align;     /* cut the addends off below 2^(top - fraction) */
  int fraction;
  bool nearest;   /* round the sum to nearest, or toward zero */
};
constexpr Way kGb10 = {"the rule", true, 25, false};
constexpr Way kOther[] = {{"the exact sum, rounded to nearest", false, 0, true}, {"the exact sum, cut off", false, 0, false}, {"the rule, but rounded to nearest", true, 25, true},
                          {"the rule with 24 bits", true, 24, false}, {"the rule with 26 bits", true, 26, false}};

struct Number {
  double value;
  int exponent; /* the exponent field without its bias */
};
Number e4m3(uint8_t c) {
  const int field = c >> 3 & 15, e = std::max(field, 1) - 7;
  return {(c & 128 ? -1 : 1) * ldexp((c & 7) + (field ? 8 : 0), e - 3), e};
}
Number fp16(uint16_t c) {
  const int field = c >> 10 & 31, e = std::max(field, 1) - 15;
  return {(c & 0x8000 ? -1 : 1) * ldexp((c & 1023) + (field ? 1024 : 0), e - 10), e};
}
double cut(double v, double unit) { return trunc(v / unit) * unit; }
float to_fp32(double s, bool nearest) {
  if (s == 0 || nearest) return (float)s; /* the host rounds to nearest, ties to even */
  int e;
  frexp(s, &e);
  const double v = cut(s, ldexp(1.0, std::max(e - 24, -149)));
  return v == 0 ? 0.0f : (float)v;
}
// c + sum of a[k] * b[k] * 2^scale. Every sum here is exact in FP64, which is checked.
float add(const Way& way, float c, const std::vector<Number>& a, const std::vector<Number>& b, int scale) {
  int top = -10000;
  if (c != 0) top = std::max(ilogb(c), -126);
  for (size_t k = 0; k < a.size(); k++)
    if (a[k].value * b[k].value != 0) top = std::max(top, a[k].exponent + b[k].exponent + scale);
  if (top == -10000) return 0.0f;
  double s = 0, lost = 0;
  const auto plus = [&](double v) {
    if (way.align) v = cut(v, ldexp(1.0, std::max(top - way.fraction, -158)));
    const double r = s + v, t = r - s;
    lost += fabs(s - (r - t)) + fabs(v - t);
    s = r;
  };
  plus(c);
  for (size_t k = 0; k < a.size(); k++) plus(ldexp(a[k].value * b[k].value, scale));
  if (lost != 0) emu::stop("the reference lost a bit");
  return to_fp32(s, way.nearest);
}

/* ---------- device ---------- */

struct File {
  std::ifstream in;
  std::string line(const std::string& key) {
    std::string s;
    if (!std::getline(in, s) || s.compare(0, key.size() + 1, key + " ") != 0) emu::stop("gb10.txt: another line");
    return s.substr(key.size() + 1);
  }
  Bytes bytes(const std::string& key, size_t n) {
    const std::string s = line(key);
    Bytes b;
    for (size_t i = 0; i + 1 < s.size(); i += 2) b.push_back((uint8_t)std::stoul(s.substr(i, 2), nullptr, 16));
    if (b.size() != n) emu::stop("gb10.txt: a line of another length");
    return b;
  }
  std::vector<uint32_t> words(const std::string& key, size_t n) {
    const Bytes b = bytes(key, 4 * n);
    std::vector<uint32_t> w(n);
    for (size_t i = 0; i < 4 * n; i++) w[i / 4] = w[i / 4] << 8 | b[i];
    return w;
  }
};

/* What each accumulation gets wrong; the emulator and the rule must have none, every other one some. */
struct Score {
  size_t words = 0, emulator = 0, rule = 0, other[5] = {};
  void close(const char* what, bool sees_all) {
    printf("%-10s %4zu words of a GB10: %zu wrong here, %zu by the rule in FP64", what, words, emulator, rule);
    for (int i = 0; i < 5; i++) printf(", %zu by %s", other[i], kOther[i].name);
    printf("\n");
    expect(words && emulator == 0, std::string(what) + ": the emulator has other words than the GB10");
    expect(rule == 0, std::string(what) + ": the reference has other words than the GB10");
    for (int i = 0; i < 5; i++) expect(other[i] != 0 || !sees_all, std::string(what) + ": these words do not tell the rule from " + kOther[i].name);
  }
};

// As the benchmark's check8_mma has it: the lanes' registers as they were, D from zero.
void device_e4m3(File& f, const std::string& selectors, Score& score) {
  const std::vector<uint32_t> v = f.words("operands", 256), d = f.words("d", 128);
  std::vector<uint32_t> mine(128);
  int s[4];
  std::istringstream(selectors) >> s[0] >> s[1] >> s[2] >> s[3];
  emu::run_grid(1, 32, 0, [&] {
    const uint32_t l = threadIdx.x, *w = &v[8 * l];
    float c[4] = {};
    const uint32_t a[4] = {w[0], w[1], w[2], w[3]}, b[2] = {w[4], w[5]};
    if (selectors == "0 0 0 0") emu::mma_gb10::e4m3(c, a, b, w[6], w[7]);
    else if (selectors == "1 1 2 3") emu::mma_gb10::e4m3<1, 1, 2, 3>(c, a, b, w[6], w[7]);
    else if (selectors == "3 0 1 2") emu::mma_gb10::e4m3<3, 0, 1, 2>(c, a, b, w[6], w[7]);
    else if (selectors == "2 1 3 1") emu::mma_gb10::e4m3<2, 1, 3, 1>(c, a, b, w[6], w[7]);
    else emu::stop("gb10.txt: other selectors");
    memcpy(&mine[4 * l], c, 16);
  });
  const auto byte = [&](uint32_t lane, uint32_t word, uint32_t j) { return (uint8_t)(v[8 * lane + word] >> (8 * j)); };
  for (uint32_t l = 0; l < 32; l++)
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = l / 4 + 8 * (r / 2), column = 2 * (l % 4) + r % 2, at = 4 * l + r;
      std::vector<Number> a, b;
      for (uint32_t k = 0; k < 32; k++) {
        a.push_back(e4m3(byte(4 * (row % 8) + k / 4 % 4, 2 * (k / 16) + row / 8, k % 4)));
        b.push_back(e4m3(byte(4 * column + k / 4 % 4, 4 + k / 16, k % 4)));
      }
      const int scale = byte(4 * (row % 8) + 2 * s[1] + row / 8, 6, s[0]) + byte(4 * column + s[3], 7, s[2]) - 254;
      score.words++, score.emulator += mine[at] != d[at], score.rule += bits<uint32_t>(add(kGb10, 0, a, b, scale)) != d[at];
      for (int i = 0; i < 5; i++) score.other[i] += bits<uint32_t>(add(kOther[i], 0, a, b, scale)) != d[at];
    }
}

// A chain of MMAs of the MXFP8 product: C is what the last one left.
void device_chain(File& f, uint32_t steps, Score& score) {
  const Bytes a = f.bytes("a", 16 * 32 * steps), sa = f.bytes("scale_a", 16 * steps), b = f.bytes("b", 8 * 32 * steps), sb = f.bytes("scale_b", 8);
  const std::vector<uint32_t> d = f.words("d", 128);
  Out o = {};
  std::vector<std::vector<float>> all(6, std::vector<float>(128, 0.0f));
  for (uint32_t s = 0; s < steps; s++) {
    uint8_t x[16][32], y[8][32], p[16], q[8];
    for (uint32_t m = 0; m < 16; m++) memcpy(x[m], &a[(m * steps + s) * 32], 32), p[m] = sa[m * steps + s];
    for (uint32_t n = 0; n < 8; n++) memcpy(y[n], &b[(n * steps + s) * 32], 32), q[n] = sb[n];
    o = k32<0, 0, 0, 0>(x, y, p, q, &o);
    for (uint32_t i = 0; i < 128; i++) {
      std::vector<Number> u, v;
      for (uint32_t k = 0; k < 32; k++) u.push_back(e4m3(x[i / 8][k])), v.push_back(e4m3(y[i % 8][k]));
      for (int w = 0; w < 6; w++) all[w][i] = add(w ? kOther[w - 1] : kGb10, all[w][i], u, v, p[i / 8] + q[i % 8] - 254);
    }
  }
  for (uint32_t i = 0; i < 128; i++) {
    score.words++, score.emulator += bits<uint32_t>(o.d[i / 8][i % 8]) != d[i], score.rule += bits<uint32_t>(all[0][i]) != d[i];
    for (int w = 1; w < 6; w++) score.other[w - 1] += bits<uint32_t>(all[w][i]) != d[i];
  }
}

// Eight outputs of the second stage of an expert layer, with its steps: two MMAs a group of 32, the scale of the group, four ranges of 32 groups, the weight.
void device_fp16(File& f, Score& score) {
  constexpr uint32_t kGroups = 128;
  static const uint16_t code[8] = {0, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600}; /* E2M1 as FP16 */
  const float weight = bits<float>(f.words("weight", 1)[0]);
  const Bytes h = f.bytes("h", 2 * 32 * kGroups);
  uint16_t b[8][16];
  static uint16_t a[8][32 * kGroups];
  std::vector<Bytes> scales;
  std::vector<uint32_t> y;
  for (uint32_t m = 0; m < 8; m++) {
    const Bytes c = f.bytes("codes", 16 * kGroups);
    for (uint32_t k = 0; k < 32 * kGroups; k++) a[m][k] = (uint16_t)(code[c[k / 2] >> (4 * (k % 2)) & 7] | (c[k / 2] >> (4 * (k % 2)) & 8) << 12);
    scales.push_back(f.bytes("scales", kGroups));
    y.push_back(f.words("y", 1)[0]);
  }
  // The rows of the file are rows m and 15 - m of A, so that both halves of every fragment count. All eight columns are the one route.
  std::vector<std::vector<float>> total(7, std::vector<float>(8, 0.0f)), sum = total;
  bool same = true;
  for (uint32_t g = 0; g < kGroups; g++) {
    Out o = {};
    float c[6][8] = {};
    for (uint32_t step = 0; step < 2; step++) {
      uint16_t x[16][16];
      for (uint32_t k = 0; k < 16; k++) {
        const uint32_t at = 32 * g + 16 * step + k;
        for (uint32_t m = 0; m < 8; m++) x[m][k] = x[15 - m][k] = a[m][at], b[m][k] = (uint16_t)(h[2 * at] << 8 | h[2 * at + 1]);
      }
      o = k16<false>(x, b, step ? &o : nullptr);
      for (uint32_t m = 0; m < 8; m++) {
        std::vector<Number> u, v;
        for (uint32_t k = 0; k < 16; k++) u.push_back(fp16(x[m][k])), v.push_back(fp16(b[0][k]));
        for (int w = 0; w < 6; w++) c[w][m] = add(w ? kOther[w - 1] : kGb10, c[w][m], u, v, 0);
      }
    }
    for (uint32_t m = 0; m < 8; m++) {
      for (uint32_t n = 0; n < 8; n++) same &= bits<uint32_t>(o.d[m][n]) == bits<uint32_t>(o.d[m][0]) && bits<uint32_t>(o.d[15 - m][n]) == bits<uint32_t>(o.d[m][0]);
      const float scale = ldexpf(1.0f, scales[m][g] - 127);
      for (int w = 0; w < 7; w++) total[w][m] = __fmaf_rn(scale, w == 6 ? o.d[m][0] : c[w][m], total[w][m]);
      if (g % 32 == 31)
        for (int w = 0; w < 7; w++) sum[w][m] = __fadd_rn(sum[w][m], total[w][m]), total[w][m] = 0.0f;
    }
  }
  expect(same, "fp16: the same operands gave other sums in another place");
  for (uint32_t m = 0; m < 8; m++) {
    const auto wrong = [&](int w) { return bits<uint32_t>(__fmul_rn(__fmul_rn(sum[w][m], weight), 4.0f)) != y[m]; };
    score.words++, score.emulator += wrong(6), score.rule += wrong(0);
    for (int w = 1; w < 6; w++) score.other[w - 1] += wrong(w);
  }
}

void device(const char* path) {
  File f{std::ifstream(path)};
  Score e4m3_, chain, fp16_;
  for (std::string head; std::getline(f.in, head);) {
    if (head.compare(0, 5, "e4m3 ") == 0) device_e4m3(f, head.substr(5), e4m3_);
    else if (head.compare(0, 6, "chain ") == 0) device_chain(f, (uint32_t)std::stoul(head.substr(6)), chain);
    else if (head == "fp16") device_fp16(f, fp16_);
    else emu::stop("gb10.txt: another part");
  }
  e4m3_.close("E4M3", true);
  chain.close("E4M3 chain", true);
  fp16_.close("FP16", true);
}

/* ---------- rule ---------- */

struct Case {
  const char* what;
  float c;
  std::vector<std::pair<double, double>> products;
  float d;
};
// Factors that FP16, BF16 and scaled E4M3 all have: up to four bits of mantissa, and exponents that they reach.
const Case kRule[] = {
    {"step 4 cuts off: nearest gives 1 + 2^-22", 1.0f, {{0x1p-12, 0x1p-12}, {0x1p-12, 0x1p-12}, {0x1p-12, 0x1p-12}}, 0x1.000002p0f},
    {"step 4 cuts toward zero", -1.0f, {{-0x1p-12, 0x1p-12}, {-0x1p-12, 0x1p-12}, {0x1p-12, -0x1p-12}}, -0x1.000002p0f},
    {"step 3 has all products at once: one after the other they vanish", 1.0f, {{0x1p-12, 0x1p-12}, {0x1p-12, 0x1p-12}}, 0x1.000002p0f},
    {"step 2 keeps 2^(top - 25)", 1.0f, {{0x1p-12, 0x1p-13}, {0x1p-12, 0x1p-13}, {0x1p-12, 0x1p-13}, {0x1p-12, 0x1p-13}}, 0x1.000002p0f},
    {"step 2 drops 2^(top - 26), however many", 1.0f, {{0x1p-13, 0x1p-13}, {0x1p-13, 0x1p-13}, {0x1p-13, 0x1p-13}, {0x1p-13, 0x1p-13}, {0x1p-13, 0x1p-13}, {0x1p-13, 0x1p-13}, {0x1p-13, 0x1p-13}, {0x1p-13, 0x1p-13}}, 1.0f},
    {"step 2 cuts a part of an addend: three times 1.5 x 2^-25 are 3 x 2^-25", 1.0f, {{0x1.8p-12, 0x1p-13}, {0x1.8p-12, 0x1p-13}, {0x1.8p-12, 0x1p-13}}, 1.0f},
    {"step 2 cuts the magnitude: a small negative product takes nothing away", 1.0f, {{-0x1p-13, 0x1p-13}}, 1.0f},
    {"1 - 2^-25 has 25 bits, and the last one goes", 1.0f, {{-0x1p-12, 0x1p-13}}, 0x1.fffffep-1f},
    {"step 1 takes the exponents of the factors: 1.5 x 1.5 has 0, and 2^-25 stays", 0.0f, {{1.5, 1.5}, {-1.5, 1.5}, {0x1p-12, 0x1p-13}}, 0x1p-25f},
    {"step 1: 2 x 1 has 1, and 2^-25 goes", 0.0f, {{2.0, 1.0}, {-2.0, 1.0}, {0x1p-12, 0x1p-13}}, 0.0f},
    {"step 1 has C among the addends: its 2.25 has 1, and 2^-25 goes", -2.25f, {{1.5, 1.5}, {0x1p-12, 0x1p-13}}, 0.0f},
    {"C is cut off as well", 0x1.000002p-3f, {{1.0, 4.0}, {-1.0, 4.0}}, 0x1p-3f},
    {"C as the only addend stays", 0x1.fffffep-3f, {}, 0x1.fffffep-3f},
};

uint16_t to_fp16(double v) {
  uint32_t b = v == 0 ? 0u : (bits<uint32_t>((float)fabs(v)) >> 13) - (112u << 10);
  if (fp16((uint16_t)b).value != fabs(v)) emu::stop("not an FP16");
  return (uint16_t)(b | (v < 0 ? 0x8000u : 0u));
}
uint16_t to_bf16(double v) {
  const uint32_t b = bits<uint32_t>((float)v);
  if ((double)bits<float>(b & 0xFFFF0000u) != v) emu::stop("not a BF16");
  return (uint16_t)(b >> 16);
}
uint8_t to_e4m3(double v) {
  for (int c = 0; c < 127; c++)
    if (e4m3((uint8_t)c).value == fabs(v)) return (uint8_t)(c | (v < 0 ? 128 : 0));
  emu::stop("not an E4M3");
}

// Every case in every one of the 128 places, with its products turned by another number of steps in each row: the order must not count.
template <class Run>
void everywhere(const char* format, uint32_t width, Run&& run) {
  for (const Case& t : kRule)
    for (uint32_t first : {0u, 1u, 5u, width - 1}) {
      Out c;
      std::vector<std::pair<double, double>> p(width, {0.0, 0.0});
      for (size_t i = 0; i < t.products.size(); i++) p[(first + 3 * i) % width] = t.products[i];
      for (float (&row)[8] : c.d) std::fill(row, row + 8, t.c);
      const Out o = run(p, c);
      size_t wrong = 0;
      for (const float (&row)[8] : o.d)
        for (float v : row) wrong += bits<uint32_t>(v) != bits<uint32_t>(t.d);
      expect(wrong == 0, std::string(format) + ": " + t.what + ": " + std::to_string(wrong) + " of 128 are not " + hex(t.d) + ", the first is " + hex(o.d[0][0]));
    }
}
void rule() {
  using Products = std::vector<std::pair<double, double>>;
  const auto two_bytes = [](auto to, auto mma) {
    return [=](const Products& p, const Out& c) {
      uint16_t a[16][16], b[8][16];
      for (uint32_t k = 0; k < 16; k++) {
        for (auto& row : a) row[k] = to(p[k].first);
        for (auto& row : b) row[k] = to(p[k].second);
      }
      return mma(a, b, c);
    };
  };
  everywhere("FP16", 16, two_bytes(to_fp16, [](const uint16_t (&a)[16][16], const uint16_t (&b)[8][16], const Out& c) { return k16<false>(a, b, &c); }));
  everywhere("BF16", 16, two_bytes(to_bf16, [](const uint16_t (&a)[16][16], const uint16_t (&b)[8][16], const Out& c) { return k16<true>(a, b, &c); }));
  // E4M3 ends at 2^-6 before its subnormals. So the exponents of a case go up by 14, half to each factor, and the scales take them back.
  everywhere("E4M3", 32, [](const Products& p, const Out& c) {
    uint8_t a[16][32], b[8][32], sa[16], sb[8];
    for (uint32_t k = 0; k < 32; k++) {
      const double x = p[k].first, y = p[k].second;
      const bool none = x * y == 0;
      const int e = none ? 0 : ilogb(x) + ilogb(y) + 14, half = (int)floor(e / 2.0);
      for (auto& row : a) row[k] = none ? 0 : to_e4m3(ldexp(x, half - ilogb(x)));
      for (auto& row : b) row[k] = none ? 0 : to_e4m3(ldexp(y, e - half - ilogb(y)));
    }
    for (int m = 0; m < 16; m++) sa[m] = 127 - 20;
    for (int n = 0; n < 8; n++) sb[n] = 127 + 6;
    return k32<0, 0, 0, 0>(a, b, sa, sb, &c);
  });
}

/* ---------- underflow ---------- */

// Packed pairs from lane 0 of a GB10 capture. Each pair is placed at K=0,1
// with all remaining products zero. Broadcast the selected C to all outputs.
void underflow() {
  struct Sample {
    int tile, reg;
    uint32_t a8, b8;
    int sa, sb;
    uint32_t a16, b16, c, want;
  };
  constexpr Sample samples[] = {
      {  42, 0, 0x0038, 0x0038, 52, 52, 0x00001a00, 0x00001a00, 0x00000000, 0x00000000},
      {  43, 0, 0x0038, 0x0038, 53, 52, 0x00001a80, 0x00001a00, 0x00000000, 0x00000001},
      { 106, 0, 0x00b8, 0x0038, 52, 52, 0x00009a00, 0x00001a00, 0x00000000, 0x00000000},
      { 107, 0, 0x00b8, 0x0038, 53, 52, 0x00009a80, 0x00001a00, 0x00000000, 0x80000001},
      {1642, 0, 0x00b8, 0x0038, 52, 52, 0x00009a00, 0x00001a00, 0x80000000, 0x00000000},
      { 225, 0, 0x50a0, 0x5020, 51, 50, 0x1a809800, 0x1b001780, 0x00000000, 0x00000004},
      { 226, 0, 0x50a8, 0x5020, 51, 50, 0x1a809800, 0x1b001800, 0x00000000, 0x00000003},
      { 417, 0, 0xd020, 0x5020, 51, 50, 0x9a801800, 0x1b001780, 0x00000000, 0x80000004},
      { 418, 0, 0xd028, 0x5020, 51, 50, 0x9a801800, 0x1b001800, 0x00000000, 0x80000003},
      {2152, 0, 0x00b8, 0x0038, 51, 51, 0x00009980, 0x00001980, 0x00000001, 0x00000001},
      {2153, 0, 0x00b8, 0x0038, 52, 51, 0x00009a00, 0x00001980, 0x00000001, 0x00000000},
      {2154, 0, 0x00b8, 0x0038, 52, 52, 0x00009a00, 0x00001a00, 0x80000001, 0x80000001},
      {2155, 3, 0x00b8, 0x0038, 53, 52, 0x00009a80, 0x00001a00, 0x00000001, 0x00000000},
      {2091, 0, 0x0038, 0x0038, 53, 52, 0x00001a80, 0x00001a00, 0x80000001, 0x00000000},
      {2091, 1, 0x0038, 0x0038, 53, 52, 0x00001a80, 0x00001a00, 0x00000001, 0x00000002},
  };
  for (const Sample& s : samples) {
    Out c;
    for (auto& row : c.d) std::fill(row, row + 8, bits<float>(s.c));
    const auto check = [&](const char* format, float reference, float scalar, const Out& warp) {
      const std::string id = std::string(format) + " tile " + std::to_string(s.tile) + " C" + std::to_string(s.reg);
      const std::string want = " expected " + hex(bits<float>(s.want));
      expect(bits<uint32_t>(reference) == s.want, id + " reference " + hex(reference) + want);
      expect(bits<uint32_t>(scalar) == s.want, id + " scalar " + hex(scalar) + want);
      unsigned wrong = 0;
      for (const auto& row : warp.d)
        for (float v : row) wrong += bits<uint32_t>(v) != s.want;
      expect(!wrong, id + " warp mismatches " + std::to_string(wrong) + " first output " + hex(warp.d[0][0]) + want);
    };

    uint8_t a8[16][32] = {}, b8[8][32] = {}, sa[16], sb[8];
    uint16_t a16[16][16] = {}, b16[8][16] = {};
    std::fill(sa, sa + 16, s.sa);
    std::fill(sb, sb + 8, s.sb);
    emu::tensor::Factor x8[32] = {}, y8[32] = {}, x16[16] = {}, y16[16] = {};
    for (int k = 0; k < 2; ++k) {
      for (auto& row : a8) row[k] = uint8_t(s.a8 >> (8 * k));
      for (auto& row : b8) row[k] = uint8_t(s.b8 >> (8 * k));
      for (auto& row : a16) row[k] = uint16_t(s.a16 >> (16 * k));
      for (auto& row : b16) row[k] = uint16_t(s.b16 >> (16 * k));
      x8[k] = emu::tensor::factor_e4m3(a8[0][k]);
      y8[k] = emu::tensor::factor_e4m3(b8[0][k]);
      x16[k] = emu::tensor::factor<8, 7>(a16[0][k]);
      y16[k] = emu::tensor::factor<8, 7>(b16[0][k]);
    }
    const auto bf = [](uint16_t w) -> Number {
      return {bits<float>(uint32_t(w) << 16), std::max(1, int(w >> 7 & 255)) - 127};
    };
    const int scale = s.sa + s.sb - 254;
    const float acc = bits<float>(s.c);
    check("E4M3", add(kGb10, acc, {e4m3(a8[0][0]), e4m3(a8[0][1])}, {e4m3(b8[0][0]), e4m3(b8[0][1])}, scale),
          emu::tensor::add<3, 32>(acc, x8, y8, scale), k32<0, 0, 0, 0>(a8, b8, sa, sb, &c));
    check("BF16", add(kGb10, acc, {bf(a16[0][0]), bf(a16[0][1])}, {bf(b16[0][0]), bf(b16[0][1])}, 0),
          emu::tensor::add<7, 16>(acc, x16, y16, 0), k16<true>(a16, b16, &c));
  }
}

/* ---------- places ---------- */

// Small integers: every sum is exact in FP32 in any order, so a wrong word is an element or a scale in a wrong place.
void places() {
  uint64_t state = 0x9E3779B97F4A7C15ull;
  const auto draw = [&](uint32_t n) { return state ^= state << 13, state ^= state >> 7, state ^= state << 17, (int)((state >> 33) % n); };
  size_t wrong[3] = {};
  for (int round = 0; round < 8; round++) {
    int a[16][32], b[8][32], c[16][8], sa[16], sb[8];
    uint16_t af[16][16], bf[8][16], ab[16][16], bb[8][16];
    uint8_t ae[16][32], be[8][32], pa[16], pb[8];
    Out from;
    for (int m = 0; m < 16; m++) {
      sa[m] = draw(4), pa[m] = (uint8_t)(127 + sa[m]);
      for (int k = 0; k < 32; k++) a[m][k] = draw(15) - 7, ae[m][k] = to_e4m3(a[m][k]);
      for (int k = 0; k < 16; k++) af[m][k] = to_fp16(a[m][k]), ab[m][k] = to_bf16(a[m][k]);
      for (int n = 0; n < 8; n++) from.d[m][n] = (float)(c[m][n] = draw(2001) - 1000);
    }
    for (int n = 0; n < 8; n++) {
      sb[n] = draw(4), pb[n] = (uint8_t)(127 + sb[n]);
      for (int k = 0; k < 32; k++) b[n][k] = draw(15) - 7, be[n][k] = to_e4m3(b[n][k]);
      for (int k = 0; k < 16; k++) bf[n][k] = to_fp16(b[n][k]), bb[n][k] = to_bf16(b[n][k]);
    }
    const Out o[] = {k16<false>(af, bf, &from), k16<true>(ab, bb, &from), k32<0, 0, 0, 0>(ae, be, pa, pb, &from), k32<1, 1, 2, 3>(ae, be, pa, pb, &from), k32<3, 0, 1, 2>(ae, be, pa, pb, &from), k32<2, 1, 3, 1>(ae, be, pa, pb, &from)};
    for (int m = 0; m < 16; m++)
      for (int n = 0; n < 8; n++) {
        int s16 = 0, s32 = 0;
        for (int k = 0; k < 32; k++) s32 += a[m][k] * b[n][k], s16 += k < 16 ? a[m][k] * b[n][k] : 0;
        wrong[0] += o[0].d[m][n] != (float)(c[m][n] + s16);
        wrong[1] += o[1].d[m][n] != (float)(c[m][n] + s16);
        for (int i = 2; i < 6; i++) wrong[2] += o[i].d[m][n] != (float)(c[m][n] + s32 * (1 << (sa[m] + sb[n])));
      }
  }
  expect(!wrong[0], "FP16: an element in a wrong place");
  expect(!wrong[1], "BF16: an element in a wrong place");
  expect(!wrong[2], "E4M3: an element or a scale in a wrong place");
}

/* ---------- kept ---------- */

void kept() {
  constexpr uint32_t kNan = emu::kNan, kInf = 0x7F800000u;
  const auto one16 = [](uint16_t x, uint16_t y, float c, uint16_t x2 = 0, uint16_t y2 = 0) {
    uint16_t a[16][16] = {}, b[8][16] = {};
    for (auto& row : a) row[3] = x, row[12] = x2;
    for (auto& row : b) row[3] = y, row[12] = y2;
    Out from;
    for (auto& row : from.d) std::fill(row, row + 8, c);
    return bits<uint32_t>(k16<false>(a, b, &from).d[9][5]);
  };
  const auto one8 = [](uint8_t x, uint8_t y, uint8_t sa, uint8_t sb, float c) {
    uint8_t a[16][32] = {}, b[8][32] = {}, p[16], q[8];
    for (auto& row : a) row[17] = x;
    for (auto& row : b) row[17] = y;
    std::fill(p, p + 16, sa), std::fill(q, q + 8, sb);
    Out from;
    for (auto& row : from.d) std::fill(row, row + 8, c);
    return bits<uint32_t>(k32<0, 0, 0, 0>(a, b, p, q, &from).d[9][5]);
  };
  const float inf = bits<float>(kInf);
  const auto same = [](uint32_t have, uint32_t want, const char* what) { expect(have == want, std::string(what) + ": " + hex(bits<float>(have)) + " and not " + hex(bits<float>(want))); };
  same(one16(0x7E01, 0x3C00, 1), kNan, "a NaN factor");
  same(one16(0x3C00, 0x3C00, bits<float>(0x7FC12345u)), kNan, "a NaN in C");
  same(one16(0x7C00, 0x3C00, 1), kInf, "inf x 1");
  same(one16(0x7C00, 0xBC00, 1), kInf | 0x80000000u, "inf x -1");
  same(one16(0x7C00, 0, 1), kNan, "inf x 0");
  same(one16(0x7C00, 0x3C00, 1, 0x7C00, 0xBC00), kNan, "inf - inf");
  same(one16(0x7C00, 0x3C00, -inf), kNan, "-inf in C and inf");
  same(one16(0x3C00, 0x3C00, -inf), kInf | 0x80000000u, "-inf in C");
  same(one8(0x7F, 0x38, 127, 127, 1), kNan, "the NaN code of E4M3");
  same(one8(0x38, 0x38, 255, 127, 1), kNan, "a scale of 255 for a row");
  same(one8(0x38, 0x38, 127, 255, 1), kNan, "a scale of 255 for a column");
  same(one8(0x38, 0x38, 254, 128, 1), kInf, "2^128");
  same(one8(0xB8, 0x38, 254, 254, 1), kInf | 0x80000000u, "-2^254");
  same(one8(0x38, 0x38, 254, 127, 0), 0x7F000000u, "2^127");
  same(one8(0x38, 0x38, 0, 0, 0), 0, "2^-254");
  same(one8(0x38, 0x38, 0, 126, 0), 0x00200000u, "2^-128, a subnormal");
  same(one8(0x3B, 0x38, 0, 105, 0), 1, "1.375 x 2^-149 is cut off to the least FP32");
  same(one8(0, 0x38, 127, 127, 1.5f), bits<uint32_t>(1.5f), "zero products leave C alone");
  same(one8(0, 0xB8, 127, 127, -0.0f), 0, "-0 and nothing else");
  same(one16(0x0001, 0x3C00, 0), bits<uint32_t>(0x1p-24f), "the least FP16");
  same(one16(0x0001, 0x0001, 0), bits<uint32_t>(0x1p-48f), "its square");
  same(one16(0, 0, bits<float>(1u)), 1, "the least FP32 in C");
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  const std::string way = argc > 1 ? argv[1] : "";
  if (way == "device" && argc == 3) device(argv[2]);
  else if (way == "rule") rule();
  else if (way == "places") places();
  else if (way == "underflow") underflow();
  else if (way == "kept") kept();
  else return fprintf(stderr, "check device gb10.txt | rule | places | underflow | kept\n"), 2;
  return failures ? 1 : 0;
}
