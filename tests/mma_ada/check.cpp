// Ada Lovelace (sm_89) Tensor Core checks against real RTX 4060 Ti words and rule probes.
//   check device sm89.txt   every FP16, BF16 and E4M3 word captured on RTX 4060 Ti (sm_89)
//   check tf32 sm89_tf32.txt every TF32 word captured on RTX 4060 Ti (sm_89)
//   check rule              K=8 / K=16 / K=4 grouping, truncation width and RTZ proofs
//   check edges             NaN, infinity, zero, subnormal and overflow checks verified on sm_89
#include "api.h"
#include "cuda_builtins.h"
#include "mma_ada.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <string>
#include <vector>

namespace {
alignas(128) thread_local uint8_t shared[4096];
using Bytes = std::vector<uint8_t>;
using emu::bits;

int failures = 0;
void expect(bool ok, const std::string& what) {
  if (!ok) fprintf(stderr, "mma_ada: %s\n", what.c_str()), failures++;
}

struct Out {
  float d[16][8];
};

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
    BF16 ? emu::mma_ada::bf16(v, x, y) : emu::mma_ada::fp16(v, x, y);
    for (uint32_t r = 0; r < 4; r++) o.d[g + 8 * (r / 2)][2 * t + r % 2] = v[r];
  });
  return o;
}

Out k32(const uint8_t (&a)[16][32], const uint8_t (&b)[8][32], const Out* c = nullptr) {
  Out o;
  emu::run_grid(1, 32, 0, [&] {
    const uint32_t g = threadIdx.x / 4, t = threadIdx.x % 4;
    uint32_t x[4], y[2];
    float v[4];
    for (uint32_t r = 0; r < 4; r++) {
      memcpy(&x[r], a[g + 8 * (r % 2)] + 16 * (r / 2) + 4 * t, 4);
      v[r] = c ? c->d[g + 8 * (r / 2)][2 * t + r % 2] : 0.0f;
    }
    for (uint32_t r = 0; r < 2; r++) memcpy(&y[r], b[g] + 16 * r + 4 * t, 4);
    emu::mma_ada::e4m3(v, x, y);
    for (uint32_t r = 0; r < 4; r++) o.d[g + 8 * (r / 2)][2 * t + r % 2] = v[r];
  });
  return o;
}

Out k_tf32_raw(const uint32_t (&a)[128], const uint32_t (&b)[64], const uint32_t (&c)[128], uint32_t (&d_bits)[128]) {
  Out o = {};
  emu::run_grid(1, 32, 0, [&] {
    const uint32_t l = threadIdx.x;
    uint32_t x[4], y[2];
    float v[4];
    memcpy(x, &a[l * 4], 16);
    memcpy(y, &b[l * 2], 8);
    for (int r = 0; r < 4; r++) v[r] = bits<float>(c[l * 4 + r]);
    emu::mma_ada::tf32(v, x, y);
    for (int r = 0; r < 4; r++) d_bits[l * 4 + r] = bits<uint32_t>(v[r]);
  });
  return o;
}

uint32_t tf32_one(uint32_t a0, uint32_t b0, uint32_t a1, uint32_t b1, uint32_t c0, uint32_t a_kp = 0, uint32_t b_kp = 0, int kp = 0) {
  uint32_t a[128] = {}, b[64] = {}, c[128] = {}, d[128] = {};
  a[0] = a0;
  b[0] = b0;
  a[4] = a1;
  b[2] = b1;
  if (a_kp || b_kp) {
    a[(kp % 4) * 4 + 2 * (kp / 4)] = a_kp;
    b[(kp % 4) * 2 + (kp / 4)] = b_kp;
  }
  c[0] = c0;
  k_tf32_raw(a, b, c, d);
  return d[0];
}

struct File {
  std::ifstream in;
  Bytes bytes(const std::string& key, size_t n) {
    std::string line;
    if (!std::getline(in, line) || line.compare(0, key.size() + 1, key + " ") != 0) emu::stop("sm89.txt: unexpected key");
    const std::string s = line.substr(key.size() + 1);
    Bytes b;
    for (size_t i = 0; i + 1 < s.size(); i += 2) b.push_back((uint8_t)std::stoul(s.substr(i, 2), nullptr, 16));
    if (b.size() != n) emu::stop("sm89.txt: unexpected length");
    return b;
  }
  std::vector<uint16_t> u16s(const std::string& key, size_t n) {
    const Bytes b = bytes(key, 2 * n);
    std::vector<uint16_t> w(n);
    for (size_t i = 0; i < n; i++) w[i] = uint16_t(b[2 * i] << 8 | b[2 * i + 1]);
    return w;
  }
  std::vector<uint32_t> u32s(const std::string& key, size_t n) {
    const Bytes b = bytes(key, 4 * n);
    std::vector<uint32_t> w(n);
    for (size_t i = 0; i < 4 * n; i++) w[i / 4] = w[i / 4] << 8 | b[i];
    return w;
  }
};

void device(const char* path) {
  File f{std::ifstream(path)};
  if (!f.in) emu::stop("cannot open sm89.txt");
  size_t counts[3] = {}, diffs[3] = {};
  for (std::string head; std::getline(f.in, head);) {
    if (head.rfind("fp16_chain ", 0) == 0 || head.rfind("bf16_chain ", 0) == 0) {
      const bool is_bf16 = head[0] == 'b';
      const size_t steps = (size_t)std::stoul(head.substr(11));
      const auto a = f.u16s("a", steps * 256), b = f.u16s("b", steps * 128);
      const auto c = f.u32s("c", 128), d = f.u32s("d", 128);
      Out o;
      for (size_t i = 0; i < 128; i++) o.d[i / 8][i % 8] = bits<float>(c[i]);
      for (size_t s = 0; s < steps; s++) {
        uint16_t xa[16][16], xb[8][16];
        memcpy(xa, &a[s * 256], sizeof xa);
        memcpy(xb, &b[s * 128], sizeof xb);
        o = is_bf16 ? k16<true>(xa, xb, &o) : k16<false>(xa, xb, &o);
      }
      const int idx = is_bf16 ? 1 : 0;
      for (size_t i = 0; i < 128; i++) {
        counts[idx]++;
        diffs[idx] += bits<uint32_t>(o.d[i / 8][i % 8]) != d[i];
      }
    } else if (head.rfind("e4m3_chain ", 0) == 0) {
      const size_t steps = (size_t)std::stoul(head.substr(11));
      const auto a = f.bytes("a", steps * 512), b = f.bytes("b", steps * 256);
      const auto c = f.u32s("c", 128), d = f.u32s("d", 128);
      Out o;
      for (size_t i = 0; i < 128; i++) o.d[i / 8][i % 8] = bits<float>(c[i]);
      for (size_t s = 0; s < steps; s++) {
        uint8_t xa[16][32], xb[8][32];
        memcpy(xa, &a[s * 512], sizeof xa);
        memcpy(xb, &b[s * 256], sizeof xb);
        o = k32(xa, xb, &o);
      }
      for (size_t i = 0; i < 128; i++) {
        counts[2]++;
        diffs[2] += bits<uint32_t>(o.d[i / 8][i % 8]) != d[i];
      }
    } else {
      emu::stop("sm89.txt: unexpected section");
    }
  }
  printf("FP16 %zu words, %zu diff | BF16 %zu words, %zu diff | E4M3 %zu words, %zu diff\n",
         counts[0], diffs[0], counts[1], diffs[1], counts[2], diffs[2]);
  expect(counts[0] == 512 && diffs[0] == 0, "FP16 mismatch vs sm_89");
  expect(counts[1] == 512 && diffs[1] == 0, "BF16 mismatch vs sm_89");
  expect(counts[2] == 512 && diffs[2] == 0, "E4M3 mismatch vs sm_89");
}

void tf32_device(const char* path) {
  File f{std::ifstream(path)};
  if (!f.in) emu::stop("cannot open sm89_tf32.txt");
  size_t count = 0, diff = 0;
  for (std::string head; std::getline(f.in, head);) {
    if (head.rfind("tf32_chain ", 0) != 0) emu::stop("sm89_tf32.txt: unexpected section");
    const size_t steps = (size_t)std::stoul(head.substr(11));
    const auto a = f.u32s("a", steps * 128), b = f.u32s("b", steps * 64);
    const auto c = f.u32s("c", 128), want = f.u32s("d", 128);
    uint32_t acc[128], nxt[128];
    memcpy(acc, c.data(), sizeof acc);
    for (size_t s = 0; s < steps; s++) {
      uint32_t xa[128], xb[64];
      memcpy(xa, &a[s * 128], sizeof xa);
      memcpy(xb, &b[s * 64], sizeof xb);
      k_tf32_raw(xa, xb, acc, nxt);
      memcpy(acc, nxt, sizeof acc);
    }
    for (size_t i = 0; i < 128; i++) {
      ++count;
      diff += (acc[i] != want[i]);
    }
  }
  printf("TF32 %zu words, %zu diff\n", count, diff);
  expect(count == 512 && diff == 0, "TF32 mismatch vs sm_89");
}

void fp8_f16acc_device(const char* path) {
  File f{std::ifstream(path)};
  if (!f.in) emu::stop("cannot open sm89_fp8_f16acc.txt");
  size_t sections = 0, total_diff = 0;
  for (std::string head; std::getline(f.in, head);) {
    const size_t sp = head.find(' ');
    if (sp == std::string::npos) emu::stop("sm89_fp8_f16acc.txt: bad header");
    const std::string tag = head.substr(0, sp);
    const size_t steps = (size_t)std::stoul(head.substr(sp + 1));
    const auto a = f.u32s("a", steps * 128), b = f.u32s("b", steps * 64);
    const bool is_f16acc = tag.size() >= 4 && tag.compare(tag.size() - 4, 4, "_f16") == 0;
    const size_t cw = is_f16acc ? 64 : 128;
    const auto c = f.u32s("c", cw), want = f.u32s("d", cw);
    std::vector<uint32_t> acc = c, nxt(cw);
    for (size_t s = 0; s < steps; s++) {
      emu::run_grid(1, 32, 0, [&] {
        const uint32_t l = threadIdx.x;
        uint32_t x[4], y[2];
        memcpy(x, &a[s * 128 + l * 4], 16);
        memcpy(y, &b[s * 64 + l * 2], 8);
        if (is_f16acc) {
          uint32_t v[2];
          memcpy(v, &acc[l * 2], 8);
          if (tag == "f16_f16_f16") emu::mma_ada::f16_acc(v, x, y);
          else if (tag == "e4m3_e4m3_f16") emu::mma_ada::e4m3_f16(v, x, y);
          else if (tag == "e5m2_e5m2_f16") emu::mma_ada::e5m2_f16(v, x, y);
          else if (tag == "e4m3_e5m2_f16") emu::mma_ada::e4m3_e5m2_f16(v, x, y);
          else if (tag == "e5m2_e4m3_f16") emu::mma_ada::e5m2_e4m3_f16(v, x, y);
          else emu::stop("unknown f16acc tag");
          memcpy(&nxt[l * 2], v, 8);
        } else {
          float v[4];
          for (int r = 0; r < 4; r++) v[r] = bits<float>(acc[l * 4 + r]);
          if (tag == "e5m2_e5m2_f32") emu::mma_ada::e5m2(v, x, y);
          else if (tag == "e4m3_e5m2_f32") emu::mma_ada::e4m3_e5m2(v, x, y);
          else if (tag == "e5m2_e4m3_f32") emu::mma_ada::e5m2_e4m3(v, x, y);
          else emu::stop("unknown fp8 tag");
          for (int r = 0; r < 4; r++) nxt[l * 4 + r] = bits<uint32_t>(v[r]);
        }
      });
      acc.swap(nxt);
    }
    size_t d = 0;
    for (size_t i = 0; i < cw; i++) d += (acc[i] != want[i]);
    printf("%-16s %zu/%zu diff\n", tag.c_str(), d, cw);
    total_diff += d;
    ++sections;
  }
  expect(sections == 32 && total_diff == 0, "fp8_f16acc mismatch vs sm_89");
}

void sparse_device(const char* path) {
  File f{std::ifstream(path)};
  if (!f.in) emu::stop("cannot open sm89_sp.txt");
  size_t found = 0, total_diff = 0;
  for (std::string tag; std::getline(f.in, tag);) {
    const auto a = f.u32s("a", 128), b = f.u32s("b", 128), e = f.u32s("e", 32), c = f.u32s("c", 128), want = f.u32s("d", 128);
    if (tag == "sp_s8_k64") continue;
    std::vector<uint32_t> got(128);
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t x[4], y[4];
      float v[4];
      memcpy(x, &a[l * 4], 16);
      memcpy(y, &b[l * 4], 16);
      for (int r = 0; r < 4; r++) v[r] = bits<float>(c[l * 4 + r]);
      if (tag == "sp_f16_k32") emu::mma_ada::sp_f16_k32(v, x, y, e[l]);
      else if (tag == "sp_e4m3_k64") emu::mma_ada::sp_e4m3_k64(v, x, y, e[l]);
      else emu::stop("unknown sparse tag");
      for (int r = 0; r < 4; r++) got[l * 4 + r] = bits<uint32_t>(v[r]);
    });
    size_t d = 0;
    for (size_t i = 0; i < 128; i++) d += (got[i] != want[i]);
    printf("%-12s %zu/128 diff\n", tag.c_str(), d);
    total_diff += d;
    ++found;
  }
  expect(found == 2 && total_diff == 0, "sparse MMA mismatch vs sm_89");
}

void rule() {
  // Distinguish Ada 2xK=8 kFrac=24 from GB10 1xK=16 kFrac=25 for both FP16 and BF16.
  Out c0 = {};
  for (auto& r : c0.d) std::fill(r, r + 8, 1.0f);
  uint16_t af[16][16] = {}, bf[8][16] = {}, ab[16][16] = {}, bb[8][16] = {};
  for (int k = 0; k < 4; k++) {
    for (auto& r : af) r[k] = 0x0C00u;  // 2^-12
    for (auto& r : bf) r[k] = 0x0800u;  // 2^-13 -> prod 2^-25
    for (auto& r : ab) r[k] = 0x3980u;
    for (auto& r : bb) r[k] = 0x3900u;
  }
  expect(bits<uint32_t>(k16<false>(af, bf, &c0).d[0][0]) == 0x3F800000u, "FP16 drops 4x2^-25");
  expect(bits<uint32_t>(k16<true>(ab, bb, &c0).d[0][0]) == 0x3F800000u, "BF16 drops 4x2^-25");

  // K=8 boundary: +2.25 - 2.25 at k=0,1; 2^-26 at k=2 vanishes, at k=8 survives.
  for (int kp : {2, 8}) {
    uint16_t xf[16][16] = {}, yf[8][16] = {}, xb[16][16] = {}, yb[8][16] = {};
    for (auto& r : xf) r[0] = 0x3E00u, r[1] = 0xBE00u, r[kp] = 0x0800u;
    for (auto& r : yf) r[0] = 0x3E00u, r[1] = 0x3E00u, r[kp] = 0x0800u;
    for (auto& r : xb) r[0] = 0x3FC0u, r[1] = 0xBFC0u, r[kp] = 0x3900u;
    for (auto& r : yb) r[0] = 0x3FC0u, r[1] = 0x3FC0u, r[kp] = 0x3900u;
    const uint32_t want = kp == 2 ? 0u : 0x32800000u;
    expect(bits<uint32_t>(k16<false>(xf, yf).d[0][0]) == want, "FP16 2xK=8 boundary");
    expect(bits<uint32_t>(k16<true>(xb, yb).d[0][0]) == want, "BF16 2xK=8 boundary");
  }

  // E4M3 2xK=16 boundary and 14-bit RTZ truncation.
  for (int kp : {2, 16}) {
    uint8_t ae[16][32] = {}, be[8][32] = {};
    for (auto& r : ae) r[0] = 0x38u, r[1] = 0xB8u, r[kp] = 0x04u;
    for (auto& r : be) r[0] = 0x38u, r[1] = 0x38u, r[kp] = 0x04u;
    const uint32_t want = kp == 2 ? 0u : 0x38800000u;
    expect(bits<uint32_t>(k32(ae, be).d[0][0]) == want, "E4M3 2xK=16 boundary");
  }
  uint8_t ze[16][32] = {}, zf[8][32] = {};
  Out cp = {}, cn = {};
  for (auto& r : cp.d) std::fill(r, r + 8, bits<float>(0x3FFFFFFFu));
  for (auto& r : cn.d) std::fill(r, r + 8, bits<float>(0xBFFFFFFFu));
  expect(bits<uint32_t>(k32(ze, zf, &cp).d[0][0]) == 0x3FFFFC00u, "E4M3 positive RTZ 14-bit");
  expect(bits<uint32_t>(k32(ze, zf, &cn).d[0][0]) == 0xBFFFFC00u, "E4M3 negative RTZ 14-bit");

  // TF32 2xK=4 boundary, kFrac=24, and input truncation of bits 0..12.
  expect(tf32_one(bits<uint32_t>(1.5f), bits<uint32_t>(1.5f), bits<uint32_t>(-1.5f), bits<uint32_t>(1.5f), 0u,
                  bits<uint32_t>(1.0f / 8192.0f), bits<uint32_t>(1.0f / 8192.0f), 2) == 0u,
         "TF32 K=4 cancels kp=2");
  expect(tf32_one(bits<uint32_t>(1.5f), bits<uint32_t>(1.5f), bits<uint32_t>(-1.5f), bits<uint32_t>(1.5f), 0u,
                  bits<uint32_t>(1.0f / 8192.0f), bits<uint32_t>(1.0f / 8192.0f), 4) == 0x32800000u,
         "TF32 K=4 keeps kp=4");
  expect(tf32_one(0x3F801000u, 0x3F800000u, 0u, 0u, 0u) == 0x3F800000u, "TF32 truncates low 13 bits");
}

void edges() {
  // All expectations verified directly on RTX 4060 Ti (sm_89, CUDA 13.5).
  uint16_t af[16][16] = {}, bf[8][16] = {};
  Out c = {};
  af[0][0] = 0x0000u; bf[0][0] = 0x7BFFu; c.d[0][0] = bits<float>(0x0D800000u);
  expect(bits<uint32_t>(k16<false>(af, bf, &c).d[0][0]) == 0x0D800000u, "FP16 zero excluded from top");
  af[0][0] = 0x0001u; bf[0][0] = 0x3C00u; c.d[0][0] = bits<float>(0x2B800000u);
  expect(bits<uint32_t>(k16<false>(af, bf, &c).d[0][0]) == 0x33800000u, "FP16 subnormal uses emin in top");
  af[0][0] = 0x0200u; bf[0][0] = 0x3C00u; c.d[0][0] = bits<float>(0x2B800000u);
  expect(bits<uint32_t>(k16<false>(af, bf, &c).d[0][0]) == 0x38000000u, "FP16 subnormal prod drops 2^-40");
  af[0][0] = 0x0400u; bf[0][0] = 0x0400u; c.d[0][0] = bits<float>(0x3D000000u);
  expect(bits<uint32_t>(k16<false>(af, bf, &c).d[0][0]) == 0x3D000001u, "FP16 2^-28 survives against 2^-5");
  af[0][0] = 0x0001u; bf[0][0] = 0x0001u; c.d[0][0] = 0.0f;
  expect(bits<uint32_t>(k16<false>(af, bf, &c).d[0][0]) == 0x27800000u, "FP16 2^-24 * 2^-24");
  af[0][0] = 0x0000u; bf[0][0] = 0x0000u; c.d[0][0] = bits<float>(0x00100000u);
  expect(bits<uint32_t>(k16<false>(af, bf, &c).d[0][0]) == 0x00100000u, "FP16 subnormal C kept");
  af[0][0] = 0x8000u; bf[0][0] = 0x3C00u; c.d[0][0] = -0.0f;
  expect(bits<uint32_t>(k16<false>(af, bf, &c).d[0][0]) == 0u, "FP16 -0 + -0 -> +0");
  af[0][0] = 0x7BFFu; bf[0][0] = 0x7BFFu; c.d[0][0] = bits<float>(0x7F7FFFFFu);
  expect(bits<uint32_t>(k16<false>(af, bf, &c).d[0][0]) == 0x7F7FFFFFu, "FP16 FLT_MAX + 65504^2 stays FLT_MAX");
  af[0][0] = 0x0000u; bf[0][0] = 0x7C00u; c.d[0][0] = 0.0f;
  expect(bits<uint32_t>(k16<false>(af, bf, &c).d[0][0]) == emu::kNan, "FP16 0*inf -> NaN");
  af[0][0] = 0x7C00u; bf[0][0] = 0x3C00u; c.d[0][0] = bits<float>(0xFF800000u);
  expect(bits<uint32_t>(k16<false>(af, bf, &c).d[0][0]) == emu::kNan, "FP16 inf - inf -> NaN");
  af[0][0] = 0x0000u; bf[0][0] = 0x0000u; c.d[0][0] = bits<float>(0x7F800001u);
  expect(bits<uint32_t>(k16<false>(af, bf, &c).d[0][0]) == emu::kNan, "FP16 sNaN -> 0x7fffffff");

  uint16_t ab[16][16] = {}, bb[8][16] = {};
  ab[0][0] = 0x0000u; bb[0][0] = 0x7F7Fu; c.d[0][0] = bits<float>(0x0D800000u);
  expect(bits<uint32_t>(k16<true>(ab, bb, &c).d[0][0]) == 0x0D800000u, "BF16 zero excluded from top");
  ab[0][0] = 0x0040u; bb[0][0] = 0x3F00u; c.d[0][0] = 0.0f;
  expect(bits<uint32_t>(k16<true>(ab, bb, &c).d[0][0]) == 0x00200000u, "BF16 subnormal product 2^-128 kept");
  ab[0][0] = 0x7F7Fu; bb[0][0] = 0x4000u; c.d[0][0] = bits<float>(0x7F7FFFFFu);
  expect(bits<uint32_t>(k16<true>(ab, bb, &c).d[0][0]) == 0x7F800000u, "BF16 overflow -> +inf");
  ab[0][0] = 0x8000u; bb[0][0] = 0x3F80u; c.d[0][0] = -0.0f;
  expect(bits<uint32_t>(k16<true>(ab, bb, &c).d[0][0]) == 0u, "BF16 -0 + -0 -> +0");
  ab[0][0] = 0x7FC1u; bb[0][0] = 0x3F80u; c.d[0][0] = 0.0f;
  expect(bits<uint32_t>(k16<true>(ab, bb, &c).d[0][0]) == emu::kNan, "BF16 NaN -> 0x7fffffff");

  uint8_t ae[16][32] = {}, be[8][32] = {};
  ae[0][0] = 0x00u; be[0][0] = 0x7Eu; c.d[0][0] = bits<float>(0x0D800000u);
  expect(bits<uint32_t>(k32(ae, be, &c).d[0][0]) == 0x0D800000u, "E4M3 zero excluded from top");
  ae[0][0] = 0x01u; be[0][0] = 0x01u; c.d[0][0] = 0.0f;
  expect(bits<uint32_t>(k32(ae, be, &c).d[0][0]) == 0x36800000u, "E4M3 2^-9 * 2^-9");
  ae[0][0] = 0x7Eu; be[0][0] = 0x7Eu; c.d[0][0] = bits<float>(0x7F7FFFFFu);
  expect(bits<uint32_t>(k32(ae, be, &c).d[0][0]) == 0x7F7FFC00u, "E4M3 FLT_MAX + 448^2 -> 14-bit RTZ");
  ae[0][0] = 0x80u; be[0][0] = 0x38u; c.d[0][0] = -0.0f;
  expect(bits<uint32_t>(k32(ae, be, &c).d[0][0]) == 0u, "E4M3 -0 + -0 -> +0");
  ae[0][0] = 0x7Fu; be[0][0] = 0x38u; c.d[0][0] = 0.0f;
  expect(bits<uint32_t>(k32(ae, be, &c).d[0][0]) == emu::kNan, "E4M3 +NaN -> 0x7fffffff");
  ae[0][0] = 0xFFu; be[0][0] = 0x38u; c.d[0][0] = 0.0f;
  expect(bits<uint32_t>(k32(ae, be, &c).d[0][0]) == emu::kNan, "E4M3 -NaN -> 0x7fffffff");

  expect(tf32_one(0u, 0u, 0u, 0u, 0x00100000u) == 0x00100000u, "TF32 subnormal C kept");
  expect(tf32_one(0x80000000u, 0x3F800000u, 0u, 0u, 0x80000000u) == 0u, "TF32 -0 + -0 -> +0");
  expect(tf32_one(0u, 0u, 0u, 0u, 0x7FC01234u) == emu::kNan, "TF32 qNaN -> 0x7fffffff");
  expect(emu::mma_ada::cvt_e5m2x2_rn_satfinite(bits<float>(0x47800000u), bits<float>(0x7FC01234u)) == 0x7B7Fu, "E5M2 sat and NaN");
  expect(emu::mma_ada::e5m2x2_to_f16x2(0x7B7Fu) == 0x7B007FFFu, "E5M2x2 to F16x2");
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "device" && argc == 3) device(argv[2]);
  else if (mode == "tf32" && argc == 3) tf32_device(argv[2]);
  else if (mode == "fp8_f16acc" && argc == 3) fp8_f16acc_device(argv[2]);
  else if (mode == "sparse" && argc == 3) sparse_device(argv[2]);
  else if (mode == "rule") rule();
  else if (mode == "edges") edges();
  else return fprintf(stderr, "check device sm89.txt | tf32 sm89_tf32.txt | fp8_f16acc file | sparse file | rule | edges\n"), 2;
  return failures ? 1 : 0;
}
