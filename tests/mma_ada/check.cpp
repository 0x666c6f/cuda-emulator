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
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {
alignas(128) thread_local uint8_t shared[16384];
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

  // Sparse kFrac=24 vs GB10 kFrac=25 discriminators (4 x 2^-25 against 1.0f drops on sm_89).
  {
    uint32_t d_f16 = 0, d_bf16 = 0, d_tf32 = 0, d_k8f = 0, d_k8b = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a[4] = {}, b[4] = {}; float c[4] = {};
      if (l == 0) c[0] = 1.0f;
      if (l < 2) { a[0] = 0x0C000C00u; b[0] = 0x08000800u; }
      emu::mma_ada::sp_f16_k32(c, a, b, 0x44444444u, 0u);
      if (l == 0) d_f16 = bits<uint32_t>(c[0]);
    });
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a[4] = {}, b[4] = {}; float c[4] = {};
      if (l == 0) c[0] = 1.0f;
      if (l < 2) { a[0] = 0x39803980u; b[0] = 0x39003900u; }
      emu::mma_ada::sp_bf16_k32(c, a, b, 0x44444444u, 0u);
      if (l == 0) d_bf16 = bits<uint32_t>(c[0]);
    });
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a[4] = {}, b[4] = {}; float c[4] = {};
      if (l == 0) c[0] = 1.0f;
      if (l < 4) { a[0] = 0x39800000u; b[0] = 0x39000000u; }
      emu::mma_ada::sp_tf32_k16(c, a, b, 0x44444444u, 0u);
      if (l == 0) d_tf32 = bits<uint32_t>(c[0]);
    });
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a[2] = {}, b0 = 0; float c[4] = {};
      if (l == 0) c[0] = 1.0f;
      if (l < 2) { a[0] = 0x0C000C00u; b0 = 0x08000800u; }
      emu::mma_ada::fp16_k8(c, a, b0);
      if (l == 0) d_k8f = bits<uint32_t>(c[0]);
    });
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a[2] = {}, b0 = 0; float c[4] = {};
      if (l == 0) c[0] = 1.0f;
      if (l < 2) { a[0] = 0x39803980u; b0 = 0x39003900u; }
      emu::mma_ada::bf16_k8(c, a, b0);
      if (l == 0) d_k8b = bits<uint32_t>(c[0]);
    });
    expect(d_f16 == 0x3F800000u, "sp_f16_k32 drops 4x2^-25");
    expect(d_bf16 == 0x3F800000u, "sp_bf16_k32 drops 4x2^-25");
    expect(d_tf32 == 0x3F800000u, "sp_tf32_k16 drops 4x2^-25");
    expect(d_k8f == 0x3F800000u, "fp16_k8 drops 4x2^-25");
    expect(d_k8b == 0x3F800000u, "bf16_k8 drops 4x2^-25");
  }
}

// Independent FP64 reference oracle (does not reuse emu/tensor_sum.h) run on real sm_89 captures.
namespace ref {
struct Num { double v; int e; };
Num f16(uint16_t c) { int f = (c >> 10) & 31, e = std::max(f, 1) - 15; return {(c & 0x8000 ? -1.0 : 1.0) * std::ldexp((c & 1023) + (f ? 1024 : 0), e - 10), e}; }
Num bf16(uint16_t c) { int f = (c >> 7) & 255, e = std::max(f, 1) - 127; return {(c & 0x8000 ? -1.0 : 1.0) * std::ldexp((c & 127) + (f ? 128 : 0), e - 7), e}; }
Num e4m3(uint8_t c) { int f = (c >> 3) & 15, e = std::max(f, 1) - 7; return {(c & 128 ? -1.0 : 1.0) * std::ldexp((c & 7) + (f ? 8 : 0), e - 3), e}; }
Num e5m2(uint8_t c) { int f = (c >> 2) & 31, e = std::max(f, 1) - 15; return {(c & 128 ? -1.0 : 1.0) * std::ldexp((c & 3) + (f ? 4 : 0), e - 2), e}; }
Num tf32(uint32_t u, bool keep13) {
  if (!keep13) u &= 0xFFFFE000u;
  int f = (u >> 23) & 255, e = std::max(f, 1) - 127;
  return {(u & 0x80000000u ? -1.0 : 1.0) * std::ldexp(double((u & 0x7FFFFFu) + (f ? 0x800000u : 0u)), e - 23), e};
}
struct Way { bool align; int kfrac; int out_bits; bool rne; bool keep13; int pass_k; };
double trunc_u(double v, double u) { return std::trunc(v / u) * u; }
// Exact non-overlapping FP64 expansion (Shewchuk grow-expansion) so unaligned sums never lose a bit.
struct ExactSum {
  std::vector<double> p;
  void add(double b) {
    for (double& a : p) {
      double s = a + b, bb = s - a, e = (a - (s - bb)) + (b - bb);
      a = e; b = s;
    }
    if (b != 0.0) p.push_back(b);
  }
  double hi() const {
    ExactSum tmp;
    for (double x : p) if (x != 0.0) tmp.add(x);
    double s = 0.0;
    for (double x : tmp.p) s += x;
    return s;
  }
  int tail_sign(double rounded) const {
    ExactSum rem;
    for (double x : p) rem.add(x);
    rem.add(-rounded);
    double s = 0.0;
    for (size_t i = rem.p.size(); i-- > 0;) if (rem.p[i] != 0.0) { s = rem.p[i]; break; }
    return (s > 0.0) - (s < 0.0);
  }
};
uint32_t to_f32_exact(const ExactSum& es, int out_bits, bool rne) {
  const double d = es.hi();
  if (d == 0.0) return 0u;
  if (rne && out_bits == 24) {
    // Convert exact expansion to nearest-even FP32 using residual sign for double-rounding safety.
    float f = static_cast<float>(d);
    const int ts = es.tail_sign(static_cast<double>(f));
    const double df = static_cast<double>(f);
    const uint32_t uf = bits<uint32_t>(f);
    if (std::isfinite(f) && df != d && (static_cast<double>(f) == d || ts != 0)) {
      const double err = d - df;
      int e; std::frexp(df, &e);
      const double half = std::ldexp(1.0, std::max(e - 25, -150));
      if (std::fabs(err) == half && ts != 0) {
        if ((err > 0.0 && ts > 0) || (err < 0.0 && ts < 0)) {
          f = std::nextafter(f, ts > 0 ? INFINITY : -INFINITY);
        }
      }
    }
    (void)uf;
    return bits<uint32_t>(f);
  }
  int e; std::frexp(d, &e);
  const double cutv = trunc_u(d, std::ldexp(1.0, std::max(e - 24, -149)));
  float f = static_cast<float>(cutv);
  const int ts = es.tail_sign(cutv);
  if ((d > 0.0 && ts < 0 && cutv > 0.0) || (d < 0.0 && ts > 0 && cutv < 0.0))
    f = std::nextafter(f, 0.0f);
  uint32_t u = bits<uint32_t>(f);
  if (out_bits < 24 && (u & 0x7F800000u) != 0u) u &= ~((1u << (24 - out_bits)) - 1u);
  return u;
}
uint16_t to_f16(const ExactSum& es, bool rne) {
  const double s = es.hi();
  if (s == 0.0) return 0u;
  const uint16_t sg = s < 0.0 ? 0x8000u : 0u;
  const double a = std::fabs(s);
  if (rne) {
    int e; std::frexp(a, &e);
    const int exp = e - 1;
    if (exp > 15) return sg | 0x7C00u;
    if (exp < -25) return sg;
    const double unit = exp < -14 ? std::ldexp(1.0, -24) : std::ldexp(1.0, exp - 10);
    uint64_t q = static_cast<uint64_t>(std::floor(a / unit));
    const double qv = static_cast<double>(q) * unit;
    const double rem = a - qv, half = 0.5 * unit;
    const int mid_ts = (s < 0.0 ? -1 : 1) * es.tail_sign(s < 0.0 ? -(qv + half) : (qv + half));
    if (rem > half || (rem == half && (mid_ts > 0 || (mid_ts == 0 && (q & 1u))))) ++q;
    if (exp < -14) return static_cast<uint16_t>(q >= 0x400u ? (sg | 0x400u) : (sg | q));
    const uint32_t em = (static_cast<uint32_t>(exp + 15) << 10) + static_cast<uint32_t>(q - 1024u);
    return static_cast<uint16_t>(em >= 0x7C00u ? (sg | 0x7C00u) : (sg | em));
  }
  int e; std::frexp(a, &e);
  const int exp = e - 1;
  if (exp > 15) return sg | 0x7BFFu;
  if (exp < -24) return sg;
  const double unit = exp < -14 ? std::ldexp(1.0, -24) : std::ldexp(1.0, exp - 10);
  uint32_t q = static_cast<uint32_t>(std::floor(a / unit));
  const double qv = static_cast<double>(q) * unit;
  const int ts = es.tail_sign(s < 0.0 ? -qv : qv);
  if ((s < 0.0 ? -ts : ts) < 0 && q > 0) --q;
  if (exp < -14) return static_cast<uint16_t>(sg | q);
  return static_cast<uint16_t>(sg | (static_cast<uint32_t>(exp + 15) << 10) | (q & 1023u));
}
uint32_t add_pass_f32(const Way& w, uint32_t acc_bits, const Num* a, const Num* b, int n) {
  const float acc = bits<float>(acc_bits);
  int top = -10000;
  if (acc != 0.0f) top = std::ilogb(acc);
  for (int k = 0; k < n; ++k) if (a[k].v * b[k].v != 0.0) top = std::max(top, a[k].e + b[k].e);
  if (top == -10000) return 0u;
  ExactSum s;
  auto plus = [&](double v) {
    if (w.align) v = trunc_u(v, std::ldexp(1.0, top - w.kfrac));
    s.add(v);
  };
  plus(acc);
  for (int k = 0; k < n; ++k) plus(a[k].v * b[k].v);
  return to_f32_exact(s, w.out_bits, w.rne);
}
uint16_t add_pass_f16(const Way& w, uint16_t acc_h, const Num* a, const Num* b, int n) {
  if ((acc_h & 0x7C00u) == 0x7C00u) return (acc_h & 0x7FFFu) > 0x7C00u ? 0x7FFFu : acc_h;
  const double acc = f16(acc_h).v;
  int top = -10000;
  if (acc != 0.0) top = std::ilogb(acc);
  for (int k = 0; k < n; ++k) if (a[k].v * b[k].v != 0.0) top = std::max(top, a[k].e + b[k].e);
  if (top == -10000) return 0u;
  ExactSum s;
  auto plus = [&](double v) {
    if (w.align) v = trunc_u(v, std::ldexp(1.0, top - w.kfrac));
    s.add(v);
  };
  plus(acc);
  for (int k = 0; k < n; ++k) plus(a[k].v * b[k].v);
  return to_f16(s, w.rne);
}
}  // namespace ref

void oracle_device(const char* sm89_path, const char* tf32_path, const char* f16_path) {
  // 1. sm89.txt: FP16, BF16, E4M3 (prove independent FP64 rule == 0 diff, all wrong models > 0 diff).
  {
    const ref::Way f_ways[6] = {
        {true, 24, 24, false, false, 8},  // Ada rule
        {false, 0, 24, true, false, 8},   // exact RNE
        {false, 0, 24, false, false, 8},  // exact RTZ
        {true, 24, 24, false, false, 16}, // 1xK=16 single pass
        {true, 25, 24, false, false, 8},  // GB10 kFrac=25
        {true, 23, 24, false, false, 8},  // kFrac=23
    };
    const ref::Way e_ways[6] = {
        {true, 13, 14, false, false, 16}, // Ada rule
        {false, 0, 24, true, false, 16},  // exact RNE
        {true, 13, 24, false, false, 16}, // 24-bit output
        {true, 13, 14, false, false, 32}, // 1xK=32 single pass
        {true, 14, 14, false, false, 16}, // kFrac=14
        {true, 12, 14, false, false, 16}, // kFrac=12
    };
    size_t df[6] = {}, db[6] = {}, de[6] = {};
    File f{std::ifstream(sm89_path)};
    if (!f.in) emu::stop("cannot open sm89.txt for oracle");
    for (std::string head; std::getline(f.in, head);) {
      if (head.rfind("fp16_chain ", 0) == 0 || head.rfind("bf16_chain ", 0) == 0) {
        const bool is_b = head[0] == 'b';
        const size_t steps = std::stoul(head.substr(11));
        const auto a = f.u16s("a", steps * 256), b = f.u16s("b", steps * 128);
        const auto c = f.u32s("c", 128), want = f.u32s("d", 128);
        for (int w = 0; w < 6; ++w) {
          std::vector<uint32_t> acc = c;
          for (size_t s = 0; s < steps; ++s) {
            for (size_t i = 0; i < 128; ++i) {
              const size_t row = i / 8, col = i % 8;
              ref::Num na[16], nb[16];
              for (int k = 0; k < 16; ++k) {
                na[k] = is_b ? ref::bf16(a[s * 256 + row * 16 + k]) : ref::f16(a[s * 256 + row * 16 + k]);
                nb[k] = is_b ? ref::bf16(b[s * 128 + col * 16 + k]) : ref::f16(b[s * 128 + col * 16 + k]);
              }
              for (int p = 0; p < 16; p += f_ways[w].pass_k)
                acc[i] = ref::add_pass_f32(f_ways[w], acc[i], na + p, nb + p, f_ways[w].pass_k);
            }
          }
          for (size_t i = 0; i < 128; ++i) (is_b ? db : df)[w] += (acc[i] != want[i]);
        }
      } else if (head.rfind("e4m3_chain ", 0) == 0) {
        const size_t steps = std::stoul(head.substr(11));
        const auto a = f.bytes("a", steps * 512), b = f.bytes("b", steps * 256);
        const auto c = f.u32s("c", 128), want = f.u32s("d", 128);
        for (int w = 0; w < 6; ++w) {
          std::vector<uint32_t> acc = c;
          for (size_t s = 0; s < steps; ++s) {
            for (size_t i = 0; i < 128; ++i) {
              const size_t row = i / 8, col = i % 8;
              ref::Num na[32], nb[32];
              for (int k = 0; k < 32; ++k) {
                na[k] = ref::e4m3(a[s * 512 + row * 32 + k]);
                nb[k] = ref::e4m3(b[s * 256 + col * 32 + k]);
              }
              for (int p = 0; p < 32; p += e_ways[w].pass_k)
                acc[i] = ref::add_pass_f32(e_ways[w], acc[i], na + p, nb + p, e_ways[w].pass_k);
            }
          }
          for (size_t i = 0; i < 128; ++i) de[w] += (acc[i] != want[i]);
        }
      }
    }
    printf("oracle FP16 rule=%zu others=[%zu,%zu,%zu,%zu,%zu]\n", df[0], df[1], df[2], df[3], df[4], df[5]);
    printf("oracle BF16 rule=%zu others=[%zu,%zu,%zu,%zu,%zu]\n", db[0], db[1], db[2], db[3], db[4], db[5]);
    printf("oracle E4M3 rule=%zu others=[%zu,%zu,%zu,%zu,%zu]\n", de[0], de[1], de[2], de[3], de[4], de[5]);
    expect(df[0] == 0 && db[0] == 0 && de[0] == 0, "FP64 oracle rule mismatch on sm89.txt");
    for (int w = 1; w < 6; ++w) {
      expect(df[w] > 0, "FP16 sm89.txt failed to distinguish wrong model " + std::to_string(w));
      expect(db[w] > 0, "BF16 sm89.txt failed to distinguish wrong model " + std::to_string(w));
      expect(de[w] > 0, "E4M3 sm89.txt failed to distinguish wrong model " + std::to_string(w));
    }
  }
  // 2. sm89_tf32.txt: TF32 (prove rule == 0 diff; keep13, exact RNE, 1xK=8, kFrac=25 all > 0 diff).
  {
    const ref::Way t_ways[5] = {
        {true, 24, 24, false, false, 4},  // Ada rule
        {true, 24, 24, false, true, 4},   // keep low 13 bits
        {false, 0, 24, true, false, 4},   // exact RNE
        {true, 24, 24, false, false, 8},  // 1xK=8
        {true, 25, 24, false, false, 4},  // GB10 kFrac=25
    };
    size_t dt[5] = {};
    File f{std::ifstream(tf32_path)};
    if (!f.in) emu::stop("cannot open sm89_tf32.txt for oracle");
    for (std::string head; std::getline(f.in, head);) {
      const size_t steps = std::stoul(head.substr(11));
      const auto a = f.u32s("a", steps * 128), b = f.u32s("b", steps * 64);
      const auto c = f.u32s("c", 128), want = f.u32s("d", 128);
      for (int w = 0; w < 5; ++w) {
        std::vector<uint32_t> acc = c;
        for (size_t s = 0; s < steps; ++s) {
          ref::Num ma[16][8], mb[8][8];
          for (uint32_t l = 0; l < 32; ++l) {
            const uint32_t g = l / 4, t = l % 4;
            for (uint32_t h = 0; h < 2; ++h) {
              ma[g][4 * h + t] = ref::tf32(a[s * 128 + l * 4 + 2 * h], t_ways[w].keep13);
              ma[g + 8][4 * h + t] = ref::tf32(a[s * 128 + l * 4 + 2 * h + 1], t_ways[w].keep13);
              mb[g][4 * h + t] = ref::tf32(b[s * 64 + l * 2 + h], t_ways[w].keep13);
            }
          }
          for (uint32_t l = 0; l < 32; ++l)
            for (uint32_t r = 0; r < 4; ++r) {
              const uint32_t row = l / 4 + 8 * (r / 2), col = 2 * (l % 4) + r % 2;
              for (int p = 0; p < 8; p += t_ways[w].pass_k)
                acc[l * 4 + r] = ref::add_pass_f32(t_ways[w], acc[l * 4 + r], ma[row] + p, mb[col] + p, t_ways[w].pass_k);
            }
        }
        for (size_t i = 0; i < 128; ++i) dt[w] += (acc[i] != want[i]);
      }
    }
    printf("oracle TF32 rule=%zu others=[%zu,%zu,%zu,%zu]\n", dt[0], dt[1], dt[2], dt[3], dt[4]);
    expect(dt[0] == 0, "FP64 oracle rule mismatch on sm89_tf32.txt");
    for (int w = 1; w < 5; ++w) expect(dt[w] > 0, "TF32 sm89_tf32.txt failed to distinguish wrong model " + std::to_string(w));
  }
  // 3. sm89_fp8_f16acc.txt: ALL 8 modes (3 f32-acc + 5 f16-acc).
  //    Honestly reports kFrac +/- 1 sensitivity on random captures (narrow 10-bit FP16 mantissa rarely hits +/-2^-kFrac).
  {
    const ref::Way h_ways[5] = {
        {true, 24, 16, true, false, 8},   // f16_acc rule (RNE, kFrac=24)
        {true, 24, 16, false, false, 8},  // RTZ
        {true, 24, 16, true, false, 16},  // 1xK=16
        {true, 23, 16, true, false, 8},   // kFrac=23
        {true, 25, 16, true, false, 8},   // kFrac=25
    };
    const ref::Way eh_ways[5] = {
        {true, 13, 16, true, false, 16},  // fp8_f16 rule (RNE, kFrac=13)
        {true, 13, 16, false, false, 16}, // RTZ
        {true, 13, 16, true, false, 32},  // 1xK=32
        {true, 12, 16, true, false, 16},  // kFrac=12
        {true, 14, 16, true, false, 16},  // kFrac=14
    };
    const ref::Way ef_ways[6] = {
        {true, 13, 14, false, false, 16}, // fp8_f32 rule
        {false, 0, 24, true, false, 16},  // exact RNE
        {true, 13, 24, false, false, 16}, // 24-bit out
        {true, 13, 14, false, false, 32}, // 1xK=32
        {true, 14, 14, false, false, 16}, // kFrac=14
        {true, 12, 14, false, false, 16}, // kFrac=12
    };
    size_t dh[5] = {}, deh[4][5] = {}, def[3][6] = {};
    File f{std::ifstream(f16_path)};
    if (!f.in) emu::stop("cannot open sm89_fp8_f16acc.txt for oracle");
    auto fp8_idx = [](const std::string& t, bool f16acc) -> int {
      const std::string p = t.substr(0, t.size() - 4);
      if (!f16acc) return p == "e5m2_e5m2" ? 0 : p == "e4m3_e5m2" ? 1 : p == "e5m2_e4m3" ? 2 : -1;
      return p == "e4m3_e4m3" ? 0 : p == "e5m2_e5m2" ? 1 : p == "e4m3_e5m2" ? 2 : p == "e5m2_e4m3" ? 3 : -1;
    };
    for (std::string head; std::getline(f.in, head);) {
      const size_t sp = head.find(' ');
      const std::string tag = head.substr(0, sp);
      const size_t steps = std::stoul(head.substr(sp + 1));
      const bool is_f16acc = tag.size() >= 4 && tag.compare(tag.size() - 4, 4, "_f16") == 0;
      const auto a = f.u32s("a", steps * 128), b = f.u32s("b", steps * 64);
      const auto c = f.u32s("c", is_f16acc ? 64 : 128), want = f.u32s("d", is_f16acc ? 64 : 128);
      if (tag == "f16_f16_f16") {
        for (int w = 0; w < 5; ++w) {
          std::vector<uint32_t> acc = c;
          for (size_t s = 0; s < steps; ++s) {
            ref::Num ma[16][16], mb[8][16];
            for (uint32_t t = 0; t < 32; ++t) {
              const uint32_t q = 2 * (t % 4);
              for (uint32_t e = 0; e < 8; ++e) ma[t / 4 + 8 * (e / 2 % 2)][q + e % 2 + 8 * (e / 4)] = ref::f16((a[s * 128 + t * 4 + e / 2] >> (16 * (e % 2))) & 0xFFFFu);
              for (uint32_t e = 0; e < 4; ++e) mb[t / 4][8 * (e / 2) + q + e % 2] = ref::f16((b[s * 64 + t * 2 + e / 2] >> (16 * (e % 2))) & 0xFFFFu);
            }
            for (uint32_t t = 0; t < 32; ++t) {
              uint32_t out[2] = {};
              for (uint32_t r = 0; r < 4; ++r) {
                uint16_t h = static_cast<uint16_t>((acc[t * 2 + r / 2] >> (16 * (r % 2))) & 0xFFFFu);
                for (int p = 0; p < 16; p += h_ways[w].pass_k)
                  h = ref::add_pass_f16(h_ways[w], h, ma[t / 4 + 8 * (r / 2)] + p, mb[2 * (t % 4) + r % 2] + p, h_ways[w].pass_k);
                out[r / 2] |= static_cast<uint32_t>(h) << (16 * (r % 2));
              }
              acc[t * 2] = out[0]; acc[t * 2 + 1] = out[1];
            }
          }
          for (size_t i = 0; i < 64; ++i) dh[w] += (acc[i] != want[i]);
        }
      } else {
        const int idx = fp8_idx(tag, is_f16acc);
        if (idx < 0) continue;
        const bool a5 = tag.rfind("e5m2_", 0) == 0;
        const bool b5 = tag.find("_e5m2_") != std::string::npos;
        const int nw = is_f16acc ? 5 : 6;
        for (int w = 0; w < nw; ++w) {
          std::vector<uint32_t> acc = c;
          for (size_t s = 0; s < steps; ++s) {
            ref::Num ma[16][32], mb[8][32];
            for (uint32_t i = 0; i < 32; ++i) {
              const uint32_t g = i / 4, t = i % 4;
              for (uint32_t j = 0; j < 4; ++j) {
                for (uint32_t r = 0; r < 4; ++r) {
                  const uint8_t v = static_cast<uint8_t>((a[s * 128 + i * 4 + r] >> (8 * j)) & 255u);
                  ma[g + 8 * (r % 2)][16 * (r / 2) + 4 * t + j] = a5 ? ref::e5m2(v) : ref::e4m3(v);
                }
                for (uint32_t r = 0; r < 2; ++r) {
                  const uint8_t v = static_cast<uint8_t>((b[s * 64 + i * 2 + r] >> (8 * j)) & 255u);
                  mb[g][16 * r + 4 * t + j] = b5 ? ref::e5m2(v) : ref::e4m3(v);
                }
              }
            }
            for (uint32_t i = 0; i < 32; ++i) {
              if (is_f16acc) {
                uint32_t out[2] = {};
                for (uint32_t r = 0; r < 4; ++r) {
                  uint16_t h = static_cast<uint16_t>((acc[i * 2 + r / 2] >> (16 * (r % 2))) & 0xFFFFu);
                  for (int p = 0; p < 32; p += eh_ways[w].pass_k)
                    h = ref::add_pass_f16(eh_ways[w], h, ma[i / 4 + 8 * (r / 2)] + p, mb[2 * (i % 4) + r % 2] + p, eh_ways[w].pass_k);
                  out[r / 2] |= static_cast<uint32_t>(h) << (16 * (r % 2));
                }
                acc[i * 2] = out[0]; acc[i * 2 + 1] = out[1];
              } else {
                for (uint32_t r = 0; r < 4; ++r)
                  for (int p = 0; p < 32; p += ef_ways[w].pass_k)
                    acc[i * 4 + r] = ref::add_pass_f32(ef_ways[w], acc[i * 4 + r], ma[i / 4 + 8 * (r / 2)] + p, mb[2 * (i % 4) + r % 2] + p, ef_ways[w].pass_k);
              }
            }
          }
          const size_t n = is_f16acc ? 64 : 128;
          for (size_t i = 0; i < n; ++i) (is_f16acc ? deh[idx][w] : def[idx][w]) += (acc[i] != want[i]);
        }
      }
    }
    printf("oracle F16ACC rule=%zu rtz=%zu 1p=%zu k23=%zu k25=%zu\n", dh[0], dh[1], dh[2], dh[3], dh[4]);
    // Random FP16-input FP16-acc chains have k23=k25=0 (13 guard bits below 10-bit FP16 mantissa); edges() closes them.
    expect(dh[0] == 0 && dh[1] > 0 && dh[2] > 0, "F16ACC oracle failed rule/rtz/1p check");
    static const char* kF16N[4] = {"E4M3_F16", "E5M2_F16", "E4E5_F16", "E5E4_F16"};
    for (int m = 0; m < 4; ++m) {
      printf("oracle %-8s rule=%zu rtz=%zu 1p=%zu k12=%zu k14=%zu\n", kF16N[m], deh[m][0], deh[m][1], deh[m][2], deh[m][3], deh[m][4]);
      expect(deh[m][0] == 0 && deh[m][1] > 0 && deh[m][2] > 0 && deh[m][3] > 0 && deh[m][4] > 0,
             std::string(kF16N[m]) + " oracle failed rule/rtz/1p/kFrac check");
    }
    static const char* kF32N[3] = {"E5M2_F32", "E4E5_F32", "E5E4_F32"};
    for (int m = 0; m < 3; ++m) {
      printf("oracle %-8s rule=%zu others=[%zu,%zu,%zu,%zu,%zu]\n", kF32N[m], def[m][0], def[m][1], def[m][2], def[m][3], def[m][4], def[m][5]);
      expect(def[m][0] == 0, std::string(kF32N[m]) + " oracle rule mismatch");
      for (int w = 1; w < 6; ++w) expect(def[m][w] > 0, std::string(kF32N[m]) + " oracle missed wrong model " + std::to_string(w));
    }
  }
}

void layer1_new_device(const char* path) {
  File f{std::ifstream(path)};
  if (!f.in) emu::stop("cannot open sm89_layer1_new.txt");
  size_t sections = 0, total_diff = 0;
  for (std::string head; std::getline(f.in, head);) {
    const size_t sp = head.find(' ');
    const std::string tag = head.substr(0, sp);
    const size_t steps = std::stoul(head.substr(sp + 1));
    const bool is_sp = tag.rfind("sp_f16_f16_k16_p", 0) == 0;
    const bool f16acc = is_sp || (tag.size() >= 4 && tag.compare(tag.size() - 4, 4, "_f16") == 0);
    const size_t nc = f16acc ? 64 : 128;
    const auto a = f.u32s("a", steps * 64), b = f.u32s("b", steps * (is_sp ? 64 : 32));
    const auto e = is_sp ? f.u32s("e", steps * 32) : std::vector<uint32_t>{};
    const auto c = f.u32s("c", nc), want = f.u32s("d", nc);
    const uint32_t psel = is_sp ? static_cast<uint32_t>(tag.back() - '0') : 0u;
    std::vector<uint32_t> acc = c, nxt(nc);
    for (size_t s = 0; s < steps; ++s) {
      emu::run_grid(1, 32, 0, [&] {
        const uint32_t l = threadIdx.x;
        const uint32_t xa[2] = {a[s * 64 + l * 2], a[s * 64 + l * 2 + 1]};
        if (is_sp) {
          const uint32_t xb[2] = {b[s * 64 + l * 2], b[s * 64 + l * 2 + 1]};
          uint32_t v[2] = {acc[l * 2], acc[l * 2 + 1]};
          const uint32_t meta = (l % 4 == psel) ? e[s * 32 + l] : 0u;  // poison unselected lanes
          emu::mma_ada::sp_f16_f16_k16(v, xa, xb, meta, psel);
          nxt[l * 2] = v[0]; nxt[l * 2 + 1] = v[1];
        } else if (f16acc) {
          uint32_t v[2] = {acc[l * 2], acc[l * 2 + 1]};
          const uint32_t b0 = b[s * 32 + l];
          if (tag == "d_k16_e4m3_f16") emu::mma_ada::e4m3_f16_k16(v, xa, b0);
          else if (tag == "d_k16_e5m2_f16") emu::mma_ada::e5m2_f16_k16(v, xa, b0);
          else if (tag == "d_k16_e4m3_e5m2_f16") emu::mma_ada::e4m3_e5m2_f16_k16(v, xa, b0);
          else if (tag == "d_k16_e5m2_e4m3_f16") emu::mma_ada::e5m2_e4m3_f16_k16(v, xa, b0);
          else emu::stop("unknown f16 new tag");
          nxt[l * 2] = v[0]; nxt[l * 2 + 1] = v[1];
        } else {
          float v[4];
          for (int r = 0; r < 4; ++r) v[r] = bits<float>(acc[l * 4 + r]);
          const uint32_t b0 = b[s * 32 + l];
          if (tag == "d_k16_e4m3_f32") emu::mma_ada::e4m3_k16(v, xa, b0);
          else if (tag == "d_k16_e5m2_f32") emu::mma_ada::e5m2_k16(v, xa, b0);
          else if (tag == "d_k16_e4m3_e5m2_f32") emu::mma_ada::e4m3_e5m2_k16(v, xa, b0);
          else if (tag == "d_k16_e5m2_e4m3_f32") emu::mma_ada::e5m2_e4m3_k16(v, xa, b0);
          else if (tag == "d_m16n8k4_tf32") emu::mma_ada::tf32_k4(v, xa, b0);
          else emu::stop("unknown f32 new tag");
          for (int r = 0; r < 4; ++r) nxt[l * 4 + r] = bits<uint32_t>(v[r]);
        }
      });
      acc.swap(nxt);
    }
    size_t d = 0;
    for (size_t i = 0; i < nc; ++i) d += (acc[i] != want[i]);
    total_diff += d;
    ++sections;
  }
  printf("layer1_new %zu sections, %zu total diff\n", sections, total_diff);
  expect(sections == 44 && total_diff == 0, "layer1_new mismatch vs sm_89");
}

void places() {
  // Exact small integers across ALL 16x8=128 outputs, ALL 12 ordered 2:4 pairs, and ALL valid psel.
  static constexpr uint8_t kPairs[12] = {0x4, 0x8, 0xC, 0x1, 0x9, 0xD, 0x2, 0x6, 0xE, 0x3, 0x7, 0xB};
  uint64_t rng = 0xD1B54A32D192ED03ull;
  auto draw = [&](uint32_t n) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return static_cast<int>((rng >> 33) % n); };
  auto enc_f16 = [](int v) -> uint16_t {
    if (v == 0) return 0u;
    uint16_t s = v < 0 ? 0x8000u : 0u; int a = std::abs(v), e = 0;
    while ((1 << (e + 1)) <= a) ++e;
    return static_cast<uint16_t>(s | ((e + 15) << 10) | ((a - (1 << e)) << (10 - e)));
  };
  auto enc_bf16 = [](int v) -> uint16_t { return static_cast<uint16_t>(bits<uint32_t>(static_cast<float>(v)) >> 16); };
  auto enc_e4 = [](int v) -> uint8_t {
    if (v == 0) return 0u;
    uint8_t s = v < 0 ? 0x80u : 0u; int a = std::abs(v), e = 0;
    while ((1 << (e + 1)) <= a) ++e;
    return static_cast<uint8_t>(s | ((e + 7) << 3) | ((a - (1 << e)) << (3 - e)));
  };
  auto enc_e5 = [](int v) -> uint8_t {
    if (v == 0) return 0u;
    uint8_t s = v < 0 ? 0x80u : 0u; int a = std::abs(v), e = 0;
    while ((1 << (e + 1)) <= a) ++e;
    return static_cast<uint8_t>(s | ((e + 15) << 2) | ((a - (1 << e)) << (2 - e)));
  };
  auto dec_f16 = [](uint16_t h) -> int { return static_cast<int>(std::lround(ref::f16(h).v)); };

  // Sparse 2:4 f16/bf16/f16_f16 k32 (psel 0,1) & k16 (psel 0..3), plus TF32 k16/k8 (1:2 meta 0x4/0xE).
  for (uint32_t psel = 0; psel < 2; ++psel) {
    int ad[16][32] = {}, bd[8][32] = {}, cd[16][8] = {};
    uint16_t af16[16][16], bf16[8][32], abf[16][16], bbf[8][32];
    uint32_t meta[32] = {};
    for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) cd[m][n] = draw(61) - 30;
    for (int n = 0; n < 8; ++n) for (int k = 0; k < 32; ++k) { bd[n][k] = draw(7) - 3; bf16[n][k] = enc_f16(bd[n][k]); bbf[n][k] = enc_bf16(bd[n][k]); }
    for (uint32_t g = 0; g < 8; ++g)
      for (uint32_t h = 0; h < 2; ++h)
        for (uint32_t rr = 0; rr < 2; ++rr)
          for (uint32_t t = 0; t < 4; ++t) {
            const uint8_t pr = kPairs[(g * 5 + h * 3 + rr * 2 + t + psel) % 12];
            meta[g * 4 + 2 * psel + h] |= static_cast<uint32_t>(pr) << (16 * rr + 4 * t);
            const int v0 = draw(5) - 2, v1 = draw(5) - 2;
            af16[g + 8 * rr][8 * h + 2 * t] = enc_f16(v0); af16[g + 8 * rr][8 * h + 2 * t + 1] = enc_f16(v1);
            abf[g + 8 * rr][8 * h + 2 * t] = enc_bf16(v0); abf[g + 8 * rr][8 * h + 2 * t + 1] = enc_bf16(v1);
            ad[g + 8 * rr][16 * h + 4 * t + (pr & 3u)] = v0;
            ad[g + 8 * rr][16 * h + 4 * t + ((pr >> 2) & 3u)] = v1;
          }
    int out_f[16][8] = {}, out_b[16][8] = {}, out_h[16][8] = {};
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x, g = l / 4, t = l % 4;
      uint32_t xf[4], xb[4], yf[4], yb[4], ch[2] = {}; float cf[4], cb[4];
      for (uint32_t h = 0; h < 2; ++h)
        for (uint32_t rr = 0; rr < 2; ++rr) {
          xf[2 * h + rr] = af16[g + 8 * rr][8 * h + 2 * t] | (uint32_t(af16[g + 8 * rr][8 * h + 2 * t + 1]) << 16);
          xb[2 * h + rr] = abf[g + 8 * rr][8 * h + 2 * t] | (uint32_t(abf[g + 8 * rr][8 * h + 2 * t + 1]) << 16);
        }
      for (uint32_t reg = 0; reg < 4; ++reg) {
        yf[reg] = bf16[g][8 * reg + 2 * t] | (uint32_t(bf16[g][8 * reg + 2 * t + 1]) << 16);
        yb[reg] = bbf[g][8 * reg + 2 * t] | (uint32_t(bbf[g][8 * reg + 2 * t + 1]) << 16);
      }
      for (uint32_t r = 0; r < 4; ++r) {
        const int cv = cd[g + 8 * (r / 2)][2 * t + r % 2];
        cf[r] = cb[r] = static_cast<float>(cv);
        ch[r / 2] |= static_cast<uint32_t>(enc_f16(cv)) << (16 * (r % 2));
      }
      emu::mma_ada::sp_f16_k32(cf, xf, yf, meta[l], psel);
      emu::mma_ada::sp_bf16_k32(cb, xb, yb, meta[l], psel);
      emu::mma_ada::sp_f16_f16_k32(ch, xf, yf, meta[l], psel);
      for (uint32_t r = 0; r < 4; ++r) {
        out_f[g + 8 * (r / 2)][2 * t + r % 2] = static_cast<int>(std::lround(cf[r]));
        out_b[g + 8 * (r / 2)][2 * t + r % 2] = static_cast<int>(std::lround(cb[r]));
        out_h[g + 8 * (r / 2)][2 * t + r % 2] = dec_f16(static_cast<uint16_t>((ch[r / 2] >> (16 * (r % 2))) & 0xFFFFu));
      }
    });
    for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) {
      int sum = cd[m][n]; for (int k = 0; k < 32; ++k) sum += ad[m][k] * bd[n][k];
      expect(out_f[m][n] == sum && out_b[m][n] == sum && out_h[m][n] == sum, "places sp_k32 mismatch");
    }
  }
  // Sparse k16 (f16, bf16, f16_f16) for all psel 0..3 with poisoned unselected lanes.
  for (uint32_t psel = 0; psel < 4; ++psel) {
    int ad[16][16] = {}, bd[8][16] = {}, cd[16][8] = {};
    uint16_t af[16][8], bf[8][16], ab[16][8], bb[8][16];
    uint32_t meta[32] = {};
    for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) cd[m][n] = draw(41) - 20;
    for (int n = 0; n < 8; ++n) for (int k = 0; k < 16; ++k) { bd[n][k] = draw(5) - 2; bf[n][k] = enc_f16(bd[n][k]); bb[n][k] = enc_bf16(bd[n][k]); }
    for (uint32_t g = 0; g < 8; ++g)
      for (uint32_t rr = 0; rr < 2; ++rr)
        for (uint32_t t = 0; t < 4; ++t) {
          const uint8_t pr = kPairs[(g * 3 + rr * 5 + t * 2 + psel) % 12];
          meta[g * 4 + psel] |= static_cast<uint32_t>(pr) << (16 * rr + 4 * t);
          const int v0 = draw(5) - 2, v1 = draw(5) - 2;
          af[g + 8 * rr][2 * t] = enc_f16(v0); af[g + 8 * rr][2 * t + 1] = enc_f16(v1);
          ab[g + 8 * rr][2 * t] = enc_bf16(v0); ab[g + 8 * rr][2 * t + 1] = enc_bf16(v1);
          ad[g + 8 * rr][4 * t + (pr & 3u)] = v0; ad[g + 8 * rr][4 * t + ((pr >> 2) & 3u)] = v1;
        }
    int of[16][8] = {}, ob[16][8] = {}, oh[16][8] = {};
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x, g = l / 4, t = l % 4;
      uint32_t xf[2], xb[2], yf[2], yb[2], ch[2] = {}; float cf[4], cb[4];
      for (uint32_t rr = 0; rr < 2; ++rr) {
        xf[rr] = af[g + 8 * rr][2 * t] | (uint32_t(af[g + 8 * rr][2 * t + 1]) << 16);
        xb[rr] = ab[g + 8 * rr][2 * t] | (uint32_t(ab[g + 8 * rr][2 * t + 1]) << 16);
        yf[rr] = bf[g][8 * rr + 2 * t] | (uint32_t(bf[g][8 * rr + 2 * t + 1]) << 16);
        yb[rr] = bb[g][8 * rr + 2 * t] | (uint32_t(bb[g][8 * rr + 2 * t + 1]) << 16);
      }
      for (uint32_t r = 0; r < 4; ++r) {
        const int cv = cd[g + 8 * (r / 2)][2 * t + r % 2];
        cf[r] = cb[r] = static_cast<float>(cv);
        ch[r / 2] |= static_cast<uint32_t>(enc_f16(cv)) << (16 * (r % 2));
      }
      emu::mma_ada::sp_f16_k16(cf, xf, yf, meta[l], psel);
      emu::mma_ada::sp_bf16_k16(cb, xb, yb, meta[l], psel);
      emu::mma_ada::sp_f16_f16_k16(ch, xf, yf, meta[l], psel);
      for (uint32_t r = 0; r < 4; ++r) {
        of[g + 8 * (r / 2)][2 * t + r % 2] = static_cast<int>(std::lround(cf[r]));
        ob[g + 8 * (r / 2)][2 * t + r % 2] = static_cast<int>(std::lround(cb[r]));
        oh[g + 8 * (r / 2)][2 * t + r % 2] = dec_f16(static_cast<uint16_t>((ch[r / 2] >> (16 * (r % 2))) & 0xFFFFu));
      }
    });
    for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) {
      int sum = cd[m][n]; for (int k = 0; k < 16; ++k) sum += ad[m][k] * bd[n][k];
      expect(of[m][n] == sum && ob[m][n] == sum && oh[m][n] == sum, "places sp_k16 mismatch");
    }
  }
  // Sparse FP8 k64 (all 4 sign combos) + Dense FP8 k16 (all 8) + TF32 k4 + f16/bf16/f16_f16 k8.
  {
    int ad[16][64] = {}, bd[8][64] = {}, cd[16][8] = {};
    uint8_t ae4[16][32], ae5[16][32], be4[8][64], be5[8][64];
    uint32_t meta[32] = {};
    for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) cd[m][n] = draw(31) - 15;
    for (int n = 0; n < 8; ++n) for (int k = 0; k < 64; ++k) { bd[n][k] = draw(5) - 2; be4[n][k] = enc_e4(bd[n][k]); be5[n][k] = enc_e5(bd[n][k]); }
    for (uint32_t g = 0; g < 8; ++g)
      for (uint32_t h = 0; h < 2; ++h)
        for (uint32_t rr = 0; rr < 2; ++rr)
          for (uint32_t t = 0; t < 4; ++t)
            for (uint32_t p = 0; p < 2; ++p) {
              const uint8_t pr = kPairs[(g + h * 7 + rr * 3 + t * 5 + p * 2) % 12];
              meta[g * 4 + 2 * h + rr] |= static_cast<uint32_t>(pr) << (8 * t + 4 * p);
              const int v0 = draw(5) - 2, v1 = draw(5) - 2;
              const uint32_t ak = 16 * h + 4 * t + 2 * p;
              ae4[g + 8 * rr][ak] = enc_e4(v0); ae4[g + 8 * rr][ak + 1] = enc_e4(v1);
              ae5[g + 8 * rr][ak] = enc_e5(v0); ae5[g + 8 * rr][ak + 1] = enc_e5(v1);
              ad[g + 8 * rr][32 * h + 8 * t + 4 * p + (pr & 3u)] = v0;
              ad[g + 8 * rr][32 * h + 8 * t + 4 * p + ((pr >> 2) & 3u)] = v1;
            }
    int o0[16][8] = {}, o1[16][8] = {}, o2[16][8] = {}, o3[16][8] = {};
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x, g = l / 4, t = l % 4;
      uint32_t x4[4] = {}, x5[4] = {}, y4[4] = {}, y5[4] = {}; float c0[4], c1[4], c2[4], c3[4];
      for (uint32_t h = 0; h < 2; ++h) for (uint32_t rr = 0; rr < 2; ++rr)
        for (uint32_t j = 0; j < 4; ++j) {
          x4[2 * h + rr] |= uint32_t(ae4[g + 8 * rr][16 * h + 4 * t + j]) << (8 * j);
          x5[2 * h + rr] |= uint32_t(ae5[g + 8 * rr][16 * h + 4 * t + j]) << (8 * j);
        }
      for (uint32_t reg = 0; reg < 4; ++reg) for (uint32_t j = 0; j < 4; ++j) {
        y4[reg] |= uint32_t(be4[g][16 * reg + 4 * t + j]) << (8 * j);
        y5[reg] |= uint32_t(be5[g][16 * reg + 4 * t + j]) << (8 * j);
      }
      for (uint32_t r = 0; r < 4; ++r) c0[r] = c1[r] = c2[r] = c3[r] = static_cast<float>(cd[g + 8 * (r / 2)][2 * t + r % 2]);
      emu::mma_ada::sp_e4m3_k64(c0, x4, y4, meta[l]);
      emu::mma_ada::sp_e5m2_k64(c1, x5, y5, meta[l]);
      emu::mma_ada::sp_e4m3_e5m2_k64(c2, x4, y5, meta[l]);
      emu::mma_ada::sp_e5m2_e4m3_k64(c3, x5, y4, meta[l]);
      for (uint32_t r = 0; r < 4; ++r) {
        const uint32_t m = g + 8 * (r / 2), n = 2 * t + r % 2;
        o0[m][n] = int(std::lround(c0[r])); o1[m][n] = int(std::lround(c1[r]));
        o2[m][n] = int(std::lround(c2[r])); o3[m][n] = int(std::lround(c3[r]));
      }
    });
    for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) {
      int sum = cd[m][n]; for (int k = 0; k < 64; ++k) sum += ad[m][k] * bd[n][k];
      expect(o0[m][n] == sum && o1[m][n] == sum && o2[m][n] == sum && o3[m][n] == sum, "places sp_fp8_k64 mismatch");
    }
    // Dense FP8 k16 (all 8 variants), TF32 k4, and f16/bf16/f16_f16 k8
    int ae[16][16], be[8][16];
    for (int m = 0; m < 16; ++m) for (int k = 0; k < 16; ++k) ae[m][k] = draw(5) - 2;
    for (int n = 0; n < 8; ++n) for (int k = 0; k < 16; ++k) be[n][k] = draw(5) - 2;
    int r8[8][16][8] = {}, rt4[16][8] = {};
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x, g = l / 4, t = l % 4;
      uint32_t x4[2] = {}, x5[2] = {}, y4 = 0, y5 = 0;
      for (uint32_t j = 0; j < 4; ++j) {
        x4[0] |= uint32_t(enc_e4(ae[g][4 * t + j])) << (8 * j);
        x4[1] |= uint32_t(enc_e4(ae[g + 8][4 * t + j])) << (8 * j);
        x5[0] |= uint32_t(enc_e5(ae[g][4 * t + j])) << (8 * j);
        x5[1] |= uint32_t(enc_e5(ae[g + 8][4 * t + j])) << (8 * j);
        y4 |= uint32_t(enc_e4(be[g][4 * t + j])) << (8 * j);
        y5 |= uint32_t(enc_e5(be[g][4 * t + j])) << (8 * j);
      }
      float cf[4][4]; uint32_t ch[4][2] = {};
      for (int q = 0; q < 4; ++q) for (uint32_t r = 0; r < 4; ++r) {
        const int cv = cd[g + 8 * (r / 2)][2 * t + r % 2];
        cf[q][r] = float(cv); ch[q][r / 2] |= uint32_t(enc_f16(cv)) << (16 * (r % 2));
      }
      emu::mma_ada::e4m3_k16(cf[0], x4, y4);
      emu::mma_ada::e5m2_k16(cf[1], x5, y5);
      emu::mma_ada::e4m3_e5m2_k16(cf[2], x4, y5);
      emu::mma_ada::e5m2_e4m3_k16(cf[3], x5, y4);
      emu::mma_ada::e4m3_f16_k16(ch[0], x4, y4);
      emu::mma_ada::e5m2_f16_k16(ch[1], x5, y5);
      emu::mma_ada::e4m3_e5m2_f16_k16(ch[2], x4, y5);
      emu::mma_ada::e5m2_e4m3_f16_k16(ch[3], x5, y4);
      uint32_t xt[2] = {bits<uint32_t>(float(ae[g][t])), bits<uint32_t>(float(ae[g + 8][t]))};
      float ct[4]; for (uint32_t r = 0; r < 4; ++r) ct[r] = float(cd[g + 8 * (r / 2)][2 * t + r % 2]);
      emu::mma_ada::tf32_k4(ct, xt, bits<uint32_t>(float(be[g][t])));
      for (uint32_t r = 0; r < 4; ++r) {
        const uint32_t m = g + 8 * (r / 2), n = 2 * t + r % 2;
        for (int q = 0; q < 4; ++q) {
          r8[q][m][n] = int(std::lround(cf[q][r]));
          r8[4 + q][m][n] = dec_f16(static_cast<uint16_t>((ch[q][r / 2] >> (16 * (r % 2))) & 0xFFFFu));
        }
        rt4[m][n] = int(std::lround(ct[r]));
      }
    });
    for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) {
      int s16 = cd[m][n], s4 = cd[m][n];
      for (int k = 0; k < 16; ++k) s16 += ae[m][k] * be[n][k];
      for (int k = 0; k < 4; ++k) s4 += ae[m][k] * be[n][k];
      for (int q = 0; q < 8; ++q) expect(r8[q][m][n] == s16, "places fp8_k16 mismatch");
      expect(rt4[m][n] == s4, "places tf32_k4 mismatch");
    }
    // Dense k8 (f16, bf16, f16_f16) and sparse TF32 (k16 psel 0..1, k8 psel 0..3).
    int rkf[16][8] = {}, rkb[16][8] = {}, rkh[16][8] = {};
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x, g = l / 4, t = l % 4;
      uint32_t xf[2] = {enc_f16(ae[g][2 * t]) | (uint32_t(enc_f16(ae[g][2 * t + 1])) << 16),
                        enc_f16(ae[g + 8][2 * t]) | (uint32_t(enc_f16(ae[g + 8][2 * t + 1])) << 16)};
      uint32_t xb[2] = {enc_bf16(ae[g][2 * t]) | (uint32_t(enc_bf16(ae[g][2 * t + 1])) << 16),
                        enc_bf16(ae[g + 8][2 * t]) | (uint32_t(enc_bf16(ae[g + 8][2 * t + 1])) << 16)};
      uint32_t yf = enc_f16(be[g][2 * t]) | (uint32_t(enc_f16(be[g][2 * t + 1])) << 16);
      uint32_t yb = enc_bf16(be[g][2 * t]) | (uint32_t(enc_bf16(be[g][2 * t + 1])) << 16);
      float cf[4], cb[4]; uint32_t ch[2] = {};
      for (uint32_t r = 0; r < 4; ++r) {
        const int cv = cd[g + 8 * (r / 2)][2 * t + r % 2];
        cf[r] = cb[r] = float(cv); ch[r / 2] |= uint32_t(enc_f16(cv)) << (16 * (r % 2));
      }
      emu::mma_ada::fp16_k8(cf, xf, yf);
      emu::mma_ada::bf16_k8(cb, xb, yb);
      emu::mma_ada::fp16_f16_k8(ch, xf, yf);
      for (uint32_t r = 0; r < 4; ++r) {
        const uint32_t m = g + 8 * (r / 2), n = 2 * t + r % 2;
        rkf[m][n] = int(std::lround(cf[r])); rkb[m][n] = int(std::lround(cb[r]));
        rkh[m][n] = dec_f16(static_cast<uint16_t>((ch[r / 2] >> (16 * (r % 2))) & 0xFFFFu));
      }
    });
    for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) {
      int s8 = cd[m][n]; for (int k = 0; k < 8; ++k) s8 += ae[m][k] * be[n][k];
      expect(rkf[m][n] == s8 && rkb[m][n] == s8 && rkh[m][n] == s8, "places k8 mismatch");
    }
    for (uint32_t psel = 0; psel < 2; ++psel) {
      int ta[16][16] = {}, tb[8][16] = {}, ot[16][8] = {}; uint32_t tm[32] = {};
      for (int n = 0; n < 8; ++n) for (int k = 0; k < 16; ++k) tb[n][k] = draw(5) - 2;
      for (uint32_t g = 0; g < 8; ++g) for (uint32_t h = 0; h < 2; ++h) for (uint32_t rr = 0; rr < 2; ++rr) for (uint32_t t = 0; t < 4; ++t) {
        const uint32_t slot = (g + h + rr + t + psel) & 1u;
        tm[g * 4 + 2 * psel + h] |= (slot ? 0xEu : 0x4u) << (16 * rr + 4 * t);
        ta[g + 8 * rr][8 * h + 2 * t + slot] = draw(5) - 2;
      }
      emu::run_grid(1, 32, 0, [&] {
        const uint32_t l = threadIdx.x, g = l / 4, t = l % 4;
        uint32_t x[4], y[4]; float c[4];
        for (uint32_t h = 0; h < 2; ++h) for (uint32_t rr = 0; rr < 2; ++rr) {
          const uint32_t slot = (g + h + rr + t + psel) & 1u;
          x[2 * h + rr] = bits<uint32_t>(float(ta[g + 8 * rr][8 * h + 2 * t + slot]));
        }
        for (uint32_t reg = 0; reg < 4; ++reg) y[reg] = bits<uint32_t>(float(tb[g][4 * reg + t]));
        for (uint32_t r = 0; r < 4; ++r) c[r] = float(cd[g + 8 * (r / 2)][2 * t + r % 2]);
        emu::mma_ada::sp_tf32_k16(c, x, y, tm[l], psel);
        for (uint32_t r = 0; r < 4; ++r) ot[g + 8 * (r / 2)][2 * t + r % 2] = int(std::lround(c[r]));
      });
      for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) {
        int s = cd[m][n]; for (int k = 0; k < 16; ++k) s += ta[m][k] * tb[n][k];
        expect(ot[m][n] == s, "places sp_tf32_k16 mismatch");
      }
    }
    for (uint32_t psel = 0; psel < 4; ++psel) {
      int ta[16][8] = {}, tb[8][8] = {}, ot[16][8] = {}; uint32_t tm[32] = {};
      for (int n = 0; n < 8; ++n) for (int k = 0; k < 8; ++k) tb[n][k] = draw(5) - 2;
      for (uint32_t g = 0; g < 8; ++g) for (uint32_t rr = 0; rr < 2; ++rr) for (uint32_t t = 0; t < 4; ++t) {
        const uint32_t slot = (g + rr + t + psel) & 1u;
        tm[g * 4 + psel] |= (slot ? 0xEu : 0x4u) << (16 * rr + 4 * t);
        ta[g + 8 * rr][2 * t + slot] = draw(5) - 2;
      }
      emu::run_grid(1, 32, 0, [&] {
        const uint32_t l = threadIdx.x, g = l / 4, t = l % 4;
        uint32_t x[2], y[2]; float c[4];
        for (uint32_t rr = 0; rr < 2; ++rr) {
          const uint32_t slot = (g + rr + t + psel) & 1u;
          x[rr] = bits<uint32_t>(float(ta[g + 8 * rr][2 * t + slot]));
          y[rr] = bits<uint32_t>(float(tb[g][4 * rr + t]));
        }
        for (uint32_t r = 0; r < 4; ++r) c[r] = float(cd[g + 8 * (r / 2)][2 * t + r % 2]);
        emu::mma_ada::sp_tf32_k8(c, x, y, tm[l], psel);
        for (uint32_t r = 0; r < 4; ++r) ot[g + 8 * (r / 2)][2 * t + r % 2] = int(std::lround(c[r]));
      });
      for (int m = 0; m < 16; ++m) for (int n = 0; n < 8; ++n) {
        int s = cd[m][n]; for (int k = 0; k < 8; ++k) s += ta[m][k] * tb[n][k];
        expect(ot[m][n] == s, "places sp_tf32_k8 mismatch");
      }
    }
  }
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

  // Layer 1 edge cases verified on RTX 4060 Ti (sm_89, CUDA 13.5).
  auto run_fp8_edge = [](auto fn, uint32_t a0, uint32_t b0, uint32_t c0, uint32_t a2 = 0, uint32_t b1 = 0) {
    uint32_t d0 = 0;
    emu::run_grid(1, 32, 0, [&] {
      uint32_t x[4] = {}, y[2] = {};
      float v[4] = {};
      if (threadIdx.x == 0) {
        x[0] = a0; x[2] = a2; y[0] = b0; y[1] = b1; v[0] = bits<float>(c0);
      }
      fn(v, x, y);
      if (threadIdx.x == 0) d0 = bits<uint32_t>(v[0]);
    });
    return d0;
  };
  auto run_f16acc_edge = [](auto fn, uint32_t a0, uint32_t b0, uint32_t c0, uint32_t a2 = 0, uint32_t b1 = 0) {
    uint32_t d0 = 0;
    emu::run_grid(1, 32, 0, [&] {
      uint32_t x[4] = {}, y[2] = {}, v[2] = {};
      if (threadIdx.x == 0) { x[0] = a0; x[2] = a2; y[0] = b0; y[1] = b1; v[0] = c0; }
      fn(v, x, y);
      if (threadIdx.x == 0) d0 = v[0] & 0xFFFFu;
    });
    return d0;
  };

  // e5m2, e4m3_e5m2, e5m2_e4m3 (f32 acc)
  auto check_fp8_f32_edges = [&](const char* tag, auto fn, bool a5, bool b5) {
    const uint32_t oneB = b5 ? 0x3Cu : 0x38u, maxA = a5 ? 0x7Bu : 0x7Eu, maxB = b5 ? 0x7Bu : 0x7Eu;
    const uint32_t nanA = a5 ? 0x7Du : 0x7Fu, negNanA = a5 ? 0xFDu : 0xFFu;
    expect(run_fp8_edge(fn, 0x00u, maxB, 0x0D800000u) == 0x0D800000u, std::string(tag) + " zero excluded from top");
    expect(run_fp8_edge(fn, 0x00u, 0x00u, 0x00100000u) == 0x00100000u, std::string(tag) + " subnormal C kept");
    expect(run_fp8_edge(fn, 0x80u, oneB, 0x80000000u) == 0x00000000u, std::string(tag) + " -0 + -0 -> +0");
    expect(run_fp8_edge(fn, maxA, maxB, 0x7F7FFFFFu) == 0x7F7FFC00u, std::string(tag) + " FLT_MAX ovf RTZ 14b");
    expect(run_fp8_edge(fn, nanA, oneB, 0u) == emu::kNan, std::string(tag) + " NaN -> 0x7fffffff");
    expect(run_fp8_edge(fn, negNanA, oneB, 0u) == emu::kNan, std::string(tag) + " -NaN -> 0x7fffffff");
    expect(run_fp8_edge(fn, 0u, 0u, 0x7FC01234u) == emu::kNan, std::string(tag) + " qNaN C");
    expect(run_fp8_edge(fn, 0u, 0u, 0x7F801234u) == emu::kNan, std::string(tag) + " sNaN C");
    if (a5) {
      expect(run_fp8_edge(fn, 0x7Cu, 0x00u, 0u) == emu::kNan, std::string(tag) + " Inf*0");
      expect(run_fp8_edge(fn, 0x7Cu, oneB, 0xFF800000u) == emu::kNan, std::string(tag) + " Inf-Inf");
      expect(run_fp8_edge(fn, 0x7Cu, oneB, 0x7F800000u) == 0x7F800000u, std::string(tag) + " +Inf");
      expect(run_fp8_edge(fn, 0xFCu, oneB, 0u) == 0xFF800000u, std::string(tag) + " -Inf");
      expect(run_fp8_edge(fn, 0x7Cu, oneB, 0u, 0xFCu, oneB) == emu::kNan, std::string(tag) + " pass0 +Inf pass1 -Inf");
      expect(run_fp8_edge(fn, 0x7Cu, oneB, 0u, 0xBCu, oneB) == 0x7F800000u, std::string(tag) + " pass0 +Inf pass1 -1");
    }
  };
  check_fp8_f32_edges("e5m2_f32", emu::mma_ada::e5m2, true, true);
  check_fp8_f32_edges("e4m3_e5m2_f32", emu::mma_ada::e4m3_e5m2, false, true);
  check_fp8_f32_edges("e5m2_e4m3_f32", emu::mma_ada::e5m2_e4m3, true, false);
  // B-operand E5M2 Inf/NaN/sNaN edges on e4m3_e5m2 (f32 and f16 acc), verified on sm_89.
  expect(run_fp8_edge(emu::mma_ada::e4m3_e5m2, 0x00u, 0x7Cu, 0u) == emu::kNan, "e4m3_e5m2_f32 b5 0*Inf");
  expect(run_fp8_edge(emu::mma_ada::e4m3_e5m2, 0x38u, 0x7Cu, 0xFF800000u) == emu::kNan, "e4m3_e5m2_f32 b5 Inf-Inf");
  expect(run_fp8_edge(emu::mma_ada::e4m3_e5m2, 0x38u, 0xFCu, 0u) == 0xFF800000u, "e4m3_e5m2_f32 b5 -Inf");
  expect(run_fp8_edge(emu::mma_ada::e4m3_e5m2, 0x38u, 0x7Du, 0u) == emu::kNan, "e4m3_e5m2_f32 b5 sNaN");
  expect(run_fp8_edge(emu::mma_ada::e4m3_e5m2, 0x38u, 0xFDu, 0u) == emu::kNan, "e4m3_e5m2_f32 b5 -NaN");
  expect(run_f16acc_edge(emu::mma_ada::e4m3_e5m2_f16, 0x00u, 0x7Cu, 0u) == 0x7FFFu, "e4m3_e5m2_f16 b5 0*Inf");
  expect(run_f16acc_edge(emu::mma_ada::e4m3_e5m2_f16, 0x38u, 0x7Cu, 0xFC00u) == 0x7FFFu, "e4m3_e5m2_f16 b5 Inf-Inf");
  expect(run_f16acc_edge(emu::mma_ada::e4m3_e5m2_f16, 0x38u, 0xFCu, 0u) == 0xFC00u, "e4m3_e5m2_f16 b5 -Inf");
  expect(run_f16acc_edge(emu::mma_ada::e4m3_e5m2_f16, 0x38u, 0x7Du, 0u) == 0x7FFFu, "e4m3_e5m2_f16 b5 sNaN");
  expect(run_fp8_edge(emu::mma_ada::e4m3_e5m2, 0x01u, 0x3Cu, 0x35800000u) == 0x3B000000u, "e4m3_e5m2 emin=-6 drops 2^-20");
  expect(run_fp8_edge(emu::mma_ada::e5m2, 0x01u, 0x3Cu, 0x2F800000u) == 0x37800000u, "e5m2 subnormal drops 2^-32");

  // All five FP16-accumulator modes
  auto check_f16acc_edges = [&](const char* tag, auto fn, bool a5, bool b5) {
    const uint32_t oneB = b5 ? 0x3Cu : 0x38u, maxA = a5 ? 0x7Bu : 0x7Eu, maxB = b5 ? 0x7Bu : 0x7Eu;
    const uint32_t nanA = a5 ? 0x7Du : 0x7Fu, negNanA = a5 ? 0xFDu : 0xFFu;
    expect(run_f16acc_edge(fn, 0u, maxB, 0x0001u) == 0x0001u, std::string(tag) + " zero excl subnormal C");
    expect(run_f16acc_edge(fn, 0x80u, oneB, 0x8000u) == 0x0000u, std::string(tag) + " -0 + -0 -> +0");
    expect(run_f16acc_edge(fn, maxA, maxB, 0x7BFFu) == 0x7C00u, std::string(tag) + " f16max ovf -> +Inf");
    expect(run_f16acc_edge(fn, maxA, maxB, 0x7BFFu, maxA | 0x80u, maxB) == 0x7C00u, std::string(tag) + " pass0 +Inf persists");
    expect(run_f16acc_edge(fn, nanA, oneB, 0u) == 0x7FFFu, std::string(tag) + " NaN -> 0x7fff");
    expect(run_f16acc_edge(fn, negNanA, oneB, 0u) == 0x7FFFu, std::string(tag) + " -NaN -> 0x7fff");
    expect(run_f16acc_edge(fn, 0u, 0u, 0x7E01u) == 0x7FFFu, std::string(tag) + " qNaN C");
    expect(run_f16acc_edge(fn, 0u, 0u, 0x7C01u) == 0x7FFFu, std::string(tag) + " sNaN C");
    expect(run_f16acc_edge(fn, 0u, 0u, 0x7C00u) == 0x7C00u, std::string(tag) + " +Inf C");
    expect(run_f16acc_edge(fn, 0u, 0u, 0xFC00u) == 0xFC00u, std::string(tag) + " -Inf C");
    if (a5) {
      expect(run_f16acc_edge(fn, 0x7Cu, 0u, 0u) == 0x7FFFu, std::string(tag) + " Inf*0");
      expect(run_f16acc_edge(fn, 0x7Cu, oneB, 0xFC00u) == 0x7FFFu, std::string(tag) + " Inf-Inf");
    }
  };
  expect(run_f16acc_edge(emu::mma_ada::f16_acc, 0u, 0x7BFFu, 0x0001u) == 0x0001u, "f16_acc zero excl subnormal C");
  expect(run_f16acc_edge(emu::mma_ada::f16_acc, 0x8000u, 0x3C00u, 0x8000u) == 0x0000u, "f16_acc -0 + -0 -> +0");
  expect(run_f16acc_edge(emu::mma_ada::f16_acc, 0x7BFFu, 0x7BFFu, 0x7BFFu) == 0x7C00u, "f16_acc ovf -> +Inf");
  expect(run_f16acc_edge(emu::mma_ada::f16_acc, 0x7BFFu, 0x3C00u, 0x7BFFu, 0xFBFFu, 0x3C00u) == 0x7C00u, "f16_acc pass0 +Inf persists");
  expect(run_f16acc_edge(emu::mma_ada::f16_acc, 0x0001u, 0x3C00u, 0u) == 0x0001u, "f16_acc subnormal 2^-24");
  expect(run_f16acc_edge(emu::mma_ada::f16_acc, 0x7E01u, 0x3C00u, 0u) == 0x7FFFu, "f16_acc qNaN");
  expect(run_f16acc_edge(emu::mma_ada::f16_acc, 0x7C01u, 0x3C00u, 0u) == 0x7FFFu, "f16_acc sNaN");
  expect(run_f16acc_edge(emu::mma_ada::f16_acc, 0x7C00u, 0u, 0u) == 0x7FFFu, "f16_acc Inf*0");
  expect(run_f16acc_edge(emu::mma_ada::f16_acc, 0x7C00u, 0x3C00u, 0xFC00u) == 0x7FFFu, "f16_acc Inf-Inf");
  check_f16acc_edges("e4m3_f16", emu::mma_ada::e4m3_f16, false, false);
  check_f16acc_edges("e5m2_f16", emu::mma_ada::e5m2_f16, true, true);
  check_f16acc_edges("e4m3_e5m2_f16", emu::mma_ada::e4m3_e5m2_f16, false, true);
  check_f16acc_edges("e5m2_e4m3_f16", emu::mma_ada::e5m2_e4m3_f16, true, false);
  expect(run_f16acc_edge(emu::mma_ada::e4m3_f16, 0x04u, 0x18u, 0x3C00u) == 0x3C00u, "e4m3_f16 RNE tie-even 1+2^-11");
  expect(run_f16acc_edge(emu::mma_ada::e5m2_f16, 0x10u, 0x3Cu, 0x3C00u) == 0x3C00u, "e5m2_f16 RNE tie-even 1+2^-11");
  expect(run_f16acc_edge(emu::mma_ada::e4m3_e5m2_f16, 0x04u, 0x2Cu, 0x3C00u) == 0x3C00u, "e4m3_e5m2_f16 RNE tie-even 1+2^-11");
  expect(run_f16acc_edge(emu::mma_ada::e5m2_e4m3_f16, 0x10u, 0x38u, 0x3C00u) == 0x3C00u, "e5m2_e4m3_f16 RNE tie-even 1+2^-11");

  // TF32 edges verified on sm_89
  expect(tf32_one(0u, 0x7F7FE000u, 0u, 0u, 0x0D800000u) == 0x0D800000u, "TF32 zero excluded from top");
  expect(tf32_one(0x00002000u, 0x3F800000u, 0u, 0u, 0u) == 0x00002000u, "TF32 subnormal 2^-136 kept");
  expect(tf32_one(0x00001FFFu, 0x3F800000u, 0u, 0u, 0u) == 0u, "TF32 subnormal low 13 bits truncated");
  expect(tf32_one(0x7F7FE000u, 0x40000000u, 0u, 0u, 0x7F7FFFFFu) == 0x7F800000u, "TF32 FLT_MAX overflow -> +Inf");
  expect(tf32_one(0x7F800000u, 0u, 0u, 0u, 0u) == emu::kNan, "TF32 Inf*0");
  expect(tf32_one(0x7F800000u, 0x3F800000u, 0u, 0u, 0xFF800000u) == emu::kNan, "TF32 Inf-Inf");
  expect(tf32_one(0x7F802000u, 0x3F800000u, 0u, 0u, 0u) == emu::kNan, "TF32 sNaN");
  expect(tf32_one(0xFFC02000u, 0x3F800000u, 0u, 0u, 0u) == emu::kNan, "TF32 -qNaN");

  // Sparse pass-boundary proofs verified on sm_89
  for (int kp : {4, 8, 16}) {
    uint32_t d0 = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t x[4] = {}, y[4] = {};
      float v[4] = {};
      if (l == 0) { x[0] = 0xBE003E00u; y[0] = 0x3E003E00u; }
      const uint32_t t = (uint32_t)(kp % 16) / 4u, reg = 2u * (uint32_t)(kp / 16);
      if (l == t) { x[reg] = 0x0800u; y[reg] = 0x0800u; }
      emu::mma_ada::sp_f16_k32(v, x, y, 0x44444444u, 0u);
      if (l == 0) d0 = bits<uint32_t>(v[0]);
    });
    expect(d0 == (kp == 16 ? 0x32800000u : 0u), "sp_f16_k32 2xK=16 boundary");
  }
  for (int kp : {8, 16}) {
    uint32_t d0 = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t x[4] = {}, y[4] = {}, v[2] = {};
      if (l == 0) { x[0] = 0xC0004000u; y[0] = 0x40004000u; }
      if (kp == 8 && l == 2) x[0] = 0x0C00u;
      if (kp == 8 && l == 0) y[1] = 0x0C00u;
      if (kp == 16 && l == 0) { x[2] = 0x0C00u; y[2] = 0x0C00u; }
      emu::mma_ada::sp_f16_f16_k32(v, x, y, 0x44444444u, 0u);
      if (l == 0) d0 = v[0] & 0xFFFFu;
    });
    expect(d0 == (kp == 16 ? 0x0001u : 0u), "sp_f16_f16_k32 2xK=16 boundary");
  }
  for (int kp : {4, 8}) {
    uint32_t d0 = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t x[4] = {}, y[4] = {};
      float v[4] = {};
      if (l == 0) { x[0] = 0x3FC00000u; y[0] = 0x3FC00000u; }
      if (l == 1) x[0] = 0xBFC00000u;
      if (l == 2) y[0] = 0x3FC00000u;
      if (kp == 4 && l == 2) x[0] = 0x39000000u;
      if (kp == 4 && l == 0) y[1] = 0x39000000u;
      if (kp == 8 && l == 0) { x[2] = 0x39000000u; y[2] = 0x39000000u; }
      emu::mma_ada::sp_tf32_k16(v, x, y, 0x44444444u, 0u);
      if (l == 0) d0 = bits<uint32_t>(v[0]);
    });
    expect(d0 == (kp == 8 ? 0x32800000u : 0u), "sp_tf32_k16 2xK=8 boundary");
  }
  for (int kp : {16, 32}) {
    uint32_t d0 = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t x[4] = {}, y[4] = {};
      float v[4] = {};
      if (l == 0) { x[0] = 0x0000B838u; y[0] = 0x00003838u; }
      if (kp == 16 && l == 2) x[0] = 0x00000004u;
      if (kp == 16 && l == 0) y[1] = 0x00000004u;
      if (kp == 32 && l == 0) { x[2] = 0x00000004u; y[2] = 0x00000004u; }
      emu::mma_ada::sp_e4m3_k64(v, x, y, 0x44444444u);
      if (l == 0) d0 = bits<uint32_t>(v[0]);
    });
    expect(d0 == (kp == 32 ? 0x38800000u : 0u), "sp_e4m3_k64 2xK=32 boundary");
  }
  // m16n8k8 f16 single-pass boundary (kp=2 and kp=4 both drop 2^-26)
  for (int kp : {2, 4}) {
    uint32_t d0 = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t x[2] = {}, y0 = 0;
      float v[4] = {};
      if (l == 0) { x[0] = 0xBE003E00u; y0 = 0x3E003E00u; }
      if (l == (uint32_t)(kp / 2)) { x[0] = 0x0800u; y0 = 0x0800u; }
      emu::mma_ada::fp16_k8(v, x, y0);
      if (l == 0) d0 = bits<uint32_t>(v[0]);
    });
    expect(d0 == 0u, "fp16_k8 single K=8 pass drops 2^-26");
  }
  // sp_bf16 2xK=16 boundary and sp_e5m2 2xK=32 boundary verified on sm_89
  for (int kp : {8, 16}) {
    uint32_t d0 = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t x[4] = {}, y[4] = {}; float v[4] = {};
      if (l == 0) { x[0] = 0xBFC03FC0u; y[0] = 0x3FC03FC0u; }
      if (kp == 8 && l == 2) x[0] = 0x3900u;
      if (kp == 8 && l == 0) y[1] = 0x3900u;
      if (kp == 16 && l == 0) { x[2] = 0x3900u; y[2] = 0x3900u; }
      emu::mma_ada::sp_bf16_k32(v, x, y, 0x44444444u, 0u);
      if (l == 0) d0 = bits<uint32_t>(v[0]);
    });
    expect(d0 == (kp == 16 ? 0x32800000u : 0u), "sp_bf16_k32 2xK=16 boundary");
  }
  for (int kp : {16, 32}) {
    uint32_t d0 = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t x[4] = {}, y[4] = {}; float v[4] = {};
      if (l == 0) { x[0] = 0x0000BC3Cu; y[0] = 0x00003C3Cu; }
      if (kp == 16 && l == 2) x[0] = 0x0000000Cu;
      if (kp == 16 && l == 0) y[1] = 0x00000034u;
      if (kp == 32 && l == 0) { x[2] = 0x0000000Cu; y[2] = 0x00000034u; }
      emu::mma_ada::sp_e5m2_k64(v, x, y, 0x44444444u, 0u);
      if (l == 0) d0 = bits<uint32_t>(v[0]);
    });
    expect(d0 == (kp == 32 ? 0x38800000u : 0u), "sp_e5m2_k64 2xK=32 boundary");
  }
  // Reversed ordered pair {1,0} (0x44444441) gives 1*24 + 2*10 = 44.0f (0x42300000) on sm_89.
  {
    uint32_t d0 = 0;
    emu::run_grid(1, 32, 0, [&] {
      uint32_t x[4] = {}, y[4] = {}; float v[4] = {};
      if (threadIdx.x == 0) { x[0] = 0x40003C00u; y[0] = 0x4E004900u; }
      emu::mma_ada::sp_f16_k32(v, x, y, 0x44444441u, 0u);
      if (threadIdx.x == 0) d0 = bits<uint32_t>(v[0]);
    });
    expect(d0 == 0x42300000u, "sp_f16_k32 reversed pair {1,0}");
  }

  // Additional sm_89 hardware-verified boundaries (probe_layer1_ultra + probe_layer1_final).
  expect(run_f16acc_edge(emu::mma_ada::f16_acc, 0x4BFFu, 0x3C00u, 0x7BFFu) == 0x7BFFu, "f16_acc 65504+15.992");
  expect(run_f16acc_edge(emu::mma_ada::f16_acc, 0x4C00u, 0x3C00u, 0x7BFFu) == 0x7C00u, "f16_acc 65504+16.0");
  expect(run_f16acc_edge(emu::mma_ada::f16_acc, 0x1600u, 0x3C00u, 0x3C00u) == 0x3C02u, "f16_acc 1+3*2^-11 tie up");
  expect(run_f16acc_edge(emu::mma_ada::f16_acc, 0x0C00u, 0x0800u, 0x0000u) == 0x0000u, "f16_acc 0+2^-25 tie even");
  expect(run_f16acc_edge(emu::mma_ada::f16_acc, 0x0C00u, 0x0800u, 0x0001u) == 0x0002u, "f16_acc 2^-24+2^-25 tie even");
  for (int kp : {2, 4}) {
    uint32_t db = 0, dh = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t x[2] = {}, y0 = 0; float v[4] = {};
      if (l == 0) { x[0] = 0xBFC03FC0u; y0 = 0x3FC03FC0u; }
      if (l == static_cast<uint32_t>(kp / 2)) { x[0] = 0x3900u; y0 = 0x3900u; }
      emu::mma_ada::bf16_k8(v, x, y0);
      if (l == 0) db = bits<uint32_t>(v[0]);
      uint32_t xh[2] = {}, yh = 0, vh[2] = {};
      if (l == 0) { xh[0] = 0xC0004000u; yh = 0x40004000u; }
      if (l == static_cast<uint32_t>(kp / 2)) { xh[0] = 0x0C00u; yh = 0x0C00u; }
      emu::mma_ada::fp16_f16_k8(vh, xh, yh);
      if (l == 0) dh = vh[0] & 0xFFFFu;
    });
    expect(db == 0u, "bf16_k8 single K=8 pass drops 2^-26");
    expect(dh == 0u, "fp16_f16_k8 single K=8 pass drops 2^-25");
  }
  {
    uint32_t d0 = 0;
    emu::run_grid(1, 32, 0, [&] {
      uint32_t x[4] = {}, y[4] = {}, v[2] = {};
      if (threadIdx.x == 0) { x[0] = 0x7BFFu; x[2] = 0xFBFFu; y[0] = 0x3C00u; y[2] = 0x3C00u; v[0] = 0x7BFFu; }
      emu::mma_ada::sp_f16_f16_k32(v, x, y, 0x44444444u, 0u);
      if (threadIdx.x == 0) d0 = v[0] & 0xFFFFu;
    });
    expect(d0 == 0x7C00u, "sp_f16_f16_k32 pass0 +Inf persists");
  }
  auto run_sp_e4e5_edge = [](uint32_t a0, uint32_t b0, uint32_t c0) {
    uint32_t d0 = 0;
    emu::run_grid(1, 32, 0, [&] {
      uint32_t x[4] = {}, y[4] = {}; float v[4] = {};
      if (threadIdx.x == 0) { x[0] = a0; y[0] = b0; v[0] = bits<float>(c0); }
      emu::mma_ada::sp_e4m3_e5m2_k64(v, x, y, 0x44444444u, 0u);
      if (threadIdx.x == 0) d0 = bits<uint32_t>(v[0]);
    });
    return d0;
  };
  expect(run_sp_e4e5_edge(0x7Eu, 0x7Bu, 0x7F7FFFFFu) == 0x7F7FFC00u, "sp_e4m3_e5m2 fltmax_ovf");
  expect(run_sp_e4e5_edge(0x00u, 0x7Cu, 0u) == emu::kNan, "sp_e4m3_e5m2 b5 0*Inf");
  expect(run_sp_e4e5_edge(0x38u, 0x7Du, 0u) == emu::kNan, "sp_e4m3_e5m2 b5 sNaN");
  for (int kp : {16, 32}) {
    uint32_t d45 = 0, d54 = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t x[4] = {}, y[4] = {}; float v[4] = {};
      if (l == 0) { x[0] = 0x0000B838u; y[0] = 0x00003C3Cu; }
      if (kp == 16 && l == 2) x[0] = 0x00000004u;
      if (kp == 16 && l == 0) y[1] = 0x00000020u;
      if (kp == 32 && l == 0) { x[2] = 0x00000004u; y[2] = 0x00000020u; }
      emu::mma_ada::sp_e4m3_e5m2_k64(v, x, y, 0x44444444u, 0u);
      if (l == 0) d45 = bits<uint32_t>(v[0]);
      uint32_t x2[4] = {}, y2[4] = {}; float v2[4] = {};
      if (l == 0) { x2[0] = 0x0000BC3Cu; y2[0] = 0x00003838u; }
      if (kp == 16 && l == 2) x2[0] = 0x00000020u;
      if (kp == 16 && l == 0) y2[1] = 0x00000004u;
      if (kp == 32 && l == 0) { x2[2] = 0x00000020u; y2[2] = 0x00000004u; }
      emu::mma_ada::sp_e5m2_e4m3_k64(v2, x2, y2, 0x44444444u, 0u);
      if (l == 0) d54 = bits<uint32_t>(v2[0]);
    });
    expect(d45 == (kp == 32 ? 0x38800000u : 0u), "sp_e4m3_e5m2_k64 2xK=32 boundary");
    expect(d54 == (kp == 32 ? 0x38800000u : 0u), "sp_e5m2_e4m3_k64 2xK=32 boundary");
  }
  // New sm_89 native single-pass boundaries (probe_layer1_complete: QMMA.16816, HMMA.1684.TF32, HMMA.SP.16816.F16).
  for (int kp : {8, 12}) {
    uint32_t d0 = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a[2] = {l == 0 ? 0x0000B838u : (l == static_cast<uint32_t>(kp / 4) ? 0x04u : 0u), 0u};
      uint32_t b0 = l == 0 ? 0x00003838u : (l == static_cast<uint32_t>(kp / 4) ? 0x04u : 0u);
      float v[4] = {};
      emu::mma_ada::e4m3_k16(v, a, b0);
      if (l == 0) d0 = bits<uint32_t>(v[0]);
    });
    expect(d0 == 0u, "e4m3_k16 single K=16 pass");
  }
  // QMMA.16816.F16 kFrac=13 vs 14 verified on sm_89 (drops 2^-14, keeps 2^-13).
  {
    uint32_t da = 0, db = 0, dc = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a[2] = {l == 0 ? 0x00008404u : 0u, 0u}, b0 = l == 0 ? 0x00000418u : 0u, v[2] = {l == 0 ? 0x3C01u : 0u, 0u};
      emu::mma_ada::e4m3_f16_k16(v, a, b0);
      if (l == 0) da = v[0] & 0xFFFFu;
      uint32_t a2[2] = {l < 4 ? 0x04040404u : 0u, 0u}, b2 = l < 4 ? 0x04040404u : 0u, v2[2] = {l == 0 ? 0x3C00u : 0u, 0u};
      emu::mma_ada::e4m3_f16_k16(v2, a2, b2);
      if (l == 0) db = v2[0] & 0xFFFFu;
      uint32_t a3[2] = {l < 4 ? 0x08080808u : 0u, 0u}, b3 = l < 4 ? 0x04040404u : 0u, v3[2] = {l == 0 ? 0x3C00u : 0u, 0u};
      emu::mma_ada::e4m3_f16_k16(v3, a3, b3);
      if (l == 0) dc = v3[0] & 0xFFFFu;
    });
    expect(da == 0x3C02u && db == 0x3C00u && dc == 0x3C02u, "e4m3_f16_k16 kFrac=13 boundary");
  }
  // Exhaustive narrow-mantissa kFrac +/- 1, no-FP32-double-rounding, negative tie-break, pass FP16 rounding,
  // subnormal-C emin=-14, and 14-bit FP8 RTZ checks (probe_narrow_kfrac.cu, 4x sanitized on sm_89).
  {
    const uint32_t h_m23_a = (0x9000u << 16) | 0x1600u, h_m23_b = (0x0C00u << 16) | 0x3C00u;
    const uint32_t h_m24_a = (0x8C00u << 16) | 0x1600u, h_m24_b = (0x0C00u << 16) | 0x3C00u;
    const uint32_t h_m25_a = (0x8C00u << 16) | 0x1600u, h_m25_b = (0x0800u << 16) | 0x3C00u;
    const uint32_t h_n24_a = (0x0C00u << 16) | 0x9600u, h_n24_b = (0x0C00u << 16) | 0x3C00u;
    const uint32_t h_n25_a = (0x0800u << 16) | 0x9600u, h_n25_b = (0x0C00u << 16) | 0x3C00u;
    const uint32_t h_s38_a = (0x8001u << 16) | 0x0400u, h_s38_b = (0x0400u << 16) | 0x1000u;
    const uint32_t h_s39_a = (0x8001u << 16) | 0x0400u, h_s39_b = (0x0200u << 16) | 0x1000u;
    const uint32_t h_ns38_a = (0x0001u << 16) | 0x8400u, h_ns38_b = (0x0400u << 16) | 0x1000u;
    const uint32_t h_ns39_a = (0x0001u << 16) | 0x8400u, h_ns39_b = (0x0200u << 16) | 0x1000u;
    auto check_h16_set = [&](const char* tag, auto run1) {
      expect(run1(0x3C00u, h_m23_a, h_m23_b, 0u, 0u) == 0x3C01u, std::string(tag) + " m23");
      expect(run1(0x3C00u, h_m24_a, h_m24_b, 0u, 0u) == 0x3C01u, std::string(tag) + " m24 no-drnd");
      expect(run1(0x3C00u, h_m25_a, h_m25_b, 0u, 0u) == 0x3C02u, std::string(tag) + " m25 drop");
      expect(run1(0xBC00u, h_n24_a, h_n24_b, 0u, 0u) == 0xBC01u, std::string(tag) + " neg m24");
      expect(run1(0x0001u, h_s39_a, h_s39_b, 0u, 0u) == 0x0002u, std::string(tag) + " subnormal C emin=-14");
    };
    auto r_f16a = [&](uint32_t c0, uint32_t a0, uint32_t b0, uint32_t a2, uint32_t b1) {
      return run_f16acc_edge(emu::mma_ada::f16_acc, a0, b0, c0, a2, b1);
    };
    auto r_sph32 = [](uint32_t c0, uint32_t a0, uint32_t b0, uint32_t a2, uint32_t b2) {
      uint32_t d = 0;
      emu::run_grid(1, 32, 0, [&] {
        uint32_t a[4] = {}, b[4] = {}, v[2] = {};
        if (threadIdx.x == 0) { a[0] = a0; a[2] = a2; b[0] = b0; b[2] = b2; v[0] = c0; }
        emu::mma_ada::sp_f16_f16_k32(v, a, b, 0x44444444u, 0u);
        if (threadIdx.x == 0) d = v[0] & 0xFFFFu;
      });
      return d;
    };
    auto r_sph16 = [](uint32_t c0, uint32_t a0, uint32_t b0, uint32_t, uint32_t) {
      uint32_t d = 0;
      emu::run_grid(1, 32, 0, [&] {
        uint32_t a[2] = {}, b[2] = {}, v[2] = {};
        if (threadIdx.x == 0) { a[0] = a0; b[0] = b0; v[0] = c0; }
        emu::mma_ada::sp_f16_f16_k16(v, a, b, 0x44444444u, 0u);
        if (threadIdx.x == 0) d = v[0] & 0xFFFFu;
      });
      return d;
    };
    auto r_k8h = [](uint32_t c0, uint32_t a0, uint32_t b0, uint32_t, uint32_t) {
      uint32_t d = 0;
      emu::run_grid(1, 32, 0, [&] {
        uint32_t a[2] = {}, b = 0, v[2] = {};
        if (threadIdx.x == 0) { a[0] = a0; b = b0; v[0] = c0; }
        emu::mma_ada::fp16_f16_k8(v, a, b);
        if (threadIdx.x == 0) d = v[0] & 0xFFFFu;
      });
      return d;
    };
    check_h16_set("f16_acc", r_f16a);
    expect(r_f16a(0xBC00u, h_n25_a, h_n25_b, 0u, 0u) == 0xBC02u, "f16_acc neg m25 drop");
    expect(r_f16a(0x3C00u, 0x1000u, 0x3C00u, 0x1000u, 0x3C00u) == 0x3C00u, "f16_acc pass0 rounds FP16 (add)");
    expect(r_f16a(0x3C00u, 0x1600u, 0x3C00u, 0x9000u, 0x3C00u) == 0x3C02u, "f16_acc pass0 rounds FP16 (sub)");
    expect(r_f16a(0x0001u, h_s38_a, h_s38_b, 0u, 0u) == 0x0001u, "f16_acc subnormal C keeps 2^-38");
    expect(r_f16a(0x8001u, h_ns38_a, h_ns38_b, 0u, 0u) == 0x8001u, "f16_acc neg subnormal C keeps 2^-38");
    expect(r_f16a(0x8001u, h_ns39_a, h_ns39_b, 0u, 0u) == 0x8002u, "f16_acc neg subnormal C drops 2^-39");
    expect(r_f16a(0xFBFFu, 0xCBFFu, 0x3C00u, 0u, 0u) == 0xFBFFu, "f16_acc -65504-15.992");
    expect(r_f16a(0xFBFFu, 0xCC00u, 0x3C00u, 0u, 0u) == 0xFC00u, "f16_acc -65504-16.0");
    check_h16_set("sp_f16_f16_k32", r_sph32);
    expect(r_sph32(0x3C00u, 0x1000u, 0x3C00u, 0x1000u, 0x3C00u) == 0x3C00u, "sp_f16_f16_k32 pass0 rounds FP16");
    check_h16_set("sp_f16_f16_k16", r_sph16);
    check_h16_set("fp16_f16_k8", r_k8h);

    struct Fp8HCase { const char* name; uint32_t a12, b12, a13, b13, a14, b14, na13, na14, p0a, p0b; };
    static const Fp8HCase kFp8H[4] = {
        {"e4m3", 0x8806u, 0x0820u, 0x8806u, 0x0420u, 0x8406u, 0x0420u, 0x0886u, 0x0486u, 0x04u, 0x18u},
        {"e5m2", 0xA412u, 0x2440u, 0xA412u, 0x2040u, 0xA012u, 0x2040u, 0x2492u, 0x2092u, 0x10u, 0x3Cu},
        {"e4e5", 0x8806u, 0x2430u, 0x8406u, 0x2430u, 0x8406u, 0x2030u, 0x0486u, 0x0486u, 0x04u, 0x2Cu},
        {"e5e4", 0x2430u, 0x8806u, 0x2430u, 0x8406u, 0x2030u, 0x8406u, 0xA4B0u, 0xA0B0u, 0x10u, 0x38u},
    };
    auto check_fp8h = [&](const Fp8HCase& t, bool is_k32, auto fn) {
      expect(fn(0x3C00u, t.a12, t.b12, 0u, 0u) == 0x3C01u, std::string(t.name) + (is_k32 ? "_k32" : "_k16") + " f16 m12");
      expect(fn(0x3C00u, t.a13, t.b13, 0u, 0u) == 0x3C01u, std::string(t.name) + (is_k32 ? "_k32" : "_k16") + " f16 m13");
      expect(fn(0x3C00u, t.a14, t.b14, 0u, 0u) == 0x3C02u, std::string(t.name) + (is_k32 ? "_k32" : "_k16") + " f16 m14 drop");
      expect(fn(0xBC00u, t.na13, t.b13, 0u, 0u) == 0xBC01u, std::string(t.name) + (is_k32 ? "_k32" : "_k16") + " f16 neg m13");
      expect(fn(0xBC00u, t.na14, t.b14, 0u, 0u) == 0xBC02u, std::string(t.name) + (is_k32 ? "_k32" : "_k16") + " f16 neg m14 drop");
      if (is_k32) expect(fn(0x3C00u, t.p0a, t.p0b, t.p0a, t.p0b) == 0x3C00u, std::string(t.name) + "_k32 f16 pass0 rounds");
    };
    auto wrap_k16h = [](auto fn) {
      return [fn](uint32_t c0, uint32_t a0, uint32_t b0, uint32_t, uint32_t) {
        uint32_t d = 0;
        emu::run_grid(1, 32, 0, [&] {
          uint32_t a[2] = {}, b = 0, v[2] = {};
          if (threadIdx.x == 0) { a[0] = a0; b = b0; v[0] = c0; }
          fn(v, a, b);
          if (threadIdx.x == 0) d = v[0] & 0xFFFFu;
        });
        return d;
      };
    };
    check_fp8h(kFp8H[0], true, [&](uint32_t c, uint32_t a0, uint32_t b0, uint32_t a2, uint32_t b1) { return run_f16acc_edge(emu::mma_ada::e4m3_f16, a0, b0, c, a2, b1); });
    check_fp8h(kFp8H[1], true, [&](uint32_t c, uint32_t a0, uint32_t b0, uint32_t a2, uint32_t b1) { return run_f16acc_edge(emu::mma_ada::e5m2_f16, a0, b0, c, a2, b1); });
    check_fp8h(kFp8H[2], true, [&](uint32_t c, uint32_t a0, uint32_t b0, uint32_t a2, uint32_t b1) { return run_f16acc_edge(emu::mma_ada::e4m3_e5m2_f16, a0, b0, c, a2, b1); });
    check_fp8h(kFp8H[3], true, [&](uint32_t c, uint32_t a0, uint32_t b0, uint32_t a2, uint32_t b1) { return run_f16acc_edge(emu::mma_ada::e5m2_e4m3_f16, a0, b0, c, a2, b1); });
    check_fp8h(kFp8H[0], false, wrap_k16h(emu::mma_ada::e4m3_f16_k16));
    check_fp8h(kFp8H[1], false, wrap_k16h(emu::mma_ada::e5m2_f16_k16));
    check_fp8h(kFp8H[2], false, wrap_k16h(emu::mma_ada::e4m3_e5m2_f16_k16));
    check_fp8h(kFp8H[3], false, wrap_k16h(emu::mma_ada::e5m2_e4m3_f16_k16));
    // e5m2_f16 (k32 & k16) subnormal-C emin=-14 and tie-even + e4m3_f16_k16 +/-65504+/-16
    expect(run_f16acc_edge(emu::mma_ada::e5m2_f16, 0x8101u, 0x1018u, 0x0001u) == 0x0001u, "e5m2_f16 subnormal C keeps 2^-27");
    expect(run_f16acc_edge(emu::mma_ada::e5m2_f16, 0x8101u, 0x0C18u, 0x0001u) == 0x0002u, "e5m2_f16 subnormal C drops 2^-28");
    expect(run_f16acc_edge(emu::mma_ada::e5m2_f16, 0x01u, 0x18u, 0x0000u) == 0x0000u, "e5m2_f16 0+2^-25 tie-even");
    expect(run_f16acc_edge(emu::mma_ada::e5m2_f16, 0x01u, 0x18u, 0x0001u) == 0x0002u, "e5m2_f16 2^-24+2^-25 tie-even");
    auto w_e5k16 = wrap_k16h(emu::mma_ada::e5m2_f16_k16), w_e4k16 = wrap_k16h(emu::mma_ada::e4m3_f16_k16);
    expect(w_e5k16(0x0001u, 0x8101u, 0x1018u, 0u, 0u) == 0x0001u, "e5m2_f16_k16 subnormal C keeps 2^-27");
    expect(w_e5k16(0x0001u, 0x8101u, 0x0C18u, 0u, 0u) == 0x0002u, "e5m2_f16_k16 subnormal C drops 2^-28");
    expect(w_e5k16(0x0000u, 0x01u, 0x18u, 0u, 0u) == 0x0000u, "e5m2_f16_k16 0+2^-25 tie-even");
    expect(w_e5k16(0x0001u, 0x01u, 0x18u, 0u, 0u) == 0x0002u, "e5m2_f16_k16 2^-24+2^-25 tie-even");
    expect(w_e4k16(0x7BFFu, 0x58u, 0x38u, 0u, 0u) == 0x7C00u, "e4m3_f16_k16 65504+16");
    expect(w_e4k16(0xFBFFu, 0xD8u, 0x38u, 0u, 0u) == 0xFC00u, "e4m3_f16_k16 -65504-16");

    // ALL 12 FP8 .f32-acc kFrac=12/13/14 + 14-bit RTZ output checks
    auto check_fp8f = [&](const char* tag, auto run, uint32_t a13, uint32_t b13, uint32_t ak, uint32_t bk) {
      expect(run(a13, b13, 0x3F800000u) == 0x3F800400u, std::string(tag) + " kFrac>=13");
      expect(run(ak, bk, 0x3F800000u) == 0x3F800400u, std::string(tag) + " kFrac==13 drops -2^-14");
    };
    auto w_k16f = [](auto fn) {
      return [fn](uint32_t a0, uint32_t b0, uint32_t c0) {
        uint32_t d = 0;
        emu::run_grid(1, 32, 0, [&] {
          uint32_t a[2] = {}, b = 0; float v[4] = {};
          if (threadIdx.x == 0) { a[0] = a0; b = b0; v[0] = bits<float>(c0); }
          fn(v, a, b);
          if (threadIdx.x == 0) d = bits<uint32_t>(v[0]);
        });
        return d;
      };
    };
    auto w_sp64 = [](auto fn) {
      return [fn](uint32_t a0, uint32_t b0, uint32_t c0) {
        uint32_t d = 0;
        emu::run_grid(1, 32, 0, [&] {
          uint32_t a[4] = {}, b[4] = {}; float v[4] = {};
          if (threadIdx.x == 0) { a[0] = a0; b[0] = b0; v[0] = bits<float>(c0); }
          fn(v, a, b, 0x44444444u, 0u);
          if (threadIdx.x == 0) d = bits<uint32_t>(v[0]);
        });
        return d;
      };
    };
    auto r_e4f = [&](uint32_t a, uint32_t b, uint32_t c) { return run_fp8_edge(emu::mma_ada::e4m3, a, b, c); };
    auto r_e5f = [&](uint32_t a, uint32_t b, uint32_t c) { return run_fp8_edge(emu::mma_ada::e5m2, a, b, c); };
    auto r_45f = [&](uint32_t a, uint32_t b, uint32_t c) { return run_fp8_edge(emu::mma_ada::e4m3_e5m2, a, b, c); };
    auto r_54f = [&](uint32_t a, uint32_t b, uint32_t c) { return run_fp8_edge(emu::mma_ada::e5m2_e4m3, a, b, c); };
    check_fp8f("e4m3_k32", r_e4f, 0x08u, 0x04u, 0x8408u, 0x0404u);
    expect(r_e4f(0x040408u, 0x040808u, 0x3F800000u) == 0x3F800C00u, "e4m3_k32 out14");
    check_fp8f("e5m2_k32", r_e5f, 0x20u, 0x24u, 0xA020u, 0x2024u);
    check_fp8f("e4e5_k32", r_45f, 0x04u, 0x24u, 0x8404u, 0x2024u);
    check_fp8f("e5e4_k32", r_54f, 0x24u, 0x04u, 0xA024u, 0x0404u);
    check_fp8f("e4m3_k16", w_k16f(emu::mma_ada::e4m3_k16), 0x08u, 0x04u, 0x8408u, 0x0404u);
    expect(w_k16f(emu::mma_ada::e4m3_k16)(0x040408u, 0x040808u, 0x3F800000u) == 0x3F800C00u, "e4m3_k16 out14");
    check_fp8f("e5m2_k16", w_k16f(emu::mma_ada::e5m2_k16), 0x20u, 0x24u, 0xA020u, 0x2024u);
    check_fp8f("e4e5_k16", w_k16f(emu::mma_ada::e4m3_e5m2_k16), 0x04u, 0x24u, 0x8404u, 0x2024u);
    check_fp8f("e5e4_k16", w_k16f(emu::mma_ada::e5m2_e4m3_k16), 0x24u, 0x04u, 0xA024u, 0x0404u);
    check_fp8f("sp_e4m3_k64", w_sp64(emu::mma_ada::sp_e4m3_k64), 0x08u, 0x04u, 0x8408u, 0x0404u);
    check_fp8f("sp_e5m2_k64", w_sp64(emu::mma_ada::sp_e5m2_k64), 0x20u, 0x24u, 0xA020u, 0x2024u);
    check_fp8f("sp_e4e5_k64", w_sp64(emu::mma_ada::sp_e4m3_e5m2_k64), 0x04u, 0x24u, 0x8404u, 0x2024u);
    check_fp8f("sp_e5e4_k64", w_sp64(emu::mma_ada::sp_e5m2_e4m3_k64), 0x24u, 0x04u, 0xA024u, 0x0404u);

    // ALL 9 remaining f32-acc FP16/BF16/TF32 single-pair kFrac=23/24/25 checks (1+2^-23-{2^-24,2^-25})
    const uint32_t fa24 = (0x8C00u << 16) | 0x1000u, fb24 = (0x0C00u << 16) | 0x0C00u;
    const uint32_t fa25 = (0x8C00u << 16) | 0x1000u, fb25 = (0x0800u << 16) | 0x0C00u;
    const uint32_t ba24 = (0xB980u << 16) | 0x3A00u, bb24 = (0x3980u << 16) | 0x3980u;
    const uint32_t ba25 = (0xB980u << 16) | 0x3A00u, bb25 = (0x3900u << 16) | 0x3980u;
    auto w_sp32f = [](auto fn) {
      return [fn](uint32_t a0, uint32_t b0) {
        uint32_t d = 0;
        emu::run_grid(1, 32, 0, [&] {
          uint32_t a[4] = {}, b[4] = {}; float v[4] = {};
          if (threadIdx.x == 0) { a[0] = a0; b[0] = b0; v[0] = 1.0f; }
          fn(v, a, b, 0x44444444u, 0u);
          if (threadIdx.x == 0) d = bits<uint32_t>(v[0]);
        });
        return d;
      };
    };
    auto w_sp16f = [](auto fn) {
      return [fn](uint32_t a0, uint32_t b0) {
        uint32_t d = 0;
        emu::run_grid(1, 32, 0, [&] {
          uint32_t a[2] = {}, b[2] = {}; float v[4] = {};
          if (threadIdx.x == 0) { a[0] = a0; b[0] = b0; v[0] = 1.0f; }
          fn(v, a, b, 0x44444444u, 0u);
          if (threadIdx.x == 0) d = bits<uint32_t>(v[0]);
        });
        return d;
      };
    };
    auto w_k8f = [](auto fn) {
      return [fn](uint32_t a0, uint32_t b0) {
        uint32_t d = 0;
        emu::run_grid(1, 32, 0, [&] {
          uint32_t a[2] = {}, b = 0; float v[4] = {};
          if (threadIdx.x == 0) { a[0] = a0; b = b0; v[0] = 1.0f; }
          fn(v, a, b);
          if (threadIdx.x == 0) d = bits<uint32_t>(v[0]);
        });
        return d;
      };
    };
    auto r_spt16 = [](uint32_t b_l1) {
      uint32_t d = 0;
      emu::run_grid(1, 32, 0, [&] {
        const uint32_t l = threadIdx.x;
        uint32_t a[4] = {l == 0 ? 0x3A000000u : (l == 1 ? 0xB9800000u : 0u), 0u, 0u, 0u};
        uint32_t b[4] = {l == 0 ? 0x39800000u : (l == 2 ? b_l1 : 0u), 0u, 0u, 0u};
        float v[4] = {}; if (l == 0) v[0] = 1.0f;
        emu::mma_ada::sp_tf32_k16(v, a, b, 0x44444444u, 0u);
        if (l == 0) d = bits<uint32_t>(v[0]);
      });
      return d;
    };
    auto r_spt8 = [](uint32_t b_l1) {
      uint32_t d = 0;
      emu::run_grid(1, 32, 0, [&] {
        const uint32_t l = threadIdx.x;
        uint32_t a[2] = {l == 0 ? 0x3A000000u : (l == 1 ? 0xB9800000u : 0u), 0u};
        uint32_t b[2] = {l == 0 ? 0x39800000u : (l == 2 ? b_l1 : 0u), 0u};
        float v[4] = {}; if (l == 0) v[0] = 1.0f;
        emu::mma_ada::sp_tf32_k8(v, a, b, 0x44444444u, 0u);
        if (l == 0) d = bits<uint32_t>(v[0]);
      });
      return d;
    };
    auto r_t4 = [](uint32_t b_l1) {
      uint32_t d = 0;
      emu::run_grid(1, 32, 0, [&] {
        const uint32_t l = threadIdx.x;
        uint32_t a[2] = {l == 0 ? 0x3A000000u : (l == 1 ? 0xB9800000u : 0u), 0u};
        uint32_t b = l == 0 ? 0x39800000u : (l == 1 ? b_l1 : 0u);
        float v[4] = {}; if (l == 0) v[0] = 1.0f;
        emu::mma_ada::tf32_k4(v, a, b);
        if (l == 0) d = bits<uint32_t>(v[0]);
      });
      return d;
    };
    expect(w_sp32f(emu::mma_ada::sp_f16_k32)(fa24, fb24) == 0x3F800000u && w_sp32f(emu::mma_ada::sp_f16_k32)(fa25, fb25) == 0x3F800001u, "sp_f16_k32 kFrac==24");
    expect(w_sp32f(emu::mma_ada::sp_bf16_k32)(ba24, bb24) == 0x3F800000u && w_sp32f(emu::mma_ada::sp_bf16_k32)(ba25, bb25) == 0x3F800001u, "sp_bf16_k32 kFrac==24");
    expect(w_sp16f(emu::mma_ada::sp_f16_k16)(fa24, fb24) == 0x3F800000u && w_sp16f(emu::mma_ada::sp_f16_k16)(fa25, fb25) == 0x3F800001u, "sp_f16_k16 kFrac==24");
    expect(w_sp16f(emu::mma_ada::sp_bf16_k16)(ba24, bb24) == 0x3F800000u && w_sp16f(emu::mma_ada::sp_bf16_k16)(ba25, bb25) == 0x3F800001u, "sp_bf16_k16 kFrac==24");
    expect(w_k8f(emu::mma_ada::fp16_k8)(fa24, fb24) == 0x3F800000u && w_k8f(emu::mma_ada::fp16_k8)(fa25, fb25) == 0x3F800001u, "fp16_k8 kFrac==24");
    expect(w_k8f(emu::mma_ada::bf16_k8)(ba24, bb24) == 0x3F800000u && w_k8f(emu::mma_ada::bf16_k8)(ba25, bb25) == 0x3F800001u, "bf16_k8 kFrac==24");
    expect(r_spt16(0x39800000u) == 0x3F800000u && r_spt16(0x39000000u) == 0x3F800001u, "sp_tf32_k16 kFrac==24");
    expect(r_spt8(0x39800000u) == 0x3F800000u && r_spt8(0x39000000u) == 0x3F800001u, "sp_tf32_k8 kFrac==24");
    expect(r_t4(0x39800000u) == 0x3F800000u && r_t4(0x39000000u) == 0x3F800001u, "tf32_k4 kFrac==24");
  }
  for (int kp : {2, 3}) {
    uint32_t d0 = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a[2] = {l == 0 ? 0x3FC00000u : (l == 1 ? 0xBFC00000u : (l == static_cast<uint32_t>(kp) ? 0x39000000u : 0u)), 0u};
      uint32_t b0 = l == 0 ? 0x3FC00000u : (l == 1 ? 0x3FC00000u : (l == static_cast<uint32_t>(kp) ? 0x39000000u : 0u));
      float v[4] = {};
      emu::mma_ada::tf32_k4(v, a, b0);
      if (l == 0) d0 = bits<uint32_t>(v[0]);
    });
    expect(d0 == 0u, "tf32_k4 single K=4 pass");
  }
  for (int kp : {4, 8}) {
    uint32_t d0 = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a[2] = {l == 0 ? 0xC0004000u : (l == static_cast<uint32_t>(kp / 4) ? 0x0C00u : 0u), 0u};
      uint32_t b[2] = {l == 0 ? 0x40004000u : (l == static_cast<uint32_t>(kp / 4) ? 0x0C00u : 0u), 0u};
      uint32_t v[2] = {};
      emu::mma_ada::sp_f16_f16_k16(v, a, b, 0x44444444u, 0u);
      if (l == 0) d0 = v[0] & 0xFFFFu;
    });
    expect(d0 == 0u, "sp_f16_f16_k16 single K=16 pass");
  }
  // High-row/col NaN & Inf checks (l=31, r=3 -> row 15, col 7).
  {
    uint32_t dh = 0, ds = 0, dt = 0;
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a[2] = {}, b[2] = {}, c[2] = {};
      if (l == 31) { a[1] = 0x7C00u; b[1] = 0u; }
      emu::mma_ada::sp_f16_f16_k16(c, a, b, 0x44444444u, 0u);
      if (l == 31) dh = c[1] >> 16;
      uint32_t ae[2] = {}, be = 0; float ce[4] = {};
      if (l == 31) { ae[1] = 0x7Du; be = 0x38u; }
      emu::mma_ada::e5m2_e4m3_k16(ce, ae, be);
      if (l == 31) ds = bits<uint32_t>(ce[3]);
      uint32_t at[2] = {}, bt = 0; float ct[4] = {};
      if (l == 31) { at[1] = 0x7F800000u; bt = 0x3F800000u; ct[3] = bits<float>(0xFF800000u); }
      emu::mma_ada::tf32_k4(ct, at, bt);
      if (l == 31) dt = bits<uint32_t>(ct[3]);
    });
    expect(dh == 0x7FFFu && ds == emu::kNan && dt == emu::kNan, "high-row (15,7) Inf*0/sNaN/Inf-Inf edges");
  }
}

void chains_device(const char* path) {
  File f{std::ifstream(path)};
  if (!f.in) emu::stop("cannot open sm89_layer1_chains.txt");
  size_t sections = 0, total_diff = 0;
  for (std::string head; std::getline(f.in, head);) {
    const size_t sp = head.find(' ');
    if (sp == std::string::npos) emu::stop("sm89_layer1_chains.txt: bad header");
    const std::string tag = head.substr(0, sp);
    const size_t steps = (size_t)std::stoul(head.substr(sp + 1));
    const bool is_k8 = tag.rfind("d_m16n8k8_", 0) == 0;
    const bool f16acc = tag == "d_m16n8k8_f16_f16" || tag.rfind("sp_f16_f16_", 0) == 0;
    const size_t nc = f16acc ? 64 : 128;
    const auto a = f.u32s("a", steps * (is_k8 ? 64 : 128));
    const auto b = f.u32s("b", steps * (is_k8 ? 32 : 128));
    const auto e = is_k8 ? std::vector<uint32_t>{} : f.u32s("e", steps * 32);
    const auto c = f.u32s("c", nc), want = f.u32s("d", nc);
    const uint32_t psel = (tag.size() >= 3 && tag[tag.size() - 2] == 'p') ? static_cast<uint32_t>(tag.back() - '0') : 0u;
    std::vector<uint32_t> acc = c, nxt(nc);
    for (size_t s = 0; s < steps; s++) {
      emu::run_grid(1, 32, 0, [&] {
        const uint32_t l = threadIdx.x;
        if (is_k8) {
          uint32_t x[2] = {a[s * 64 + l * 2], a[s * 64 + l * 2 + 1]};
          const uint32_t y0 = b[s * 32 + l];
          if (f16acc) {
            uint32_t v[2] = {acc[l * 2], acc[l * 2 + 1]};
            emu::mma_ada::fp16_f16_k8(v, x, y0);
            nxt[l * 2] = v[0]; nxt[l * 2 + 1] = v[1];
          } else {
            float v[4];
            for (int r = 0; r < 4; r++) v[r] = bits<float>(acc[l * 4 + r]);
            if (tag == "d_m16n8k8_f16_f32") emu::mma_ada::fp16_k8(v, x, y0);
            else if (tag == "d_m16n8k8_bf16_f32") emu::mma_ada::bf16_k8(v, x, y0);
            else emu::stop("unknown k8 chain tag");
            for (int r = 0; r < 4; r++) nxt[l * 4 + r] = bits<uint32_t>(v[r]);
          }
        } else if (f16acc) {
          uint32_t x[4], y[4], v[2];
          memcpy(x, &a[s * 128 + l * 4], 16); memcpy(y, &b[s * 128 + l * 4], 16); memcpy(v, &acc[l * 2], 8);
          emu::mma_ada::sp_f16_f16_k32(v, x, y, e[s * 32 + l], psel);
          memcpy(&nxt[l * 2], v, 8);
        } else {
          uint32_t x[4], y[4]; float v[4];
          memcpy(x, &a[s * 128 + l * 4], 16); memcpy(y, &b[s * 128 + l * 4], 16);
          for (int r = 0; r < 4; r++) v[r] = bits<float>(acc[l * 4 + r]);
          const uint32_t meta = e[s * 32 + l];
          if (tag.rfind("sp_f16_k32_", 0) == 0) emu::mma_ada::sp_f16_k32(v, x, y, meta, psel);
          else if (tag.rfind("sp_bf16_k32_", 0) == 0) emu::mma_ada::sp_bf16_k32(v, x, y, meta, psel);
          else if (tag.rfind("sp_tf32_k16_", 0) == 0) emu::mma_ada::sp_tf32_k16(v, x, y, meta, psel);
          else if (tag == "sp_e4m3_k64") emu::mma_ada::sp_e4m3_k64(v, x, y, meta);
          else if (tag == "sp_e5m2_k64") emu::mma_ada::sp_e5m2_k64(v, x, y, meta);
          else if (tag == "sp_e4m3_e5m2_k64") emu::mma_ada::sp_e4m3_e5m2_k64(v, x, y, meta);
          else if (tag == "sp_e5m2_e4m3_k64") emu::mma_ada::sp_e5m2_e4m3_k64(v, x, y, meta);
          else emu::stop("unknown sparse chain tag");
          for (int r = 0; r < 4; r++) nxt[l * 4 + r] = bits<uint32_t>(v[r]);
        }
      });
      acc.swap(nxt);
    }
    size_t d = 0;
    for (size_t i = 0; i < nc; i++) d += (acc[i] != want[i]);
    total_diff += d;
    ++sections;
  }
  printf("layer1_chains %zu sections, %zu total diff\n", sections, total_diff);
  expect(sections == 60 && total_diff == 0, "layer1_chains mismatch vs sm_89");
}

void layer1_device(const char* path) {
  File f{std::ifstream(path)};
  if (!f.in) emu::stop("cannot open sm89_layer1.txt");
  size_t sections = 0, total_diff = 0;
  for (std::string tag; std::getline(f.in, tag);) {
    if (tag.rfind("d_m16n8k8_", 0) == 0) {
      const bool f16acc = tag == "d_m16n8k8_f16_f16";
      const size_t nc = f16acc ? 64 : 128;
      const auto a = f.u32s("a", 64), b = f.u32s("b", 32), c = f.u32s("c", nc), want = f.u32s("d", nc);
      std::vector<uint32_t> got(nc);
      emu::run_grid(1, 32, 0, [&] {
        const uint32_t l = threadIdx.x;
        uint32_t x[2] = {a[l * 2], a[l * 2 + 1]};
        if (f16acc) {
          uint32_t v[2] = {c[l * 2], c[l * 2 + 1]};
          emu::mma_ada::fp16_f16_k8(v, x, b[l]);
          got[l * 2] = v[0]; got[l * 2 + 1] = v[1];
        } else {
          float v[4];
          for (int r = 0; r < 4; r++) v[r] = bits<float>(c[l * 4 + r]);
          if (tag == "d_m16n8k8_f16_f32") emu::mma_ada::fp16_k8(v, x, b[l]);
          else if (tag == "d_m16n8k8_bf16_f32") emu::mma_ada::bf16_k8(v, x, b[l]);
          else emu::stop("unknown d_m16n8k8 tag");
          for (int r = 0; r < 4; r++) got[l * 4 + r] = bits<uint32_t>(v[r]);
        }
      });
      size_t d = 0;
      for (size_t i = 0; i < nc; i++) d += (got[i] != want[i]);
      printf("%-24s %zu/%zu diff\n", tag.c_str(), d, nc);
      total_diff += d;
    } else {
      const bool is_short = tag.find("_k16_p") != std::string::npos || tag.find("_k8_p") != std::string::npos;
      const bool f16acc = tag.rfind("sp_f16_f16_", 0) == 0;
      const size_t na = is_short ? 64 : 128, nb = is_short ? 64 : 128, nc = f16acc ? 64 : 128;
      const auto a = f.u32s("a", na), b = f.u32s("b", nb), e = f.u32s("e", 32), c = f.u32s("c", nc), want = f.u32s("d", nc);
      const uint32_t psel = (tag.size() >= 3 && tag[tag.size() - 2] == 'p') ? static_cast<uint32_t>(tag.back() - '0') : 0u;
      std::vector<uint32_t> e_use = e;
      // Poison unselected metadata lanes with invalid duplicate 0x0 to verify selector isolation.
      if (is_short) {
        for (uint32_t l = 0; l < 32; ++l) if (l % 4 != psel) e_use[l] = 0u;
      } else if (tag.rfind("sp_f16_f32_", 0) == 0 || tag.rfind("sp_bf16_f32_", 0) == 0 ||
                 tag.rfind("sp_f16_f16_", 0) == 0 || tag.rfind("sp_tf32_f32_", 0) == 0) {
        for (uint32_t l = 0; l < 32; ++l) if ((l % 4) != 2u * psel && (l % 4) != 2u * psel + 1u) e_use[l] = 0u;
      }
      std::vector<uint32_t> got(nc);
      emu::run_grid(1, 32, 0, [&] {
        const uint32_t l = threadIdx.x;
        if (f16acc) {
          uint32_t x[4], y[4], v[2];
          memcpy(x, &a[l * 4], 16); memcpy(y, &b[l * 4], 16); memcpy(v, &c[l * 2], 8);
          emu::mma_ada::sp_f16_f16_k32(v, x, y, e_use[l], psel);
          memcpy(&got[l * 2], v, 8);
        } else if (is_short) {
          uint32_t x[2] = {a[l * 2], a[l * 2 + 1]}, y[2] = {b[l * 2], b[l * 2 + 1]};
          float v[4];
          for (int r = 0; r < 4; r++) v[r] = bits<float>(c[l * 4 + r]);
          if (tag.rfind("sp_f16_k16_", 0) == 0) emu::mma_ada::sp_f16_k16(v, x, y, e_use[l], psel);
          else if (tag.rfind("sp_bf16_k16_", 0) == 0) emu::mma_ada::sp_bf16_k16(v, x, y, e_use[l], psel);
          else if (tag.rfind("sp_tf32_k8_", 0) == 0) emu::mma_ada::sp_tf32_k8(v, x, y, e_use[l], psel);
          else emu::stop("unknown short sparse tag");
          for (int r = 0; r < 4; r++) got[l * 4 + r] = bits<uint32_t>(v[r]);
        } else {
          uint32_t x[4], y[4];
          float v[4];
          memcpy(x, &a[l * 4], 16); memcpy(y, &b[l * 4], 16);
          for (int r = 0; r < 4; r++) v[r] = bits<float>(c[l * 4 + r]);
          if (tag.rfind("sp_f16_f32_", 0) == 0) emu::mma_ada::sp_f16_k32(v, x, y, e_use[l], psel);
          else if (tag.rfind("sp_bf16_f32_", 0) == 0) emu::mma_ada::sp_bf16_k32(v, x, y, e_use[l], psel);
          else if (tag.rfind("sp_tf32_f32_", 0) == 0) emu::mma_ada::sp_tf32_k16(v, x, y, e_use[l], psel);
          else if (tag == "sp_e4m3_f32_k64") emu::mma_ada::sp_e4m3_k64(v, x, y, e_use[l]);
          else if (tag == "sp_e5m2_f32_k64") emu::mma_ada::sp_e5m2_k64(v, x, y, e_use[l]);
          else if (tag == "sp_e4m3_e5m2_f32_k64") emu::mma_ada::sp_e4m3_e5m2_k64(v, x, y, e_use[l]);
          else if (tag == "sp_e5m2_e4m3_f32_k64") emu::mma_ada::sp_e5m2_e4m3_k64(v, x, y, e_use[l]);
          else emu::stop("unknown sparse tag");
          for (int r = 0; r < 4; r++) got[l * 4 + r] = bits<uint32_t>(v[r]);
        }
      });
      size_t d = 0;
      for (size_t i = 0; i < nc; i++) d += (got[i] != want[i]);
      printf("%-24s %zu/%zu diff\n", tag.c_str(), d, nc);
      total_diff += d;
    }
    ++sections;
  }
  expect(sections == 23 && total_diff == 0, "layer1_device mismatch vs sm_89");
}

void reject_sp_f16_k32_psel2() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[4] = {}; float c[4] = {};
    emu::mma_ada::sp_f16_k32(c, a, b, 0x44444444u, 2u);
  });
}
void reject_sp_tf32_bad_meta() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[4] = {}; float c[4] = {};
    emu::mma_ada::sp_tf32_k16(c, a, b, 0x44444448u, 0u);
  });
}
void reject_ada_host() {
  uint32_t a[4] = {}, b[4] = {}; float c[4] = {};
  emu::mma_ada::sp_f16_k32(c, a, b, 0x44444444u, 0u);
}
void reject_ada_null() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[4] = {};
    emu::mma_ada::sp_f16_k32(nullptr, a, b, 0x44444444u, 0u);
  });
}
void reject_ada_unaligned() {
  emu::run_grid(1, 32, 0, [&] {
    alignas(16) uint8_t buf[32] = {};
    uint32_t a[4] = {}, b[4] = {};
    emu::mma_ada::sp_f16_k32(reinterpret_cast<float*>(buf + 2), a, b, 0x44444444u, 0u);
  });
}
void reject_ada_psel_disagree() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[4] = {}; float c[4] = {};
    emu::mma_ada::sp_f16_k32(c, a, b, 0x44444444u, threadIdx.x == 1 ? 1u : 0u);
  });
}
void reject_sp_e4m3_psel1() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[4] = {}; float c[4] = {};
    emu::mma_ada::sp_e4m3_k64(c, a, b, 0x44444444u, 1u);
  });
}
void reject_sp_f16_k16_psel4() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[2] = {}, b[2] = {}; float c[4] = {};
    emu::mma_ada::sp_f16_k16(c, a, b, 0x44444444u, 4u);
  });
}
void reject_sp_tf32_k8_bad_meta() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[2] = {}, b[2] = {}; float c[4] = {};
    emu::mma_ada::sp_tf32_k8(c, a, b, 0x44444440u, 0u);
  });
}
void reject_sp_f16_dup_meta() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[4] = {}; float c[4] = {};
    emu::mma_ada::sp_f16_k32(c, a, b, 0x44444440u, 0u);
  });
}
void e5m2_cvt_device(const char* path) {
  std::ifstream in(path);
  if (!in) emu::stop("cannot open sm89_e5m2_cvt.txt");
  std::string tag; size_t n1 = 0, d1 = 0, n2 = 0, d2 = 0;
  if (!(in >> tag >> n1) || tag != "cvt_e5m2x2" || n1 != 1911) emu::stop("bad cvt_e5m2x2 header");
  for (size_t i = 0; i < n1; ++i) {
    uint32_t hi = 0, lo = 0, want = 0;
    if (!(in >> std::hex >> hi >> lo >> want >> std::dec)) emu::stop("bad cvt_e5m2x2 row");
    const uint32_t got = emu::mma_ada::cvt_e5m2x2_rn_satfinite(bits<float>(hi), bits<float>(lo));
    d1 += (got != want);
  }
  if (!(in >> tag >> n2) || tag != "e5m2x2_to_f16x2" || n2 != 256) emu::stop("bad e5m2x2_to_f16x2 header");
  for (size_t i = 0; i < n2; ++i) {
    uint32_t p = 0, want = 0;
    if (!(in >> std::hex >> p >> want >> std::dec)) emu::stop("bad e5m2x2_to_f16x2 row");
    const uint32_t got = emu::mma_ada::e5m2x2_to_f16x2(static_cast<uint16_t>(p));
    d2 += (got != want);
  }
  printf("e5m2_cvt %zu (%zu diff) | e5m2_to_f16 %zu (%zu diff)\n", n1, d1, n2, d2);
  expect(d1 == 0 && d2 == 0, "e5m2 conversion mismatch vs sm_89");
}
void compat() {
  // Warp 0 and warp 1 in a 64-thread block across 2 sequential blocks sharing dynamic smem layout.
  uint32_t ref_sp[128] = {}, ref_k8[128] = {}, ref_e4[128] = {}, ref_e16[128] = {}, ref_sh16[64] = {}, ref_t4[128] = {};
  uint32_t got_sp[2][2][128] = {}, got_k8[2][2][128] = {}, got_e4[2][2][128] = {};
  uint32_t got_e16[2][2][128] = {}, got_sh16[2][2][64] = {}, got_t4[2][2][128] = {};
  uint32_t* ds = reinterpret_cast<uint32_t*>(shared);
  auto run_ref = [&] {
    emu::run_grid(1, 32, 0, [&] {
      const uint32_t l = threadIdx.x;
      uint32_t a[4] = {0x3C004000u ^ l, 0x38003C00u, 0x4000BC00u, 0x3C003C00u ^ (l << 1)};
      uint32_t b[4] = {0x3C003C00u, 0x40003800u ^ l, 0x3C004000u, 0xBC003C00u};
      float c[4] = {0.25f * float(l), -0.5f, 1.0f, 0.0f};
      emu::mma_ada::sp_f16_k32(c, a, b, 0xE4E4E4E4u, 1u);
      for (int r = 0; r < 4; ++r) ref_sp[l * 4 + r] = bits<uint32_t>(c[r]);
      uint32_t ae[4] = {0x383C3028u ^ l, 0xB8383430u, 0x38383838u, 0x3C302820u};
      uint32_t be[4] = {0x38383838u, 0x3034383Cu, 0xB8383028u, 0x38303830u};
      float ce[4] = {1.0f, -1.0f, 0.5f, float(l)};
      emu::mma_ada::sp_e4m3_k64(ce, ae, be, 0x4E4E4E4Eu);
      for (int r = 0; r < 4; ++r) ref_e4[l * 4 + r] = bits<uint32_t>(ce[r]);
      uint32_t ak[2] = {0x3C004000u, 0x3800BC00u ^ (l << 2)};
      float ck[4] = {0.5f, 0.25f, -0.25f, 1.0f};
      emu::mma_ada::fp16_k8(ck, ak, 0x3C004000u);
      for (int r = 0; r < 4; ++r) ref_k8[l * 4 + r] = bits<uint32_t>(ck[r]);
      float ce16[4] = {0.0f, 0.25f, -0.25f, 0.5f};
      emu::mma_ada::e4m3_k16(ce16, ae, be[0]);
      for (int r = 0; r < 4; ++r) ref_e16[l * 4 + r] = bits<uint32_t>(ce16[r]);
      uint32_t ch16[2] = {0u, 0u};
      emu::mma_ada::sp_f16_f16_k16(ch16, ak, ak, 0x4E4E4E4Eu, 2u);
      ref_sh16[l * 2] = ch16[0]; ref_sh16[l * 2 + 1] = ch16[1];
      float ct4[4] = {1.0f, -1.0f, 0.5f, 0.0f};
      uint32_t at4[2] = {0x3F800000u, 0x40000000u};
      emu::mma_ada::tf32_k4(ct4, at4, 0x3F800000u);
      for (int r = 0; r < 4; ++r) ref_t4[l * 4 + r] = bits<uint32_t>(ct4[r]);
    });
  };
  run_ref();
  emu::run_grid(2, 64, 2048, [&] {
    const uint32_t blk = blockIdx.x, w = threadIdx.x / 32u, l = threadIdx.x % 32u;
    ds[threadIdx.x * 4] = 0x3C004000u ^ l;
    ds[threadIdx.x * 4 + 1] = 0x38003C00u;
    ds[threadIdx.x * 4 + 2] = 0x4000BC00u;
    ds[threadIdx.x * 4 + 3] = 0x3C003C00u ^ (l << 1);
    __syncthreads();
    uint32_t a[4] = {ds[threadIdx.x * 4], ds[threadIdx.x * 4 + 1], ds[threadIdx.x * 4 + 2], ds[threadIdx.x * 4 + 3]};
    uint32_t b[4] = {0x3C003C00u, 0x40003800u ^ l, 0x3C004000u, 0xBC003C00u};
    float c[4] = {0.25f * float(l), -0.5f, 1.0f, 0.0f};
    emu::mma_ada::sp_f16_k32(c, a, b, 0xE4E4E4E4u, 1u);
    for (int r = 0; r < 4; ++r) got_sp[blk][w][l * 4 + r] = bits<uint32_t>(c[r]);
    uint32_t ae[4] = {0x383C3028u ^ l, 0xB8383430u, 0x38383838u, 0x3C302820u};
    uint32_t be[4] = {0x38383838u, 0x3034383Cu, 0xB8383028u, 0x38303830u};
    float ce[4] = {1.0f, -1.0f, 0.5f, float(l)};
    emu::mma_ada::sp_e4m3_k64(ce, ae, be, 0x4E4E4E4Eu);
    for (int r = 0; r < 4; ++r) got_e4[blk][w][l * 4 + r] = bits<uint32_t>(ce[r]);
    uint32_t ak[2] = {0x3C004000u, 0x3800BC00u ^ (l << 2)};
    float ck[4] = {0.5f, 0.25f, -0.25f, 1.0f};
    emu::mma_ada::fp16_k8(ck, ak, 0x3C004000u);
    for (int r = 0; r < 4; ++r) got_k8[blk][w][l * 4 + r] = bits<uint32_t>(ck[r]);
    // Also exercise and compare new Layer 1 native ops across warp 0/1 & 2 blocks.
    float ce16[4] = {0.0f, 0.25f, -0.25f, 0.5f};
    emu::mma_ada::e4m3_k16(ce16, ae, be[0]);
    for (int r = 0; r < 4; ++r) got_e16[blk][w][l * 4 + r] = bits<uint32_t>(ce16[r]);
    uint32_t ch16[2] = {0u, 0u};
    emu::mma_ada::sp_f16_f16_k16(ch16, ak, ak, 0x4E4E4E4Eu, 2u);
    got_sh16[blk][w][l * 2] = ch16[0]; got_sh16[blk][w][l * 2 + 1] = ch16[1];
    float ct4[4] = {1.0f, -1.0f, 0.5f, 0.0f};
    uint32_t at4[2] = {0x3F800000u, 0x40000000u};
    emu::mma_ada::tf32_k4(ct4, at4, 0x3F800000u);
    for (int r = 0; r < 4; ++r) got_t4[blk][w][l * 4 + r] = bits<uint32_t>(ct4[r]);
  });
  for (int blk = 0; blk < 2; ++blk)
    for (int w = 0; w < 2; ++w) {
      for (int i = 0; i < 128; ++i) {
        expect(got_sp[blk][w][i] == ref_sp[i], "compat sp_f16_k32 mismatch");
        expect(got_e4[blk][w][i] == ref_e4[i], "compat sp_e4m3_k64 mismatch");
        expect(got_k8[blk][w][i] == ref_k8[i], "compat fp16_k8 mismatch");
        expect(got_e16[blk][w][i] == ref_e16[i], "compat e4m3_k16 mismatch");
        expect(got_t4[blk][w][i] == ref_t4[i], "compat tf32_k4 mismatch");
      }
      for (int i = 0; i < 64; ++i) expect(got_sh16[blk][w][i] == ref_sh16[i], "compat sp_f16_f16_k16 mismatch");
    }
}
void reject_legacy_host() {
  uint32_t a[4] = {}, b[2] = {}; float c[4] = {};
  emu::mma_ada::fp16(c, a, b);
}
void reject_legacy_null() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[2] = {};
    emu::mma_ada::fp16(nullptr, a, b);
  });
}
void reject_legacy_unaligned() {
  emu::run_grid(1, 32, 0, [&] {
    alignas(16) uint8_t buf[32] = {};
    uint32_t a[4] = {}, b[2] = {};
    emu::mma_ada::tf32(reinterpret_cast<float*>(buf + 2), a, b);
  });
}
void reject_e4m3_null() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[2] = {};
    emu::mma_ada::e4m3(nullptr, a, b);
  });
}
void reject_f16acc_null() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[2] = {};
    emu::mma_ada::f16_acc(nullptr, a, b);
  });
}
void reject_k8_null() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[2] = {};
    emu::mma_ada::fp16_k8(nullptr, a, 0u);
  });
}
void reject_sp_f16_f16_psel2() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[4] = {}, c[2] = {};
    emu::mma_ada::sp_f16_f16_k32(c, a, b, 0x44444444u, 2u);
  });
}
void reject_sp_bf16_k32_psel2() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[4] = {}; float c[4] = {};
    emu::mma_ada::sp_bf16_k32(c, a, b, 0x44444444u, 2u);
  });
}
void reject_sp_tf32_k16_psel2() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[4] = {}; float c[4] = {};
    emu::mma_ada::sp_tf32_k16(c, a, b, 0x44444444u, 2u);
  });
}
void reject_sp_f16_dup_meta_lane31() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[4] = {}; float c[4] = {};
    const uint32_t meta = threadIdx.x == 31 ? 0x44444440u : 0x44444444u;
    emu::mma_ada::sp_f16_k32(c, a, b, meta, 1u);
  });
}
void reject_sp_e4m3_dup_meta() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[4] = {}; float c[4] = {};
    emu::mma_ada::sp_e4m3_k64(c, a, b, 0x44444440u, 0u);
  });
}
void reject_ada_partial_warp() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[4] = {}, b[4] = {}; float c[4] = {};
    if (threadIdx.x < 31) emu::mma_ada::sp_f16_k32(c, a, b, 0x44444444u, 0u);
  });
}
void reject_tf32_all_bad_nibbles() {
  for (uint32_t nib = 0; nib < 16; ++nib) {
    if (nib == 0x4u || nib == 0xEu) continue;
    const pid_t pid = fork();
    if (pid == 0) {
      emu::run_grid(1, 32, 0, [&] {
        uint32_t a[4] = {}, b[4] = {}; float c[4] = {};
        emu::mma_ada::sp_tf32_k16(c, a, b, 0x44444440u | nib, 0u);
      });
      _exit(0);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    expect(WIFSIGNALED(st) && WTERMSIG(st) == SIGABRT, "tf32 illegal nibble failed to abort: " + std::to_string(nib));
  }
}
void reject_sp_f16_f16_k16_psel4() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[2] = {}, b[2] = {}, c[2] = {};
    emu::mma_ada::sp_f16_f16_k16(c, a, b, 0x44444444u, 4u);
  });
}
void reject_sp_f16_f16_k16_dup_meta() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[2] = {}, b[2] = {}, c[2] = {};
    emu::mma_ada::sp_f16_f16_k16(c, a, b, 0x44444440u, 0u);
  });
}
void reject_tf32_k4_null() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[2] = {};
    emu::mma_ada::tf32_k4(nullptr, a, 0u);
  });
}
void reject_e4m3_k16_null() {
  emu::run_grid(1, 32, 0, [&] {
    uint32_t a[2] = {};
    emu::mma_ada::e4m3_k16(nullptr, a, 0u);
  });
}
void reject_e4m3_f16_k16_host() {
  uint32_t a[2] = {}, c[2] = {};
  emu::mma_ada::e4m3_f16_k16(c, a, 0u);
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
  else if (mode == "layer1" && argc == 3) layer1_device(argv[2]);
  else if (mode == "chains" && argc == 3) chains_device(argv[2]);
  else if (mode == "layer1_new" && argc == 3) layer1_new_device(argv[2]);
  else if (mode == "e5m2_cvt" && argc == 3) e5m2_cvt_device(argv[2]);
  else if (mode == "oracle" && argc == 5) oracle_device(argv[2], argv[3], argv[4]);
  else if (mode == "rule") rule();
  else if (mode == "places") places();
  else if (mode == "edges") edges();
  else if (mode == "compat") compat();
  else if (mode == "tf32_all_bad_nibbles") reject_tf32_all_bad_nibbles();
  else if (mode == "sp_f16_f16_k16_psel4") reject_sp_f16_f16_k16_psel4();
  else if (mode == "sp_f16_f16_k16_dup_meta") reject_sp_f16_f16_k16_dup_meta();
  else if (mode == "tf32_k4_null") reject_tf32_k4_null();
  else if (mode == "e4m3_k16_null") reject_e4m3_k16_null();
  else if (mode == "e4m3_f16_k16_host") reject_e4m3_f16_k16_host();
  else if (mode == "sp_f16_k32_psel2") reject_sp_f16_k32_psel2();
  else if (mode == "sp_tf32_bad_meta") reject_sp_tf32_bad_meta();
  else if (mode == "mma_ada_host") reject_ada_host();
  else if (mode == "mma_ada_null") reject_ada_null();
  else if (mode == "mma_ada_unaligned") reject_ada_unaligned();
  else if (mode == "mma_ada_psel_disagree") reject_ada_psel_disagree();
  else if (mode == "sp_e4m3_psel1") reject_sp_e4m3_psel1();
  else if (mode == "sp_f16_k16_psel4") reject_sp_f16_k16_psel4();
  else if (mode == "sp_tf32_k8_bad_meta") reject_sp_tf32_k8_bad_meta();
  else if (mode == "sp_f16_dup_meta") reject_sp_f16_dup_meta();
  else if (mode == "mma_ada_legacy_host") reject_legacy_host();
  else if (mode == "mma_ada_legacy_null") reject_legacy_null();
  else if (mode == "mma_ada_legacy_unaligned") reject_legacy_unaligned();
  else if (mode == "mma_ada_e4m3_null") reject_e4m3_null();
  else if (mode == "mma_ada_f16acc_null") reject_f16acc_null();
  else if (mode == "mma_ada_k8_null") reject_k8_null();
  else if (mode == "sp_f16_f16_psel2") reject_sp_f16_f16_psel2();
  else if (mode == "sp_bf16_k32_psel2") reject_sp_bf16_k32_psel2();
  else if (mode == "sp_tf32_k16_psel2") reject_sp_tf32_k16_psel2();
  else if (mode == "sp_f16_dup_meta_lane31") reject_sp_f16_dup_meta_lane31();
  else if (mode == "sp_e4m3_dup_meta") reject_sp_e4m3_dup_meta();
  else if (mode == "mma_ada_partial_warp") reject_ada_partial_warp();
  else return fprintf(stderr, "check device sm89.txt | tf32 sm89_tf32.txt | fp8_f16acc file | sparse file | layer1 file | e5m2_cvt file | rule | edges | compat\n"), 2;
  return failures ? 1 : 0;
}
