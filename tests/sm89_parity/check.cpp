// CPU check against recorded RTX 4060 Ti (sm_89, CUDA 13.5) outputs for
// __fdiv_rn, __fsub_rn, cvt.rn.satfinite.e4m3x2.f32, __ddiv_rn, and __dsub_rn.
#define CUDA_EMU_ENABLE_DDIV_RN
#define CUDA_EMU_ENABLE_DSUB_RN
#include "api.h"
#include "cuda_builtins.h"
#include "fsub_rn.h"

#include <cstdio>
#include <fstream>
#include <string>

namespace {
uint32_t nearest_even(uint32_t m, uint32_t shift) {
  const uint32_t q = m >> shift, rest = m & ((1u << shift) - 1u), half = 1u << (shift - 1u);
  return q + (rest > half || (rest == half && (q & 1u)));
}

// Mirrors tests/e4m3_pack/e4m3_pack.h with the RTX 4060 Ti (sm_89) NaN code (0x7F).
uint32_t cvt_e4m3_sm89(uint32_t u) {
  const uint32_t sign = (u >> 24) & 0x80u, a = u & 0x7FFFFFFFu, e = a >> 23;
  if (a > 0x7F800000u) return 0x7Fu;
  if (a >= 0x43E00000u) return sign | 0x7Eu;
  if (e >= 121u) return sign | nearest_even(a - (120u << 23), 20u);
  if (e < 117u) return sign;
  return sign | nearest_even((a & 0x7FFFFFu) | 0x800000u, 141u - e);
}

bool is_nan_f64(uint64_t u) { return (u & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull; }
bool is_inf_f64(uint64_t u) { return (u & 0x7FFFFFFFFFFFFFFFull) == 0x7FF0000000000000ull; }
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  if (argc != 2) return fprintf(stderr, "check sm89_math.txt\n"), 2;
  FILE* fp = fopen(argv[1], "r");
  if (!fp) return fprintf(stderr, "cannot open %s\n", argv[1]), 2;

  int nf = 0;
  if (fscanf(fp, "f32 %d", &nf) != 1 || nf <= 0) return 2;
  int fdiv_diff = 0, fsub_diff = 0, e4m3_diff = 0;
  for (int i = 0; i < nf; ++i) {
    uint32_t a, b, want_div, want_sub, want_e4;
    if (fscanf(fp, "%x %x %x %x %x", &a, &b, &want_div, &want_sub, &want_e4) != 5) return 2;
    const uint32_t got_div = emu::bits<uint32_t>(__fdiv_rn(emu::bits<float>(a), emu::bits<float>(b)));
    const uint32_t got_sub = emu::bits<uint32_t>(__fsub_rn(emu::bits<float>(a), emu::bits<float>(b)));
    const uint32_t got_e4 = cvt_e4m3_sm89(b) | (cvt_e4m3_sm89(a) << 8);
    if (got_div != want_div) {
      fprintf(stderr, "fdiv %08x / %08x: got %08x want %08x\n", a, b, got_div, want_div);
      ++fdiv_diff;
    }
    if (got_sub != want_sub) {
      fprintf(stderr, "fsub %08x - %08x: got %08x want %08x\n", a, b, got_sub, want_sub);
      ++fsub_diff;
    }
    if (got_e4 != want_e4) {
      fprintf(stderr, "e4m3x2 %08x, %08x: got %04x want %04x\n", a, b, got_e4, want_e4);
      ++e4m3_diff;
    }
  }

  int nd = 0;
  if (fscanf(fp, " f64 %d", &nd) != 1 || nd <= 0) return 2;
  int ddiv_num_diff = 0, ddiv_nan_payload = 0, dsub_diff = 0, dsub_skipped = 0;
  for (int i = 0; i < nd; ++i) {
    unsigned long long a, b, want_div, want_sub;
    if (fscanf(fp, "%llx %llx %llx %llx", &a, &b, &want_div, &want_sub) != 4) return 2;
    const uint64_t got_div = emu::bits<uint64_t>(__ddiv_rn(emu::bits<double>(uint64_t(a)), emu::bits<double>(uint64_t(b))));
    if (got_div != want_div) {
      if (is_nan_f64(got_div) && is_nan_f64(want_div)) ++ddiv_nan_payload;
      else {
        fprintf(stderr, "ddiv %016llx / %016llx: got %016llx want %016llx\n", a, b, (unsigned long long)got_div, want_div);
        ++ddiv_num_diff;
      }
    }
    // __dsub_rn aborts on NaN inputs and same-sign infinities by contract.
    if (is_nan_f64(a) || is_nan_f64(b) || (is_inf_f64(a) && is_inf_f64(b) && ((a ^ b) >> 63) == 0)) {
      ++dsub_skipped;
    } else {
      const uint64_t got_sub = emu::bits<uint64_t>(__dsub_rn(emu::bits<double>(uint64_t(a)), emu::bits<double>(uint64_t(b))));
      if (got_sub != want_sub) {
        fprintf(stderr, "dsub %016llx - %016llx: got %016llx want %016llx\n", a, b, (unsigned long long)got_sub, want_sub);
        ++dsub_diff;
      }
    }
  }
  fclose(fp);
  printf("f32=%d (fdiv=%d fsub=%d e4m3x2=%d) | f64=%d (ddiv_num=%d ddiv_nan_payload=%d dsub=%d dsub_skip=%d)\n",
         nf, fdiv_diff, fsub_diff, e4m3_diff, nd, ddiv_num_diff, ddiv_nan_payload, dsub_diff, dsub_skipped);
  return (fdiv_diff || fsub_diff || e4m3_diff || ddiv_num_diff || dsub_diff) ? 1 : 0;
}
