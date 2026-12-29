// CPU check against recorded RTX 4060 Ti (sm_89, CUDA 13.5) outputs for
// arith.h, double_rn, clz, popc, byte_perm, tensor_inputs and E5M2 conversions.
#define CUDA_EMU_ENABLE_DOUBLE_RN
#define CUDA_EMU_ENABLE_CLZ
#include "api.h"
#include "cuda_builtins.h"
#include "cuda_fp16.h"
#include "tensor_inputs.h"

#include <cstdio>

int main(int argc, char** argv) {
  emu::require_build();
  if (argc != 2) return fprintf(stderr, "check_extra sm89_core_extra.txt\n"), 2;
  FILE* fp = fopen(argv[1], "r");
  if (!fp) return fprintf(stderr, "cannot open %s\n", argv[1]), 2;

  int n = 0;
  if (fscanf(fp, "f32 %d", &n) != 1 || n <= 0) return 2;
  int d_mul = 0, d_add = 0, d_fma = 0, d_f2i = 0, d_hrn = 0, d_h2f = 0;
  int d_clz = 0, d_pop = 0, d_perm = 0;
  for (int i = 0; i < n; ++i) {
    uint32_t a, b, c, wm, wa, wf, wi, wh2f, wc, wp, wperm;
    uint32_t whr, we5;
    if (fscanf(fp, "%x %x %x %x %x %x %x %x %x %x %x %x %x",
               &a, &b, &c, &wm, &wa, &wf, &wi, &whr, &wh2f, &wc, &wp, &wperm, &we5) != 13) return 2;
    const float fa = emu::bits<float>(a), fb = emu::bits<float>(b), fc = emu::bits<float>(c);
    d_mul += emu::bits<uint32_t>(__fmul_rn(fa, fb)) != wm;
    d_add += emu::bits<uint32_t>(__fadd_rn(fa, fb)) != wa;
    d_fma += emu::bits<uint32_t>(__fmaf_rn(fa, fb, fc)) != wf;
    d_f2i += static_cast<uint32_t>(__float2int_rn(fa)) != wi;
    d_hrn += __half_as_ushort(__float2half_rn(fa)) != static_cast<uint16_t>(whr);
    d_h2f += emu::bits<uint32_t>(__half2float(__ushort_as_half(static_cast<uint16_t>(a & 0xFFFFu)))) != wh2f;
    d_clz += __clz(a) != wc;
    d_pop += static_cast<uint32_t>(__popc(a)) != wp;
    d_perm += __byte_perm(a, b, c) != wperm;
    (void)we5;  // E5M2 conversion checked with mma_ada.h
  }

  int nd = 0;
  if (fscanf(fp, " f64 %d", &nd) != 1 || nd <= 0) return 2;
  int d_dadd = 0, d_dmul = 0;
  for (int i = 0; i < nd; ++i) {
    unsigned long long a, b, wa, wm;
    if (fscanf(fp, "%llx %llx %llx %llx", &a, &b, &wa, &wm) != 4) return 2;
    const double da = emu::bits<double>(uint64_t(a)), db = emu::bits<double>(uint64_t(b));
    d_dadd += emu::bits<uint64_t>(__dadd_rn(da, db)) != uint64_t(wa);
    d_dmul += emu::bits<uint64_t>(__dmul_rn(da, db)) != uint64_t(wm);
  }

  int nf8 = 0;
  if (fscanf(fp, " fp8 %d", &nf8) != 1 || nf8 != 256) return 2;
  int d_e4f16 = 0, d_e4bf16 = 0, e4_nan_skip = 0;
  for (int i = 0; i < nf8; ++i) {
    uint32_t lo, hi, w_e4f, w_e4b, w_e5f;
    if (fscanf(fp, "%x %x %x %x %x", &lo, &hi, &w_e4f, &w_e4b, &w_e5f) != 5) return 2;
    const uint16_t pair = static_cast<uint16_t>(lo | (hi << 8));
    if ((lo & 0x7Fu) == 0x7Fu || (hi & 0x7Fu) == 0x7Fu) {
      ++e4_nan_skip;  // tensor_inputs::e4m3x2_to_* is finite-only by contract
    } else {
      d_e4f16 += emu::tensor_inputs::e4m3x2_to_f16x2(pair) != w_e4f;
      d_e4bf16 += emu::tensor_inputs::e4m3x2_to_bf16x2(pair) != w_e4b;
    }
    (void)w_e5f;  // E5M2 conversion checked with mma_ada.h
  }
  fclose(fp);
  printf("f32=%d (mul=%d add=%d fma=%d f2i=%d hrn=%d h2f=%d clz=%d pop=%d perm=%d) "
         "f64=%d (dadd=%d dmul=%d) fp8=256 (e4f16=%d e4bf16=%d e4_nan_skip=%d)\n",
         n, d_mul, d_add, d_fma, d_f2i, d_hrn, d_h2f, d_clz, d_pop, d_perm,
         nd, d_dadd, d_dmul, d_e4f16, d_e4bf16, e4_nan_skip);
  return (d_mul || d_add || d_fma || d_f2i || d_hrn || d_h2f || d_clz || d_pop || d_perm ||
          d_dadd || d_dmul || d_e4f16 || d_e4bf16) ? 1 : 0;
}
