#!/usr/bin/env python3
"""Exhaustive 2^32 FP32 conversion & 65,536-pair tensor_inputs cross-check for emu/ops_ada.h."""
import pathlib
import subprocess
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent

DRIVER = r'''
#include "ops_ada.h"
#include "tensor_inputs.h"
#include "e4m3_pack.h"

#include <stdint.h>
#include <stdio.h>

static uint8_t ref_e5m2(uint32_t u) {
  const uint32_t s = (u >> 24) & 0x80u, a = u & 0x7FFFFFFFu, e = a >> 23;
  if (a > 0x7F800000u) return 0x7Fu;
  if (a >= 0x47600000u) return static_cast<uint8_t>(s | 0x7Bu);
  if (e >= 113u) {
    const uint32_t v = a - (112u << 23), q = v >> 21, r = v & 0x1FFFFFu;
    return static_cast<uint8_t>(s | (q + (r > 0x100000u || (r == 0x100000u && (q & 1u)))));
  }
  if (e < 110u) return static_cast<uint8_t>(s);
  const uint32_t sh = 134u - e, m = (a & 0x7FFFFFu) | 0x800000u;
  const uint32_t q = m >> sh, r = m & ((1u << sh) - 1u), h = 1u << (sh - 1u);
  return static_cast<uint8_t>(s | (q + (r > h || (r == h && (q & 1u)))));
}

static uint16_t ref_f16(uint32_t u) {
  const uint32_t s = (u >> 16) & 0x8000u, a = u & 0x7FFFFFFFu, e = a >> 23;
  if (a > 0x7F800000u) return 0x7FFFu;
  if (a >= 0x477FF000u) return static_cast<uint16_t>(s | 0x7C00u);
  if (e >= 113u) {
    const uint32_t v = a - (112u << 23), q = v >> 13, r = v & 0x1FFFu;
    return static_cast<uint16_t>(s | (q + (r > 0x1000u || (r == 0x1000u && (q & 1u)))));
  }
  if (e < 102u) return static_cast<uint16_t>(s);
  const uint32_t sh = 126u - e, m = (a & 0x7FFFFFu) | 0x800000u;
  const uint32_t q = m >> sh, r = m & ((1u << sh) - 1u), h = 1u << (sh - 1u);
  return static_cast<uint16_t>(s | (q + (r > h || (r == h && (q & 1u)))));
}

static uint16_t ref_bf16(uint32_t u) {
  const uint32_t s = (u >> 16) & 0x8000u, a = u & 0x7FFFFFFFu;
  if (a > 0x7F800000u) return 0x7FFFu;
  if (a == 0x7F800000u) return static_cast<uint16_t>(s | 0x7F80u);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

int main() {
  // 1. Cross-check ALL 65,536 E4M3 pairs against emu::tensor_inputs (64,516 finite + 1,020 NaN)
  size_t finite_pairs = 0, nan_pairs = 0;
  for (uint32_t p = 0; p < 65536u; ++p) {
    const bool lo_nan = (p & 0x7Fu) == 0x7Fu, hi_nan = (p & 0x7F00u) == 0x7F00u;
    const uint32_t gf = emu::ops_ada::e4m3x2_to_f16x2(static_cast<uint16_t>(p));
    const uint32_t gb = emu::ops_ada::e4m3x2_to_bf16x2(static_cast<uint16_t>(p));
    if (!lo_nan && !hi_nan) {
      if (gf != emu::tensor_inputs::e4m3x2_to_f16x2(p) || gb != emu::tensor_inputs::e4m3x2_to_bf16x2(p)) {
        fprintf(stderr, "tensor_inputs mismatch p=%04x\n", p);
        return 1;
      }
      ++finite_pairs;
    } else {
      const uint16_t plo = lo_nan ? 0x00u : uint16_t(p & 0xFFu);
      const uint16_t phi = hi_nan ? 0x00u : uint16_t((p >> 8) & 0xFFu);
      const uint32_t wf = emu::tensor_inputs::e4m3x2_to_f16x2(plo | (phi << 8));
      const uint32_t wb = emu::tensor_inputs::e4m3x2_to_bf16x2(plo | (phi << 8));
      const uint32_t ef = (lo_nan ? 0x7FFFu : (wf & 0xFFFFu)) | ((hi_nan ? 0x7FFFu : (wf >> 16)) << 16);
      const uint32_t eb = (lo_nan ? 0x7FFFu : (wb & 0xFFFFu)) | ((hi_nan ? 0x7FFFu : (wb >> 16)) << 16);
      if (gf != ef || gb != eb) {
        fprintf(stderr, "tensor_inputs NaN lane mismatch p=%04x\n", p);
        return 1;
      }
      ++nan_pairs;
    }
  }
  if (finite_pairs != 64516u || nan_pairs != 1020u) return 1;

  // 2. Exhaustive 2^32 FP32 scan for e4m3 (vs e4m3_pack + 0x7F NaN), e5m2, f16, bf16
  uint64_t nans = 0, non_nans = 0;
  for (uint32_t s = 0; s < 2u; ++s) {
    const uint32_t sbit = s << 31;
    for (uint32_t a = 0; a <= 0x7FFFFFFFu; ++a) {
      const uint32_t u = sbit | a;
      const float x = emu::bits<float>(u);
      const uint8_t ge4 = emu::ops_ada::detail::pack_e4m3_rn_sat(u);
      const uint8_t ge5 = emu::ops_ada::detail::pack_e5m2_rn_sat(u);
      const uint16_t gh = emu::ops_ada::detail::pack_fp16_rn_from_f32(u);
      const uint16_t gb = emu::ops_ada::detail::pack_bf16_rn_from_f32(u);
      if (a > 0x7F800000u) {
        if (ge4 != 0x7Fu || ge5 != 0x7Fu || gh != 0x7FFFu || gb != 0x7FFFu) {
          fprintf(stderr, "NaN mismatch u=%08x\n", u);
          return 1;
        }
        ++nans;
      } else {
        const uint8_t we4 = static_cast<uint8_t>(e4m3_pack::code(x));
        if (ge4 != we4 || ge5 != ref_e5m2(u) || gh != ref_f16(u) || gb != ref_bf16(u)) {
          fprintf(stderr, "finite mismatch u=%08x e4=%02x/%02x e5=%02x/%02x h=%04x/%04x b=%04x/%04x\n",
                  u, ge4, we4, ge5, ref_e5m2(u), gh, ref_f16(u), gb, ref_bf16(u));
          return 1;
        }
        ++non_nans;
      }
    }
  }
  if (non_nans != 2ull * 2139095041ull || nans != 16777214ull) {
    fprintf(stderr, "bad counts non_nans=%llu nans=%llu\n", (unsigned long long)non_nans, (unsigned long long)nans);
    return 1;
  }

  // 3. Exhaustive 65,536-value scalar hmax/hmin/bf16_max/bf16_min NaN/order sweep
  for (uint32_t v = 0; v < 65536u; ++v) {
    const uint16_t x = static_cast<uint16_t>(v);
    const bool h_nan = (x & 0x7FFFu) > 0x7C00u;
    if (emu::ops_ada::hmax(x, 0x3C00u) != (h_nan ? 0x3C00u : emu::ops_ada::hmax(0x3C00u, x))) return 1;
    if (emu::ops_ada::hmin(x, 0x3C00u) != (h_nan ? 0x3C00u : emu::ops_ada::hmin(0x3C00u, x))) return 1;
    if (h_nan && emu::ops_ada::hmax(x, 0x7C01u) != 0x7FFFu) return 1;
    if (h_nan && emu::ops_ada::hmin(x, 0x7C01u) != 0x7FFFu) return 1;
    const bool b_nan = (x & 0x7FFFu) > 0x7F80u;
    if (emu::ops_ada::bf16_max(x, 0x3F80u) != (b_nan ? 0x3F80u : emu::ops_ada::bf16_max(0x3F80u, x))) return 1;
    if (emu::ops_ada::bf16_min(x, 0x3F80u) != (b_nan ? 0x3F80u : emu::ops_ada::bf16_min(0x3F80u, x))) return 1;
    if (b_nan && emu::ops_ada::bf16_max(x, 0x7F81u) != 0x7FFFu) return 1;
    if (b_nan && emu::ops_ada::bf16_min(x, 0x7F81u) != 0x7FFFu) return 1;
  }

  printf("exhaustive OK: finite_pairs=%zu nan_pairs=%zu fp32_non_nans=%llu fp32_nans=%llu\n",
         finite_pairs, nan_pairs, (unsigned long long)non_nans, (unsigned long long)nans);
  return 0;
}
'''

with tempfile.TemporaryDirectory(prefix="ops_ada_ex_") as tmp:
    t = pathlib.Path(tmp)
    src = t / "ex.cpp"
    exe = t / "ex"
    src.write_text(DRIVER)
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-ffp-contract=off",
         f"-I{ROOT / 'emu'}", f"-I{ROOT / 'emu/include'}", f"-I{ROOT / 'tests/e4m3_pack'}",
         str(src), str(ROOT / "emu/cuda_emu.cpp"), str(ROOT / "emu/api.cpp"), "-pthread", "-o", str(exe)],
        check=True,
    )
    out = subprocess.run([str(exe)], check=True, text=True, capture_output=True)
    print(out.stdout, end="")
