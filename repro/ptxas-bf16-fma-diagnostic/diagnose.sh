#!/usr/bin/env bash
# Compile-only diagnostic: which half-precision fma rounding spellings ptxas accepts for sm_121a.
# PTX ISA section 9.7.4.4 defines half-precision fma only with .rnd = { .rn }.
# Usage: ./diagnose.sh [CUDA_ROOT ...]   (default: every /usr/local/cuda-* with bin/ptxas, else ptxas on PATH)
set -u
roots=("$@")
if [ ${#roots[@]} -eq 0 ]; then
  for r in /usr/local/cuda-*; do [ -x "$r/bin/ptxas" ] && roots+=("$r"); done
fi
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
VALID="fma.rn.f16 fma.rn.f16x2 fma.rn.bf16 fma.rn.relu.bf16 fma.rn.bf16x2 fma.rn.relu.bf16x2"
INVALID_F16="fma.rz.f16 fma.rm.f16 fma.rp.f16 fma.rz.f16x2 fma.rm.f16x2 fma.rp.f16x2"
INVALID_BF16=""
for t in bf16 bf16x2; do for m in rz rm rp; do for r in "" .relu; do INVALID_BF16+=" fma.$m$r.$t"; done; done; done
ptx() {  # one kernel: d = fma(a, b, c) on 16-bit (scalar) or 32-bit (x2) registers
  local w=b16; case $1 in *x2) w=b32;; esac
  printf '.version 9.0\n.target sm_121a\n.address_size 64\n\n.visible .entry k(.param .u64 p)\n{\n  .reg .%s a, b, c, d;\n  .reg .u64 x;\n  ld.param.u64 x, [p];\n  ld.global.%s a, [x];\n  ld.global.%s b, [x+4];\n  ld.global.%s c, [x+8];\n  %s d, a, b, c;\n  st.global.%s [x+12], d;\n  ret;\n}\n' $w $w $w $w "$1" $w
}
status=0
for root in "${roots[@]:-}"; do
  P=${root:+$root/bin/}ptxas
  echo "== $($P --version | tail -1)"
  for group in VALID INVALID_F16 INVALID_BF16; do
    for op in ${!group}; do
      ptx "$op" > "$tmp/k.ptx"
      "$P" -arch=sm_121a "$tmp/k.ptx" -o "$tmp/k.cubin" > "$tmp/out" 2>&1; rc=$?
      msg=$(sed 's/^ptxas [^,]*, line [0-9]*; //' "$tmp/out" | head -1)
      sass=""
      if [ $rc -eq 0 ] && [ -x "${root:+$root/bin/}cuobjdump" ]; then
        sass=$("${root:+$root/bin/}cuobjdump" -sass "$tmp/k.cubin" | grep -oE '(HADD2\.F32|HFMA2[.A-Z0-9_]*|FFMA[.A-Z]*|F2FP[.A-Z0-9_]*) [^;]*' | sed 's/  */ /g' | paste -sd'|' -)
      fi
      printf '%-14s %-22s exit=%d %s%s\n' "$group" "$op" $rc "${msg:-(no diagnostic)}" "${sass:+  SASS: $sass}"
      case $group in
        VALID|INVALID_BF16) [ $rc -eq 0 ] || status=1;;
        INVALID_F16) [ $rc -ne 0 ] || status=1;;
      esac
    done
  done
done
if [ $status -eq 0 ]; then
  echo "RESULT: defect present: directed-rounding BF16 fma (invalid PTX) is accepted without a diagnostic, while the FP16 equivalents are rejected."
else
  echo "RESULT: the pattern above differs from the one reported (see README)."
fi
