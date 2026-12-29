# Packed E4M3 through a full warp

## Reference and scope

The CUDA Toolkit 13.0 public header `cuda_fp8.hpp` gives the E4M3
constants and nearest-even handling at lines 138–146 and 175–229.
Lines 244–315, 368–426 and 472–544 show the three conversion forms,
the native branch for CUDA architecture 890 and above, and the fallback.

- `cvt.rn.satfinite.e4m3x2.f32` takes the high source first. CUDA
  float2 passes y then x. The low byte comes from x.
- `cvt.rn.satfinite.e4m3x2.f16x2` and `cvt.rn.f16x2.e4m3x2` keep the
  low and high elements in place. All arguments here are raw integers.
- E4M3 has no infinity. Both signs of zero survive. Code 01 is 2^-9,
  08 is 2^-6 and 7e is 448. At 464, nearest-even still selects 448.
  Larger magnitudes, including infinity, saturate to signed 448.
- NaNs stay NaNs. Local conventions select 7f on narrowing, 7fff on
  expansion and 7fffffff for a NaN in the existing tensor sum. Check
  class separately. No promise of device sign, payload, signaling,
  exception handling or physical instruction selection.

The synthetic CPU checks below include an independent integer reference.
The [raw conversion capture](../fp8_gb10/README.md) and the [composition
capture](#gb10-composition) cover separate operations.

## Conversion controls

The test constructs the two finite positive lattices in 2^-34 ticks
and compares integer distances to neighbors. The implementation uses
a significand shift and one rounding decision. The tick resolves the
immediate FP32 predecessor of the first zero midpoint. Tiny FP32 samples
below the grid round to zero even via binary16.

Test every FP16 pattern and every sampled FP32 word once in each
position beside an opposite-sign finite anchor. Per sign, FP32 covers
126 midpoint centers with offsets 0, ±1, ±4096 and ±4097, all 126
positive finite nonzero codes with offsets 0 and ±1, and 12 extra
magnitudes including zeros, subnormals, overflow around 464, infinity
and three NaNs. All offsets are steps in the FP32 magnitude word.

| Predicted disagreements per source word | FP16 / 65,536 | FP32 / 2,544 |
|---|---:|---:|
| Tie toward zero | 126 | 126 |
| Tie away from zero | 126 | 126 |
| Flush subnormal results | 7,934 | 138 |
| Drop negative zero | 5,121 | 8 |
| Produce NaN above 464 including infinity | 14,720 | 6 |
| Clamp NaN to finite | 2,046 | 6 |
| Round via binary16 | — | 504 |

These are alternative-rule counts evaluated in the test. Swapping the
two bytes changes all 131,072 FP16 pairs and all 5,088 FP32 pairs.
In FP16 the subnormal outputs span magnitudes 1401–237f inclusive,
zero spans 0000–1400, and overflow spans 5f41–7c00. In FP32 there are
3 + 6 × 7 + 3 midpoint probes and 7 × 3 code probes giving subnormal
results per sign. Each midpoint has an even FP16 encoding. Both
4096-step ties round to that midpoint in FP16, including at the first
power-of-two boundary where both spacings halve on the lower side.
Two samples on the odd-code side change per midpoint per sign.

For example, FP32 words 3f880001 and bf97ffff narrow to 39b9. The
half pair 3c40bcc0 lands on both ties and gives 38ba. FP32 words
3a800000 and ba800001 give 0081 at the zero boundary.

All 65,536 packed expansions are checked independently and narrowed
again. The 64,516 finite pairs must also agree with the existing
finite-only entry. Its NaN refusals stay in separate tests. There are
1,020 NaN pairs, 65,278 changes on swapped expansion (254 unique
finite matches plus four NaN matches), and 511 nonidentity returns
from canonicalizing either occurrence of ff.

## Warp controls

Use both narrowing sources and selectors (0,0,0,0) and (3,1,3,3)
on each of two tiles. Nonselected scale bytes and lanes hold 255.
Row and column scale exponents cycle through −1, 0, 1. C runs from
1 through 128 in row-major order. Source elements go through the real
pair operations, two per register. A separate scatter by row or column
and K checks 128 A and 64 B registers per warp. Compute all 128 D words
from literal values in units of 2^-9, with an integer dot and exact
encoding on a 2^-20 grid. No emulator decoder or sum generates the
expectations.

For the dense tile all factors are multiples of 1/8 with magnitude at
most 2. Scaled products are multiples of 1/256 and the triangle bound
including C is 640. For the special tile the only finite contributions
are signed 448 and signed 2^-9 before scaling. The smallest grid after
scaling is 2^-11 and the magnitude stays below 1921. Both grids fit
within the existing alignment rule and 24 significant bits. A negative
signaling NaN in A row 5 and a quiet NaN in B column 6 each multiply
zero. Only their union of 23 outputs should be NaNs. This also covers
signed zeros, saturated infinities and the minimum subnormal in packed
registers. The eight original warps check 1,536 fragment words, 1,024 D words
and 92 NaN outputs. A ninth runs the common K permutation below through
the emulator, adding 192 fragment words and 128 D words.

Lane 0 starts with A0 = b040b939 and B0 = 403c38b9. At row 0,
column 0, the direct integer dot in eighths squared is 111. The
result is 1 + 111/256 = 3fb78000 in FP32 bits. Through half the dot
is 104. The following mathematical controls use the dense tile once.

| Alternative | First D at (0,0) | D differences / 128 |
|---|---|---:|
| Both inputs rounded via half | 3fb40000 | 126 |
| A only or B only, K xor 1 | 40968000 | 128 |
| A only or B only, K xor 16 | 3f630000 | 128 |
| Double product scale | 3fef0000 | 128 |
| Both inputs, K xor 1 | 3fb78000 | 0 |

An identical permutation of K in A and B preserves the dot. Swapping
adjacent bytes in both operands still changes all 192 fragment words.
Checking D alone would miss this error.

## GB10 composition

One NVIDIA GB10, compute capability 12.1, CUDA driver API and runtime
13000, nvcc 13.0.88, native sm_121a. Each of six full warps packs
the FP32 inputs in registers and passes those words to a single
block-scaled E4M3 matrix instruction. The kernel saves the same registers
alongside the result. It reads no CPU predictions.

[gb10.txt](gb10.txt) contains all 1,920 measured words, 32 lines per
case in lane order. Each line contains A0 through A3, B0 and B1, then
D0 through D3 in hexadecimal. Cases 0 and 1 are dense direct, 2 and 3
are exceptional direct, low selectors first in each pair. Cases 4 and 5
are dense controls at low selectors. In case 4 the device converts FP32
to half pairs first. The CPU uses the independently tabulated half bits.
Case 5 exchanges adjacent K positions in both FP32 operands before packing.

| Compared words | A | B | D |
|---|---:|---:|---:|
| Direct, both tiles and selectors | 512 | 256 | 512 |
| Two controls | 256 | 128 | 256 |
| Raw mismatches against CPU | 0 | 0 | 0 |
| NaN elements | 2 | 2 | 46 |
| NaN class mismatches | 0 | 0 | 0 |
| Different bits within NaNs | 0 | 0 | 0 |

Check each packed byte and each FP32 output for NaN separately. Both
NaN inputs narrowed to 7f and all observed NaN outputs were 7fffffff.
The test requires these bits for this sample. There is no general
payload, timing or other target claim. Three of the original half-input
CPU cases have no device record here.

| Device control vs case 0 | Changed A / 128 | Changed B / 64 | Changed D / 128 |
|---|---:|---:|---:|
| Via half | 80 | 56 | 126 |
| Common K xor 1 | 128 | 64 | 0 |

The first differences are in lane 0. A0 changes from b040b939 to
b040ba38 via half or 40b039b9 after the exchange. B0 changes from
403c38b9 to 403c38ba or 3c40b938 respectively. D0 changes from
3fb78000 to 3fb40000 via half. The exchange changes all 768 packed
bytes but preserves every D word.

Build target `e4m3x2_warp` and run CTest `^e4m3x2_warp$` to replay on
CPU. CMake does not compile or run [capture.cu](capture.cu). For an
authorized recapture from the source root, use a fresh private OUT and
set GPU_LOCK to the existing exclusive GPU lock. The toolkit must be
on PATH.

```sh
set -eu
umask 077
export TMPDIR="${OUT:?}/tmp" CUDA_CACHE_DISABLE=1 PYTHONDONTWRITEBYTECODE=1
mkdir -m 700 "$TMPDIR"
export TEMP="$TMPDIR" TMP="$TMPDIR"
private_tmp() {
  test "$(stat -c %u:%a "$TMPDIR")" = "$(id -u):700"
  test "$(realpath "$TMPDIR")" = "$TMPDIR"
  test "$(python3 -IB -c 'import tempfile; print(tempfile.gettempdir())')" = "$TMPDIR"
}
T=tests/e4m3x2
private_tmp
nvcc -std=c++17 -O2 -gencode arch=compute_121a,code=sm_121a -o "$OUT/capture" "$T/capture.cu"
private_tmp
cuobjdump --dump-sass "$OUT/capture" >"$OUT/capture.sass"
grep -E 'arch =|Function :|F2FP|QMMA' "$OUT/capture.sass"
private_tmp
(
  flock -x 9
  timeout 60s "$OUT/capture" >"$OUT/recapture.txt"
) 9<"${GPU_LOCK:?}"
cmp "$T/gb10.txt" "$OUT/recapture.txt"
```

Both kernel specializations contain twelve
`F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C` sites and one
`QMMA.SF.16832.F32.E4M3.E4M3.E8` site. The low-selector kernel
also has twelve predicated `F2FP.F16.F32.PACK_AB` and twelve
`F2FP.SATFINITE.E4M3.F16.UNPACK_B_MERGE_C` sites for case 4.
These are static disassembly counts.

Fixture SHA-256 `d34b55e7a0bf763726c10e41434ffd3d3f423fe9e3a445bf7684c4cb3300b25b`.
