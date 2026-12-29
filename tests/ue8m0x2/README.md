# Packed scale checks

## Source basis

The contract comes from the NVIDIA CUDA Toolkit 13.0 public include files.
No CUDA header is required to build the emulator.

- `cuda_fp8.h` lines 73–91 and 374–465 document the target guard and
  scaling-factor conversions. The guard includes family-specific targets
  in the 1200–1299 range with the architecture condition satisfied.
- `cuda_fp8.hpp` lines 548–628 and 698–766 show the packed BF16 and FP32
  instruction forms for RZ and RP with and without finite saturation.
  The float2 wrapper passes y before x in the instruction. Its fallback
  puts y high and x low. Our two arguments are in instruction order.
- Lines 816–878 show the reverse RN BF16 pair form and host canonical NaN.
  The only subnormal output is the minimum scale. There is no UE8M0 zero.
- CUDA 13.5 `cuda_fp8.h` lines 437–455 also describe nearest and downward
  CUDA helper behavior. In `cuda_fp8.hpp` lines 755–795 the nearest path
  uses a separate helper. We model only the nine packed instruction forms
  evidenced above. No minimum PTX version, generic target availability,
  assembler acceptance or hardware result is inferred.

The independent oracle searches 255 positive powers in unsigned magnitude
order. It handles NaNs and infinities before the search. For a finite
value between powers it chooses the predecessor for RZ and successor for
RP, clamping the low end to 00. At the high end RZ on a finite value
above 2^127 still gives fe. RP overflows there. Only overflow and infinity
change under saturation. Negative inputs follow the same magnitude rule.

## Conversion checks

Test every BF16 encoding, and both signs of each of the 255 FP32 powers
with its immediate neighbors plus ten further magnitudes per sign. The
extras include zero, minimum subnormal, a near-minimum scale, 1.5, a
large finite value, maximum finite, infinity and three NaNs. Each word
appears in both positions with anchors −1 and +2 under all four policies.
That gives 1,048,576 BF16 and 24,800 FP32 pair comparisons.

| Alternative | First positive FP32 difference | FP32 / 1,550 | BF16 / 65,536 |
|---|---|---:|---:|
| RZ instead of RP | 00400001 gives 00 instead of 01 | 1,026 | 64,642 |
| Same with saturation | 00400001 gives 00 instead of 01 | 1,020 | 64,388 |
| Saturate RZ | 7f800000 gives fe instead of ff | 2 | 2 |
| Saturate RP | 7f000001 gives fe instead of ff | 8 | 256 |
| Clamp NaN too | 7f800001 gives fe instead of ff | 6 | 254 |

Per sign, BF16 has 63 subnormals above 2^-127 and 254 × 127 inexact
normal magnitudes. Saturation hides 127 differences. FP32 has 254 lower
neighbors above the minimum, 255 upper neighbors and four other inexact
magnitudes above the minimum. Saturation hides three. The first BF16
witnesses are 0041 for direction, 7f80 for RZ saturation and 7f01 for RP
saturation. Signaling NaNs are raw words throughout.

Truncating to BF16 first loses all 255 upper neighbors and 00401234
per sign in RP. With saturation, the top neighbor no longer matters
but 7f800001 truncates to infinity, giving fe instead of ff. Both
controls differ on 512 of the 1,550 inputs. In source order the pair
bf800001,00400001 gives 8001 in RP and 7f00 in RZ. Reversing the RP
operands gives 0180.

Expand all 65,536 byte pairs, then narrow the results under all four
policies for 262,144 exact returns. Reversing positions changes 65,280
expansions (0001 gives 00400080, reversed 00800040). Treating 00 as
zero or ff as infinity each changes 511 expansions, first at 0000
and 00ff respectively. Expansion checks precede any round trip.

## Through the real warp entry

For row i and column j, let F = 2^((i mod 2) + (j mod 2)) and
C = 8i + j + 1. K=0 contributes 1 before scaling and K=63 contributes
2. The A pair is made from raw FP32, B from packed BF16. At even
indices, A has magnitudes just above 1 and exactly 4. B has exactly
4 and just above 1/2. Odd indices double both. Negative near-powers
ensure rounding uses magnitude. With both selectors at the low extreme
(0,0,0,0) or high extreme (2,1,2,3), all unused bytes are ff.

| Trial | RZ dot | RP dot | D[0,0] RZ / RP | D changed vs clean per warp |
|---|---|---|---|---:|
| Clean | 8F | 16F | 41100000 / 41880000 | 0 |
| Reverse only A | 17F | 20F | 41900000 / 41a80000 | 128 |
| Reverse only B | 32.5F | 34F | 42060000 / 420c0000 | 128 |
| Selected NaNs in row 0 and column 0 | elsewhere 8F | elsewhere 16F | 7fffffff / 7fffffff | 23 |
| −0 and −infinity in group 0, saturated | 1 + 4F | 1 + 8F | 40c00000 / 41200000 | 128 |
| Same, unsaturated | NaN | NaN | 7fffffff / 7fffffff | 128 |

Add C to each finite dot. For every changed frame the first D difference
is lane 0 register 0. First A and B pairs are 817f and 7e81 under RZ,
8180 and 7f81 under RP. Reversal exchanges the two bytes of just that
operand. In low selectors the first supplying lanes are 0 and 0, in high
selectors 2 and 3. Check every scale register including unused lanes.
The selected ff behavior and the FP32 NaN bits above belong to the
existing CPU MMA implementation. This test makes no hardware claim.

Two MMA modes × two selector extremes × four conversion policies × five
trials give 80 warps. Expect 5,120 scale registers and 10,240 outputs.
Against the corresponding clean frames, expect 16 × (3 × 128 + 23)
= 6,512 changed outputs including 16 × 23 + 8 × 128 = 1,392 NaNs.
All finite results are small exact multiples of 1/2. Agreement here
cannot distinguish the two accumulation rules.

## Replay and capture

Build target `ue8m0x2_values`. Its namesake CTest runs the independent
power search and the warp controls. The `ue8m0x2_gb10` CTest checks
the raw output of `--words` against three fixed SHA-256 digests in
[replay.py](replay.py). Both tests run on CPU without CUDA.

The capture uses [the same ordered inputs](vectors.h). Each magnitude
appears first high then low next to −1, then high and low next to +2.
FP32 precedes BF16. Each pair produces four zero-extended little-endian
32-bit words in RZ, RP, saturated RZ and saturated RP order. Expansion
follows in ascending input order with one 32-bit word per input.
The file contains 4,555,648 bytes. The digests include NaN bits.

For a direct comparison, use a private build directory OUT, a private
TMPDIR and the existing GPU lock. The manual capture contains no emulator
implementation. It requires a GB10 and is never run by CMake.

```sh
set -eu
export CUDA_CACHE_DISABLE=1
T=tests/ue8m0x2
nvcc -std=c++17 -O2 -gencode arch=compute_121a,code=sm_121a -o "$OUT/scales" "$T/capture.cu"
cuobjdump --dump-sass "$OUT/scales" | grep F2FP
(
  flock -x 9
  timeout 60s "$OUT/scales" >"$OUT/device.bin"
) 9<"${GPU_LOCK:?}"
"$OUT/ue8m0x2_values" --words >"$OUT/host.bin"
cmp "$OUT/host.bin" "$OUT/device.bin"
python3 -IB "$T/replay.py" --capture "$OUT/device.bin"
```
