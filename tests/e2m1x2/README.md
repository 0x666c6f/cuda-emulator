# FP32 pairs through one MXFP4 warp

The composition test compares the actual bytes entering the warp as well as
each accumulator word. Swapping both inputs of every pair on both sides
preserves the whole matrix product in this exact domain. It corrupts **all
768 packed bytes**. A check of D alone cannot detect that mistake.

## Input and expected layout

Each pair is shown in PTX source order (odd K, even K). In the register the
even value is in the low nibble. Each raw word is one FP32 step from a
binary16-exact midpoint. The last column predicts the deliberately wrong
route through binary16, using the existing packed half conversion.

| Operand and K range | FP32 pair | Direct byte | Via half |
|---|---|---|---|
| A 0–31 | 3e800001 bf3fffff | 19 | 0a |
| A 32–63 | 40a00001 c05fffff | 7d | 6e |
| B 0–31 | 40200001 3fa00001 | 53 | 42 |
| B 32–63 | 3fa00001 3e800001 | 31 | 20 |

In each group, negate both values of pair (row + 2) mod 16 for A and
pair 2 × column + 1 for B. This toggles 88 hex in that byte, including
the signs of any rounded zeros. Each row or column has a different marker.
The oracle uses literal predicted codes, scatters logical elements into
registers, and computes D from row-major A and B in integer half units.
It never decodes the caller's packed words.

For lane t let q = floor(t / 4) and s = t mod 4. In group h, K starts
at 32h + 8s. A registers 2h and 2h+1 hold rows q and q+8. B register h
holds column q. D register r covers row q + 8 floor(r / 2), column
2s + (r mod 2). C[i,j] = 8i + j + 1.

Use scale exponents (i mod 3) + h for A and (j mod 2) + 1 − 2h for B.
Add 127 for the stored UE8M0 byte. Use selectors (0,0,0,0) and (2,1,2,3)
in byte-A, thread-A, byte-B, thread-B order. Every ignored byte is ff.
For row and column zero the first selected scale registers are:

| Selectors | SA lane and clean → reversed | SB lane and clean → reversed |
|---|---|---|
| Low | 0, ffff807f → ffff7f80 | 0, ffff7e80 → ffff807e |
| High | 2, 807fffff → 7f80ffff | 3, 7e80ffff → 807effff |

## Predictions per mode and selector combination

First A and B differences are at lane 0 register 0 of each changed bank.
The clean words are 19911919 and 5353db53. The table gives their replacements.
Counts are changed 32-bit words out of 128 A, 64 B, 32 SA, 32 SB and
128 D. All 128 C words stay fixed. For full D changes, the first is lane 0
register 0, from 42da0000 (109). A dash indicates no difference.

| Control | A0 | B0 | A/B/SA/SB | D count | First new D |
|---|---|---|---|---:|---|
| Half A | 0a820a0a | - | 128/0/0/0 | 128 | 41500000 |
| Half B | - | 4242ca42 | 0/64/0/0 | 128 | 42aa0000 |
| Half both | 0a820a0a | 4242ca42 | 128/64/0/0 | 128 | 41c80000 |
| Nibbles A | 91199191 | - | 128/0/0/0 | 128 | c20c0000 |
| Nibbles B | - | 3535bd35 | 0/64/0/0 | 128 | c20c0000 |
| Nibbles both | 91199191 | 3535bd35 | 128/64/0/0 | 0 | - |
| K groups A | 7df57d7d | - | 128/0/0/0 | 128 | 43a58000 |
| K groups B | - | 3131b931 | 0/64/0/0 | 128 | 432f0000 |
| Scale bytes A | - | - | 0/0/16/0 | 128 | 42a40000 |
| Scale bytes B | - | - | 0/0/0/8 | 128 | 43b6c000 |
| Both groups and both scales | 7df57d7d | 3131b931 | 128/64/16/8 | 0 | - |
| K xor 8 on A | 19191919 | - | 64/0/0/0 | 16 | 43dd0000 |
| K xor 8 on B | - | 53535353 | 0/32/0/0 | 16 | 43dd0000 |
| K xor 8 on both | 19191919 | 53535353 | 64/32/0/0 | 0 | - |

For a hand check, the two unmarked pair dots are 3/4 and 15/2. Their
scale multipliers at (0,0) are 2 and 1. In either group the markers
are distinct there, giving 14 positive and two negative contributions.
Hence D = 1 + 12 × 9. Via half on A only the dots become −3/2 and 4,
giving 1 + 12 × 1. Via half on B alone gives 1 + 12 × 7, and both
give 1 + 12 × 2. Swapping either operand's nibbles gives the same
D everywhere, so only the checked inputs distinguish the side.

More generally, multiply the scaled pair sum at (0,0) by
2^((i mod 3) + (j mod 2)) and by 16 for coincident markers or 12
otherwise, then add C. Moving one side by K xor 8 moves each marker
by four pairs. Eight original coincidences disappear and eight new ones
appear. In lane-major register order the first change is lane 4 register
1, (i,j) = (1,1), from 586 (44128000) to 442 (43dd0000). Moving both
sides preserves all coincidences. Each moved marker changes two words
per group, explaining the 64 and 32 word counts.

## Coverage and limits

One clean frame and 14 controls, two modes and two selector extremes give
60 single-warp launches. Expect 11,520 packed words, 3,840 scale words,
7,680 C and 7,680 D, all compared exactly. Of 46,080 packed bytes,
39,936 come from the FP32 function and 6,144 from the half controls.
Expect 4,736 D differences relative to clean across the 56 control frames,
and zero differences against each frame's own prediction.

All scaled products are multiples of 1/8. Even the conservative absolute
bound (128 + 64 × 36 × 32) × 8 is below 2^24, so all intermediate sums
are exact in either mode. This cannot identify the rounding mode by D.
The half shortcut is valid only for the listed inputs and sign changes.
These checks cover selected permutations, not all possible K permutations,
all selectors, arbitrary FP32 values or device behavior.

## Focused CPU validation

After configuring CMake with testing enabled, run the three CPU tests.
The first checks the binary16 pairs and expansions, the second checks
direct FP32 conversion and the third exercises the warp.

```sh
cmake --build "$OUT" --target e2m1x2_values e2m1x2_f32 e2m1x2_mxf4
ctest --test-dir "$OUT" -V --no-tests=error -R '^e2m1x2_'
```
