# Packed E5M2 conversion checks

## NVIDIA source basis

The installed CUDA Toolkit 13.0 public headers establish these three forms.
They are references only. The CPU implementation uses unsigned integer
arithmetic and needs no CUDA headers.

- `cuda_fp8.h` lines 157–189, 235–299 and 346–371 describe the format
  selector, saturation, nearest-even conversions and packed half expansion.
- `cuda_fp8.hpp` lines 147–228 give the E5M2 bias, significand, boundaries
  and rounding. Lines 245–315 show `cvt.rn.satfinite.e5m2x2.f32`.
  CUDA float2 supplies y as the first instruction operand and x second,
  with y high and x low in the fallback. The emulator takes instruction order.
- Lines 319–427 and 469–544 cover half packing and expansion, including
  `cvt.rn.satfinite.e5m2x2.f16x2` and `cvt.rn.f16x2.e5m2x2`.
  The header selects these native paths at CUDA architecture 890 and above.
  See the [direct GB10 comparison](../fp8_gb10/README.md) for measured coverage.
- The FP32 fallback canonicalizes NaNs before widening to double. The
  half fallback routes through FP32. We choose positive quiet 7f on
  narrowing and 7fff on expansion. Tests check classification per element
  separately from those exact local choices. Avoid inferring device NaN
  sign, payload, signaling behavior or exception flags.

Finite E5M2 magnitudes have codes 00–7b. The smallest nonzero value is
2^-16 and the first normal is 2^-14. The maximum is 57344. Magnitude
7c means infinity and 7d–7f mean NaN. At the zero midpoint 2^-17 the
even result is signed zero. At 61440 a nonsaturating nearest-even result
would overflow, but this operation returns the signed maximum.

## Independent expectations

Enumerate the two finite positive lattices in integer units of 2^-41.
Find neighbors by binary search and compare distances. The production
path instead discards fraction bits once, retaining the full FP32
significand through the rounding decision. The tick unit resolves the
word immediately below the first midpoint. The four tiny FP32 inputs
per sign at or below minimum normal all round to zero even via half.
Larger out-of-range values are handled separately.

Use every half pattern and every sampled FP32 word once in each position.
Pair a nonnegative input with −2 and a negative input with +1. The
anchor therefore always produces a different byte, even beside a NaN.
The scalar counts below exclude these anchors.

| Alternative behavior | FP16 / 65,536 | FP32 / 2,278,880 |
|---|---:|---:|
| Break ties toward zero | 122 | 122 |
| Break ties away from zero | 124 | 124 |
| Flush subnormal outputs | 1,534 | 180,258 |
| Erase negative zero | 129 | 65,542 |
| Return infinity at rounded overflow | 258 | 12 |
| Clamp NaN to finite | 2,046 | 6 |
| First narrow FP32 to half | — | 1,105,920 |

The wrong-rule counts describe disagreements with the direct result,
not independent binaries. Swapping packed positions changes all
131,072 half pairs and all 4,557,760 FP32 pairs. The 123 midpoint
indices have 61 odd and 62 even lower codes, per sign. In half, positive
subnormal results occupy 0081–037f inclusive. Negative zero occupies
8000–8080 and positive rounded overflow occupies 7b80–7c00.

For each midpoint take the entire set of FP32 words rounding to that
midpoint in binary16, plus one word beyond each edge. Every midpoint is
an even half encoding, so both edge ties belong to it. The table gives
distances from the center in FP32 word steps, excluding the extra probes.

| Lower code | Below | Above | Via-half differences per midpoint per sign |
|---|---:|---:|---:|
| 0 | 65,536 | 32,768 | 32,768 |
| 1 | 16,384 | 16,384 | 16,384 |
| 2, 3 | 8,192 | 8,192 | 8,192 |
| 4–122 | 4,096 | 4,096 | 4,096 |

The first midpoint is a power of two. FP32 spacing below it is half
the spacing above it. At higher subnormal midpoints the half spacing
stays fixed while the FP32 spacing grows. For even lower codes only
the upper side changes through half, for odd ones only the lower side.
The test checks the difference predicate at every word. Per sign there
are 1,139,057 midpoint probes, three probes at each of 123 nonzero
finite codes, and 14 extra words including both overflow boundaries,
infinity and three NaNs. Subnormal outputs per sign total
32,769 + 32,771 + 16,387 + 8,193 + 9. Negative zero covers the
first center and 65,537 predecessors plus four tiny magnitudes.

| FP32 operands in instruction order | Direct | Intermediate half pair | Via half |
|---|---|---|---|
| 37000001 b7bfffff | 0181 | 00808180 | 0082 |
| 3f900001 bfafffff | 3dbd | 3c80bd80 | 3cbe |

Check all 65,536 packed expansions before narrowing them again.
A byte swap changes 65,250 expansions. The 250 non-NaN codes each
have one matching partner, and all six NaNs have six matching partners.
Clamping infinities on expansion changes 1,020 pairs. There are 3,036
pairs with at least one NaN. A round trip changes 3,535 pairs because
only 249 codes are preserved (248 signed finite codes and 7f).
For example fc80 expands to fc008000 and narrows to fb80.

## CPU validation

Build target `e5m2x2_values` and run the test of the same name.
The separate `fp8_gb10_words` test replays the hardware sample for
both formats. Neither test requires CUDA.
