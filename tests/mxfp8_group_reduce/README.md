# MXFP8 group reduction

With `BUILD_TESTING=ON` and `CUDA_EMULATOR_FIXTURES=ON`, build target
`mxfp8_group_reduce` and run `ctest -R '^mxfp8_group_reduce$' --output-on-failure`
from the build directory.

One block computes a row of a synthetic 8 × 1056 matrix times a BF16 vector.
Weights are row-major E4M3 bytes with one E8M0 byte per 32 weights. Threads
0 through 32 widen pairs of codes and use separate nearest-even FP32 products
and additions in ascending column order. Each thread scales its completed dot
once. After a block barrier, thread 0 sums all 33 partials in order, rounds
to BF16, adds a BF16 residual in FP32, and rounds again. The test compares
each partial, total and both BF16 words against independent closed forms.

The online convention here chooses the least power of two at least as large
as the group's maximum magnitude divided by 448, with a floor of 2^-126.
FP32 max divided by 448 is exactly 2396745 × 2^98, strictly between 2^119
and 2^120. The largest possible scale byte is therefore 120 + 127 = 247.
For the nonzero groups, multiplying the codes' values by the supplied scale
gives exact finite FP32 source weights. The largest unscaled magnitude in
each such group is in (224, 448], so selecting the scale again returns it.

| Changed rule | Row | Expected BF16 | Changed BF16 | Reason |
|---|---:|---|---|---|
| Scale each weight first | 0 | 7e20 | 7f80 | (160 × 7/4 − 240) × 2^120 stays finite after cancellation |
| Scale each weight first | 7 | fe60 | ff80 | (320 × (−7/4) + 448) × 2^119 exercises the adjacent scale |
| Reverse groups | 1 | 3f80 | 0000 | −2^25 + 1 rounds to −2^25 before cancellation |
| Reverse terms | 2 | 3700 | 0000 | −256 + 2^-17 rounds to −256 before cancellation |
| Omit rounding before residual | 4 | bd40 | bd4c | −4300/4096 rounds to −134/128 before adding one |

Rows 3, 5 and 6 check a BF16 subnormal, a negative E4M3 subnormal beside
the maximum finite code, and genuine positive overflow. Each wrong grid
must match its own prediction everywhere and change the listed final words.

Scope is finite synthetic inputs, default nearest-even FP32 with gradual
underflow, and this explicit scalar reduction. The launcher rejects scales
outside 1 through 247 and nonfinite BF16 operands. The finite pair primitive
rejects E4M3 NaNs. It does not validate arbitrary weight provenance, perform
online quantization, exercise a tensor instruction or certify GPU results.
