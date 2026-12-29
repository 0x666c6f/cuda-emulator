# Packed BF16 addition

The opt-in header models the two independent additions in
`add.rn.bf16x2`. CUDA Toolkit 13.0 describes nearest-even addition in
`cuda_bf16.h` under `__hadd2_rn`. The SM90 path in `cuda_bf16.hpp`
uses this instruction for `__internal_device_hadd2_rn`.

## Arithmetic

In each lane, a finite BF16 magnitude represents m times 2^(e−134).
For a normal operand, m includes the hidden bit and e is the biased
exponent. For a subnormal, m is the raw fraction and e is 1.

Sort by magnitude. For an exponent difference d below 10, the exact
unsigned numerator in the smaller operand's units is bounded by
255 × 512 + 255. This fits in 18 bits. Subtraction is nonnegative.
Normalize the result, stop at the smallest normal exponent, then use
the remainder and the low retained bit to break ties. At d of 10 or
more, the smaller operand is at most 255/1024 of the larger operand's
unit. The nearest midpoint can be as close as 1/4 unit just below a
power of two. Even there the larger operand survives unchanged.

The independent test adds expanded operands in binary32, then inspects
the low 16 bits. Through d = 9 every in-range sum is exact in binary32.
For larger d, the gap to the nearest BF16 midpoint is at least 1/1024
of a BF16 unit, larger than half a binary32 step. An overflow in
binary32 is already beyond the BF16 overflow midpoint. The oracle
checks for nearest rounding and gradual underflow before testing.
The integer implementation itself has no floating-point environment
dependency. The choice of 7fff for NaN is local to the emulator.

## Coverage

Build the `add_bf16x2` target and run `ctest -R '^add_bf16x2_values$'`.
The small-integer test uses the same operand construction as a packed
four-bit dequantization. Each lane adds 128 + code to −(128 + zero point).
All 4,096 pairs of codes and common zero points are compared with
ordinary integer subtraction. Swapping the two codes changes 3,840
answers. The other checks exercise all 65,536 encodings with fixed
partners in both orders, cancellation, neighboring magnitudes, signed
zero, infinity and NaNs. Fixed words are checked in four host rounding
modes.

The optional exhaustive comparison runs outside CTest. To check a
subset, pass an inclusive start and exclusive end for the low lane's
first operand. The second operand traverses all 65,536 encodings. Each
upper operand is a different odd affine permutation of the corresponding
lower operand modulo 65,536. The full range therefore covers all
4,294,967,296 ordered input pairs separately in each lane. It does not
enumerate every combination of two packed 32-bit registers.

```sh
"$OUT/add_bf16x2" 0 65536
```

These comparisons test the CPU implementation only. No device NaN
encoding or hardware timing is inferred.
