# Three FP32 approximations with flush to zero

Include `approx_ftz.h` explicitly. The three functions take and return a float.
The three names in `emu` use the GB10 integer operations from
`approx_unit.h`. They require no runtime capture or setup. Each operation
selects a segment by the high bits of a reduced argument. Its coefficients
weight the constant, linear and quadratic terms. The quadratic term omits
low product columns before summation. The final conversion cuts toward
zero. Reciprocal square root selects separate segments for odd and even
exponents. EX2 complements negative nonzero fractions.

The same three names under `emu::portable_approx` retain the original
portable results for comparison. The error analysis below applies to
that reference. The [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)
sections 9.7.3.13, 9.7.3.16 and 9.7.3.21 specify accuracy and exceptional values.
A unit in the last place (ULP) measures the spacing between adjacent results.

| Helper in emu | PTX form | Accuracy target | Portable choice |
|---|---|---|---|
| `rcp_approx_ftz` | `rcp.approx.ftz.f32` | 1 ULP | Existing integer division, nearest even |
| `rsqrt_approx_ftz` | `rsqrt.approx.ftz.f32` | Relative error ≤ 2^−22.9 on positive normal inputs | Nearest by integer midpoint comparison |
| `ex2_approx_ftz` | `ex2.approx.ftz.f32` | 2 ULP | Fixed-point exponential within one step of nearest |

Inputs and outputs below the normal range flush to zero with the sign retained.
Both reciprocal operations map ±0 to ±infinity. Reciprocal maps ±infinity to ±0.
Reciprocal square root maps positive infinity to +0 and negative nonzero inputs
after flushing to NaN. Exponential maps either zero to 1, negative infinity to
+0 and positive infinity to positive infinity. The captured GB10 NaN word is `7fffffff`.

These are explicit C++ operations outside API 1. They do not execute inline
assembly, simulate flags, support other suffixes or select a device implicitly.
No model weights or GPU are needed for portable results.

## Error bounds

For reciprocal square root, write a positive normal input as m · 2^(e−23)
with e even. Shift m once when necessary. In output units of 2^(−24−e/2),
the desired value is sqrt(2^71/m). Compare squared integer candidates against
2^71 and test the final half step using (2r+1)^2 · m versus 2^73. The latter
cannot tie because of the odd factor. The rounded significand may carry.
The relative error is at most 2^−24.

For the exponential, magnitudes below 2^−26 round to 1. The next input below
−126 already produces a subnormal result and the first input at or above 128
overflows. For the rest, split x exactly as k+f with integer k and 0 ≤ f < 1.
Compute 2^f with a degree 15 Taylor polynomial in f. The coefficient of f^i is
the nearest integer to 2^62 · ln(2)^i / i!, scaled down by 2^62. Horner products
use 128 bits. The remainder is at most 2 · 0.7^16 / 16!. Coefficient rounding
and 15 truncated products add at most 23 · 2^−62 since f < 1. Their sum with the
remainder is below 2^−50. The final rounding can therefore differ from correctly
rounded binary32 by at most one step. The implementation uses no host transcendental
functions.

## CPU checks

From the repository root with GNU C++17 and Python 3.9 or later, run

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target approx_ftz approx_replay approx_gb10 -j 2
ctest --test-dir build -R '^approx_ftz_' --output-on-failure
python3 -IB tests/bf16_relu2/check.py
g++ -std=c++17 -O3 -ffp-contract=off -Iemu tests/approx_ftz/sweep.cpp -o build/sweep
for i in 0 1 2 3 4 5 6 7; do build/sweep "$i" || exit 1; done
```

The portable test decodes 26,604 inputs exactly and independently rounds 90-digit
Decimal results to the binary32 grid. It checks all three operations in four
host rounding modes. Under nearest rounding it also checks the two correction
sequences for 21,988 reciprocals and 10,994 square roots on sampled magnitudes
from 2^−60 to 2^100. These counts do not prove that the corrections always
give nearest results. The separate BF16 fixture checks the uncorrected exponential
and reciprocal together in the clamped activation at both store alignments.

The manual sweep compares 553,648,128 exponential inputs of both signs with
magnitudes in [2^−26, 128), all 8,388,608 reciprocal significands in [1,2) and
16,777,216 reciprocal square root inputs in [1,4) against binary64 math rounded
to binary32. Library math is diagnostic. For `3b429d37`, the true exponential
is about 9.6851 · 10^−17 above the binary32 midpoint. Binary64 can land on the
midpoint and round again to `3f804384`. The higher precision test requires
`3f804385`.

| Fault injected separately | First input | Correct word | Faulty word |
|---|---|---|---|
| Keep subnormal reciprocal input | 00234604 | 7f800000 | 7f683e0a |
| Keep subnormal reciprocal output | 7e800001 | 00000000 | 007fffff |
| Drop reciprocal square root zero sign | 80000000 | ff800000 | 7f800000 |
| Raise reciprocal square root exponent | 00800000 | 5f000000 | 5f800000 |
| Truncate reciprocal square root | 00800000 | 5f000000 | 5effffff |
| Flush exponential at −126 | c2fc0000 | 00800000 | 00000000 |
| Truncate exponential | 33b90912 | 3f800001 | 3f800000 |
| Skip negative fraction complement | b2800000 | 3f800000 | 3f000000 |

## Captured GB10 results for every binary32 encoding

Use `emu::Gb10ApproxFtz` from `gb10_approx_ftz.h` for the measured path.
Decompress `gb10.xz` with XZ and pass the 8 MiB result to `load(bytes, size)`.
After a successful load the object owns 12 MiB of decoded blocks. Release
the input buffer. Call `lookup(input_word, op, result_word)` on raw uint32_t
words with 0 for EX2, 1 for RCP or 2 for RSQ. Check both return values.
A failed load clears the table. An invalid operation or absent table returns
false without writing an output. There is no implicit choice of device.

One GB10 capture of the three exact PTX forms above produced 2,315,280,384
bytes with SHA-256 `2dd79f2b1ff7bda94cc5f79cca5db56739cac79b8a8ad6f6b94569ed00ba68bd`.
The portable results differed on 189,046,180 EX2 words, 558,695,088 RCP words
and 461,534,510 RSQ words. The measured path matched all 12,884,901,888 raw
outputs including NaN bits. No other hardware or compiler sequences are implied.

Four tables store EX2, RCP and RSQ on [1,2) and RSQ on [2,4). The first
step is zero. Each following two-bit step is the absolute change from the
previous result, packed low bits first. Each decoded block stores a base and
two bit masks for 31 steps. Counting each mask's bits up to the requested
index recovers the offset. RCP and RSQ translate exponents. EX2 indexes with
the fractional part of the magnitude truncated to 23 fractional bits. For
negative nonintegers on this grid it complements the index. The endpoint
and exceptional cases are handled separately.

CTest compares 39,829,504 arithmetic results directly with the recorded
reference. This includes every fraction in [1,2) for all operations and
[2,4) for reciprocal square root. For every other sign and exponent,
it checks both ends of each 4,096-word interval. The full arithmetic
comparison below covers all 2^32 inputs of each operation.

CTest separately visits every encoding in the compact reference and
compares 1,536 digests from the original capture. Each digest starts at 14695981039346656037 and successively XORs a
whole result word and multiplies by 1099511628211 modulo 2^64. Each line
of `gb10.txt` gives the three operations for one sign and exponent bin in
ascending order. To compare every word directly and independently regenerate
both fixtures from the original stream, use fresh output names and run

```sh
python3 -IB tests/approx_ftz/gb10.py build/approx_gb10 build/words.bin
g++ -std=c++17 -O3 -Iemu tests/approx_ftz/pack.cpp -o build/pack
build/pack build/words.bin build/columns.txt > build/steps.bin
cmp build/columns.txt tests/approx_ftz/gb10.txt
xz -dc tests/approx_ftz/gb10.xz | cmp - build/steps.bin
```

## Optional full capture

Portable values can differ from a GPU even on ordinary inputs. The separate
`approx_capture.h` header exposes `emu::ApproxFtzCapture` for direct lookup of
all three results for any binary32 encoding. Call `load(bytes, size)` once on
an immutable buffer and keep the bytes alive. Check the return value of each
call. `lookup(input_word, op, result_word)` takes 0 for EX2, 1 for RCP and
2 for RSQ. On failure it returns false and leaves the output unchanged.
A failed load invalidates the view. No portable fallback is used.

The optional producer requires a single visible GB10. Use a fresh output name
and run the producer through the GPU queue. Keep the capture outside source control. The uncompressed payload could reach 48 GiB.

```sh
nvcc -std=c++17 -O2 -gencode arch=compute_121a,code=sm_121a tests/approx_ftz/capture.cu -o build/capture
cuobjdump --dump-sass build/capture | grep MUFU
gpuq run --class gate --owner "$USER" --name approx-ftz -- sh -ec 'set -C
build/capture > build/words.partial
mv -n build/words.partial build/words.bin'
sha256sum build/words.bin
g++ -std=c++17 -O3 -ffp-contract=off -Iemu tests/approx_ftz/compare.cpp -o build/compare
for i in 0 1 2 3 4 5 6 7; do build/compare build/words.bin "$i" || exit 1; done
```

Each record starts with four little-endian 32-bit integers. They encode the
sign and exponent bin, operation, kind and parameter. Bins 127 and 128 come
first, then all others in ascending order. Each bin contains operations 0, 1
and 2. Kind 2 stores 2^23 raw words in fraction order and repeats the first in
the parameter. Kind 0 repeats the parameter. Kind 1 adds the parameter modulo
2^32 to the corresponding word of bin 127 for odd bins or 128 for even bins.
The device checks every word before using either shortcut. Only raw records
are allowed for the two reference bins.

The synthetic format test uses eight fractions per bin for 12,288 lookups and
rejects seven damaged streams. Structural validation cannot detect arbitrary
payload changes. Preserve the digest and provenance separately. The optional
comparison reports unequal words, NaN pairs and NaN class changes separately.
The eight shards compare all three arithmetic helpers with the original
stream. A malformed capture, execution failure or any difference, including
a changed NaN payload, gives a nonzero exit status.
