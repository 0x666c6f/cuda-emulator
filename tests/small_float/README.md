# Raw conversions and paired FP32 arithmetic

These optional headers follow the C-style functions in CUDA 13.5. Include only
the emulator headers when compiling for the CPU. They work with the installed
CMake target and stay outside API 1. No change to matrix operations or their
rounding modes is required.

| Header | Names | Formats |
|---|---:|---|
| `cuda_fp4.h` | 12 | E2M1 |
| `cuda_fp6.h` | 12 | E2M3, E3M2 |
| `cuda_fp8.h` | 32 | E4M3, E5M2, E8M0, UE5M3 |
| `fp32_pairs.h` | 12 | `__fadd2`, `__fmul2`, `__ffma2` with `_rn`, `_rz`, `_ru`, `_rd` |

The conversion names and types come from the corresponding CUDA headers.
As in CUDA 13.5, `cuda_fp4.h` includes `cuda_fp6.h`, which includes
`cuda_fp8.h`. The build of `specials.cpp` checks all 56 function types
with only the first of these headers.
The FP32 names come from `crt/sm_100_rt.h`. The conversion inputs are raw
FP16 and BF16 structs, float and double, and their two-lane counterparts.
E8M0 omits the half forms. X occupies the low nibble for FP4 or the low
byte for FP6 and FP8. Use valid enum members. GB10 ignores unused high
bits when expanding FP4 and FP6. See the [scalar FP4
class tests](../fp4_scalar/README.md) for E2M1 constructors and conversions.
These headers add no vector memory operations or PTX parsing. The existing emulator
layout of `float2` stays in effect.

## Installed include orders

Run `ctest --test-dir build -R '^small_includes_installed$' -V` after
building the package libraries. This CPU test installs to a temporary
directory and compiles one translation unit per ordered nonempty subset
of the three headers. It uses GNU C++17 and Python, with no CUDA toolkit.

The reference comes from separate name lookups and exact function type
checks with CUDA 13.5.79. Each row of `includes.csv` records a conversion
and its C++ function type. Each order column records the expected result,
`X` for an exact match and `-` for an absent name. For example, `84`
includes FP8 then FP4 and exposes all three groups. Including FP8 alone
exposes only the 32 FP8 functions.

Across 15 orders, 780 checks require exact types and 60 require absence.
For an absent name the test declares a variable that conflicts with any
function of that name. Every unmodified probe must compile. Controls in
the temporary installation break the FP4 to FP6 include, change a float
parameter to a const reference and expose an unexpected FP4 name through
FP8. Each must fail on the intended declaration.

## Rounding and special values

* FP4 and FP6 saturate and send either sign of NaN to positive maximum.
  All four rounding directions work, including signed underflow.
* Signed FP8 narrows to nearest even. Without saturation, overflow gives a
  signed NaN for E4M3 and signed infinity for E5M2. At 464 E4M3 still gives
  448. At 61,440 E5M2 overflows. Finite saturation gives 448 or 57,344 in
  magnitude. The CUDA host double conversion keeps the sign of a NaN and
  one payload bit for E5M2. Narrower source types give positive 0x7f.
* Both unsigned formats discard sign first. Downward rounding then equals
  truncation. E8M0 code zero means 2^-127 and nearest ties go up. UE5M3
  has a true zero and rounds nearest ties to even. Code 255 is NaN.
  UE5M3 codes 248 through 254 expand to infinity in FP16.
* Paired arithmetic performs two independent operations. Fused multiply-add
  rounds once. The FP32 comparison uses integer multiples of 2^-298.
  All comparisons include NaN bits. A match with a host header alone
  establishes no device behavior.

## Reproduce the comparisons

Build with testing enabled, then run `ctest --test-dir build -R '^small_' --output-on-failure`.
Except for `small_specials`, the tests use 65,536 cases each. Every 16-bit source occurs in each
lane. The wider sources include both signs of exact thresholds and their
adjacent encodings, the largest finite inputs, infinities, NaNs, subnormals
and signed zeros. Expansion probes pass every storage pattern, including
nonzero padding, to the conversion functions.
The Python references use independent tables and exact dyadic midpoints
or full integer arithmetic. The comparisons reject short and long output.

| Test | Output words | Coverage |
|---|---:|---|
| small_finite | 7,077,888 | FP4 and FP6 in four rounding modes, both expansion targets |
| small_expand | 917,504 | FP8 to raw half and BF16 where supported |
| small_narrow | 9,437,184 | Signed and unsigned FP8, with and without saturation |
| small_specials | 1,073,741,824 | All FP32 zero, subnormal, infinity and NaN encodings, scalar and paired |
| small_pairs | 1,572,864 | 12 paired operations, both lanes |

The four conversion tests check output lengths and SHA-256 digests in
[`gb10.json`](gb10.json), captured on GB10 with CUDA 13.5.79 for `sm_121a`.
Input digests cover the two generated stdin streams. The other two inputs
are index sequences in the probes. The paired arithmetic test remains a
separate integer-reference check.

`small_specials` enumerates 2^25 FP32 patterns in each lane. The second
lane reverses the order. Each of the 32 little-endian words per input
stores the scalar code in the low byte and the packed pair starting at
bit 8. To retain every bit without writing 4 GiB, the probe emits each
changed row preceded by its starting index, then the total row count.
Indices and count are 32-bit little-endian. The test also flips one bit
of the first scalar result and requires the digest check to reject it.

For an independent host implementation, compile each conversion probe
with the CUDA 13.5 include directory and no emulator include directory.
Run the following from this test directory with a fresh work directory
in `OUT` and the toolkit root in `CUDA`.

```sh
set -eu
for test in finite expand narrow specials; do
  g++ -O2 -std=c++17 -I"$CUDA/include" "$test.cpp" -o "$OUT/$test"
  python3 -IB check.py "$test" "$OUT/$test"
done
```

For a GB10 comparison, compile the four conversion sources (`.cu`) and
`capture.cu` with CUDA 13.5 and `nvcc -std=c++17 -arch=sm_121a -O3` instead.
Run the executable inside a serialized GPU job. Use the same `check.py`
invocation with part `pairs` for `capture.cu`. For a retained capture,
feed `finite.py --generate` or `narrow.py --generate` output to the matching
executable, save stdout and pass its filename to the matching Python
script. Expansion and specials take no input. Save their stdout and use
`sha256sum` on all four outputs to compare with `gb10.json`.
For paired arithmetic, run `samples.py`
into `in.bin`, use that file as stdin and run `reference.py` on the saved
output with `order` and `in.bin` in the working directory. Scripts print
digests by operation or parameter combination in source order.

The device probes call CUDA functions. CUDA 13.5 takes a software path for
UE5M3 on this target. These probes cannot establish a native instruction
for every form, memory ordering or throughput.
