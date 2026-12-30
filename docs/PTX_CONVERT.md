# Inline PTX precision conversions on GB10

[The inline pass](INLINE_PTX.md) accepts 236 spellings of `cvt` on 32- and 64-bit scalar values.
The [generator](../tests/ptx_convert/generate.py) names the complete set independently of the
translator. CTest fails if the two sets differ, or if any measured instruction is absent or repeated.
The operations use the existing integer [rounding code](../emu/rounding.h) and bit operations
in [the PTX dispatcher](../emu/ptx_inline.h). They neither depend on the host floating-point
environment nor call a host math library.

## Instruction coverage

In the table, `I` is one of `s32 u32 s64 u64`, `R` is one of `rn rz rm rp` and `Ri` adds
the integer-rounding suffix `i`. Brackets denote independently optional modifiers in the
order shown. Each row has a raw GB10 replay on 262,144 inputs per spelling.

| Operation | Count | Implementation and additional evidence |
|---|---:|---|
| `cvt.Ri[.ftz][.sat].I.f32` | 64 | Flush subnormal inputs if requested, use `rounding::integer` |
| `cvt.Ri[.sat].I.f64` | 32 | `integer`, including all four native destination families |
| `cvt.R[.ftz][.sat].f32.I` | 64 | `rounding::from`, FTZ cannot change an integer input or a nonzero result here |
| `cvt.R[.sat].f64.I` | 32 | `from`, including all four native source families |
| `cvt.Ri[.ftz][.sat].f32.f32` | 16 | `integral_value`, preserving the sign of a zero before saturation |
| `cvt.Ri[.sat].f64.f64` | 8 | `integral_value`, including quieting signaling NaNs |
| `cvt.R[.ftz][.sat].f32.f64` | 16 | `rounding::narrow` or `narrow_ftz`, full last-gap experiment below |
| `cvt[.ftz][.sat].f64.f32` | 4 | `widen`, all 16,777,214 FP32 NaN encodings and both infinities |

Each of the four rows parameterized by `I` expands over **four** integer types.
A destination integer is already clamped to range. An explicit `.sat` gives the same bits
for these inputs. Floating-point saturation maps negatives, negative zero and NaNs to +0,
and values greater than one to one. The spellings use the exact register classes
`r l f d`. Wrong classes, unsupported modifiers and incorrect arity fail by instruction name.

The corresponding [PTX ISA section](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
specifies rounding, flush-to-zero (FTZ) and saturation. The bit rules below describe
observations with CUDA 13.5 targeting GB10. They are not portability claims.

## Two observations at the precision boundary

**Widening NaNs.** Plain `cvt.f64.f32` keeps the sign and shifts the payload by 29 positions,
setting the quiet bit. For `cvt.ftz.f64.f32`, the device code contains an `FMUL.FTZ` by one
before the conversion. Every FP32 NaN becomes `0x7fffffffe0000000` in the FP64 register.
Keeping every payload would disagree on 16,777,212 inputs. Both infinities keep their signs.

**Narrowing close to zero.** Consider the interval above the largest FP32 subnormal through
the smallest normal, and its reflection below zero. There are exactly 2^30 FP64 magnitudes
here. Measure the distance `g` down from the upper endpoint in consecutive FP64 encodings,
a spacing of 2^-179 within this interval. When FTZ is requested, rounding as a 24-bit normal
at exponent -127 before dropping underflow matches every case. The scale of one rounding
step is 2^-150, half the FP32 subnormal spacing. The actual encoding tests use integers.

| Direction | Return the first normal magnitude | Positive inputs retained | Negative inputs retained |
|---|---|---:|---:|
| nearest, ties even | `g <= 2^28` | 268,435,457 | 268,435,457 |
| toward zero | `g == 0` | 1 | 1 |
| toward negative infinity | `g == 0` or negative and `g < 2^29` | 1 | 536,870,912 |
| toward positive infinity | `g == 0` or positive and `g < 2^29` | 536,870,912 | 1 |

Every other input in this interval becomes signed zero. Saturation is applied next.
The directed cases exclude the halfway value. A dense preliminary set of 524,288 signed
values rejected both competing implementations. Discarding all inputs below the minimum
normal missed 212,990 results. Rounding on the FP32 subnormal grid and then flushing the
result missed 147,454. The [oracle](../tests/ptx_convert/oracle.cpp) recomputes these
counts by splitting a significand into quotient and remainder.

## Captures and replay

* [convert.cu](../tests/ptx_convert/convert.cu) produces 85,983,232 raw 32-bit words. Its
  four panels cover high halfwords, midpoints and neighbors, signed integer boundaries,
  zeros, infinities, both types of NaN and seeded random inputs. A separate compilation
  with native CUDA calls produces 16,777,216 words on the **same bit inputs**. Projecting
  the raw PTX results into those 36 columns of typed calls matches every native byte.
  The functions are `double2int`, `double2uint`, `double2ll`, `double2ull`, `int2double`,
  `uint2double`, `ll2double`, `ull2double` and `float2double` in four rounding modes.
  This checks their generated PTX. It adds no CUDA C++ declarations.
* [edge.cu](../tests/ptx_convert/edge.cu) records the NaN experiment and the independent
  524,288-value boundary corpus. The scalar host replay runs the translated functions
  directly. Both sets are checked against the hardware digests and the integer oracle.
* [sweep.cu](../tests/ptx_convert/sweep.cu) covers **all 2,147,483,648** signed inputs of the
  last gap and eight instructions per input. The device saves the first and second tuples
  of each run of 4,096, and ORs the XOR of every remaining tuple against the second one.
  A nonzero word rejects the run. All 524,288 runs were valid, so the two tuples reconstruct
  all 17,179,869,184 words without loss. The integer oracle checks both ends of each constant
  interval by monotonicity. CTest checks the full recorded run data and translates the first,
  second, middle and last value of each run. The separate `--full` replay executes every
  input on the host as well. This full pass was used for the initial verification.
* Two wrong-instruction controls change the rounding direction of one FP64 to signed integer
  conversion and drop FTZ on FP32 to FP64. The checker detects 148,758 and 9,744 differing
  decisions and checks the exact set of affected bytes. A local FP64 register must work.
  Nine malformed or unsupported operations must abort by name.

For a new device capture, use an empty directory as the working directory. Set `tests` to
the absolute path of `tests/ptx_convert` in the checkout. Run the four binaries together
in an authorized GB10 correctness job.

```sh
python3 -IB "$tests/generate.py" .
for name in convert edge sweep; do
  nvcc -std=c++17 -O3 -lineinfo -gencode arch=compute_121a,code=sm_121a -I. "$tests/$name.cu" -o "$name"
done
nvcc -std=c++17 -O3 -lineinfo -gencode arch=compute_121a,code=sm_121a -DNATIVE -I. "$tests/convert.cu" -o native
./convert && ./native && ./edge && ./sweep
sha256sum *.in *.out
```

Compare with [gb10.json](../tests/ptx_convert/gb10.json). The CPU test requires no device.
From the checkout after a CMake build with fixtures enabled, run

```sh
ctest --test-dir build -R '^inline_ptx_convert$' --output-on-failure
python3 -IB tests/ptx_convert/check.py g++ build/libcuda_emulator_sim.a 3 --full
```
