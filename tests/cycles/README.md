# Division and trigonometry in cycles

Include `gb10_math.h` outside API 1. Before calling the measured functions,
decompress `tests/cycles/cycles.xz` and `tests/approx_ftz/gb10.xz` with XZ.
On the host thread running the emulator, call
`emu::Gb10Math::local().load(cycles, cycles_size, steps, steps_size)`
on the two byte buffers in that order. Check that it returns true. The
thread owns the decoded data and the buffers can be released. A failed
reload invalidates the previous tables. A measured call without valid
tables stops the emulator.

* `fdividef` and `fdivide` use round-to-nearest-even FP32 and FP64 division.
  Neither needs tables. The build uses default precision, without fast math.
* `__fdividef` multiplies by a measured approximate reciprocal. When the
  divisor magnitude is below the smallest positive normal, the instruction
  sequence scales both inputs by 2^24 first. Of 262,144 pairs, 70,103
  gave a different FP32 word from `fdividef`.
* `__sin2pif`, `__cos2pif` and `__sincos2pif` take cycles. Truncate the
  magnitude to 25 fractional bits and use the low 25 bits for one period.
  A quarter-period shift gives cosine. For the second and fourth quarters
  complement the 23-bit table index. The third and fourth quarters change
  sign, including at zero. Negative inputs also change the sign of sine.
  Nonfinite inputs give `7fffffff`. This is a reconstruction of one GB10
  capture, with no interpolation or host trigonometry.

## Checks

Build the `gb10_cycles` target and run
`ctest --test-dir build -R '^gb10_cycles$' --output-on-failure`.
The measurement compared the paired call with separate device calls for
all 2^32 binary32 inputs. Both sets agreed. The CPU implementation matched
all 8,589,934,592 sine and cosine words directly. CTest repeats the sweep
using the per-column digests in `gb10.txt` and compares both output pointers.
The hashes use the same whole-word recurrence as the [other measured
operations](../approx_ftz/README.md).

The division comparison covers the first 262,144 rows of the rounding
corpus with extra denominator cases around 2^-126 and 2^126. CTest compares the first 12,288 results directly and checks
the digest of all 786,432 results, including the NaN bits. These are sample
results for division, not a proof over all pairs.

## Reproduce the CUDA 13.5 measurement

Use a fresh build directory on a GB10. The full stream stays outside the
repository. Run the following from the repository root.

```sh
nvcc -std=c++17 -O3 -Xcompiler=-ffp-contract=off -arch=sm_121a tests/cycles/device.cu -o build/measure
gpuq run --class gate --owner "$USER" --name cuda-cycles-div -- sh -ec 'set -C
cd build
./measure >cycles.bin'
sha256sum build/cycles.bin build/divide.bin
g++ -std=c++17 -O3 tests/cycles/pack.cpp -o build/pack
build/pack build/cycles.bin build/columns.txt > build/steps.bin
cmp build/columns.txt tests/cycles/gb10.txt
xz -dc tests/cycles/cycles.xz | cmp - build/steps.bin
xz -dc tests/cycles/cycles.xz tests/approx_ftz/gb10.xz | build/gb10_cycles tests/cycles/gb10.txt divide > build/divide.cpu
cmp build/divide.bin build/divide.cpu
xz -dc tests/cycles/edges.xz | cmp -n 98304 - build/divide.bin
```

The measured stream has SHA-256
`8c72d1a04c97fd633c16b43e40aa58859f980d02e55277a3831f61d3c17b1830`.
It stores raw columns or a constant checked across the entire column.
The first quarter wave is the sign-flipped cosine for exponent field 125.
The packer also checks the reflected sine column. It writes zigzag-encoded
word differences as unsigned base-128 integers before XZ compression.

## Related FP32 pair checks

The `small_pairs` test also checks the 12 functions in `fp32_pairs.h` against
the GB10. The fixture in `tests/small_float/golden.txt` stores a SHA-256
per call, with the two little-endian FP32 words in x, y order for each of
65,536 inputs. Run the [pair capture](../small_float/README.md) to reproduce
the stream. Each row has twelve eight-byte pairs in the order listed in
`tests/small_float/order`. The independent integer reference is still run.
