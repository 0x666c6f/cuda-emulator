# Explicitly rounded inline PTX on GB10

[The translator](../tools/inline_ptx.py) accepts 168 spellings. A separate
[test generator](../tests/ptx_arithmetic/generate.py) enumerates the same set. The forms
come from [PTX ISA §9.7.3](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions)
and CUDA 13.5's `device_double_functions.hpp`. Here we report measurements on GB10 with
that toolkit. We compare raw registers including signs, signaling bits and NaN payloads.

## Forms and limits

R is `rn`, `rz`, `rm` or `rp`. Brackets mean an optional modifier in that position.
Each instruction runs on 262,144 rows in each of two panels.

| PTX | Spellings | Implementation and evidence |
|---|---:|---|
| `(add, sub, mul, fma, mad).R[.ftz][.sat].f32` | 80 | Integer significands. One rounding for fma and mad. Third operand, saturation and cancellation tested. |
| `(div, rcp, sqrt).R[.ftz].f32` | 24 | Integer division with sticky remainder, 1/x, or integer square root. Both signs of zero and infinity. |
| `(add, sub, mul, fma).R[.ftz].f32x2` | 32 | Two independent 32-bit lanes in a 64-bit register. Each lane traverses all 65,536 upper words. |
| `(add, sub, mul, fma, mad).R.f64` | 20 | Partial. Two independent layouts, six named refusals for conflicting NaNs, plus the 16 native calls below. |
| `(div, rcp, sqrt).R.f64` | 12 | Integer quotient, reciprocal and root. A third panel covers division with different NaN payloads. |

The pass uses [the integer rounding primitives](../emu/rounding.h) without altering the C++
intrinsics. An explicit rounding mode is mandatory. A multiply followed by an add is therefore
never contracted into a fused operation. A saturated NaN or negative result becomes +0, and a
positive result above one becomes one. Unsupported modes and combinations stop with the
instruction name. FP64 operations with ambiguous NaN payloads remain incomplete.

## What happens just below the first normal

Flushing subnormal operands is only the first step of `.ftz`. On 4,416 of 60,817,408
initial words, simply flushing a gradually rounded result left the first normal in place
where the hardware produced signed zero. A second device experiment tested the prediction
that the hardware rounds with 24 significant bits at the result exponent and *then* flushes.

Call the smallest normal N = 2^-126 and the spacing of FP32 subnormals U = 2^-149.
Immediately below N the spacing at full precision is U/2. For a magnitude below N the
round-to-nearest result is N when its distance from N is at most U/4, including the tie.
Rounding outward reaches N when the distance is strictly less than U/2.
Rounding toward zero always produces zero in that interval.

The dispatcher only needs to reconsider a gradual result of magnitude N. It recomputes
**twice the exact expression** using the same rounding mode. The unrounded product and
addend each gain one exponent step, or the numerator doubles for division. Doubling a
finite numerator at this threshold cannot overflow. The original result retains N
precisely when the doubled result reaches 2N in magnitude. An FP32 add or subtract has an
exact answer on the U grid. A nonzero FP32 square root cannot be this small.

[The independent fraction check](../tests/ptx_arithmetic/oracle.cpp) uses neither the
dispatcher nor floating-point arithmetic. For all 2^23 mantissas in the first normal
binade and both signs, let m be the 24-bit significand and t = floor((2^47 - 1)/m).
The product has distance (2^47 - m*t)/2^24 in units U. The fused operation doubles this
distance with a compensating addend. Division uses a distance 2^23/(m+1).
Each tuple records the sign and the first-normal bit of each result. A separate word
accumulates every other bit. Any set bit fails the test. Thus these 134,217,728 bytes
represent every result exactly, with no sampling or probabilistic reduction.

| Operation | Raw results | Mismatches | Would fail before rounding | Would fail after gradual rounding |
|---|---:|---:|---:|---:|
| mul | 67,108,864 | 0 | 17,446,706 | 10,962,340 |
| fma | 67,108,864 | 0 | 8,726,292 | 8,720,414 |
| mad | 67,108,864 | 0 | 8,726,292 | 8,720,414 |
| div | 67,108,864 | 0 | 0 | 16,777,218 |

Division in this sweep never falls closer than U/2. It rejects the gradual rule but
cannot by itself distinguish the first two rules. The sweep covers this construction.
The space of all operand combinations is much larger.

## Order matters when several FP64 operands are NaNs

Two CUDA binaries use the same 20 inline PTX operations with the same ordered operands.
One reads the structure normally. The other reads its three doubles through a pointer
to volatile memory. This fixes the load order and changed the machine instruction
operands. Both stored the same 5,242,880 results on the ordinary panel and on a second
panel where the signs and payloads coincide after quieting. For each panel, projecting
the emulator output onto dadd, dsub, dmul and fma in all four modes matched 4,194,304
native CUDA double results.

With distinct NaNs the two binaries disagreed on 3,670,016 of 5,242,880 results.
Per rounding mode this affected 131,072 each for add, sub and mul and 262,144 each
for fma and mad. The ordinary binary loaded the second operand first on this build,
and the volatile version loaded the first operand first. In both, DADD and DFMA used
the first loaded register as the first machine operand. A rule based on PTX source
order alone cannot predict both answers. The emulator stops with the full instruction
name if two input NaNs differ in sign or payload after quieting. Equal quieted words
remain valid. For div the dedicated conflicting-NaN panel also matched every output
in all four modes, including the first NaN's sign and payload.

## Reproduction

The [digest file](../tests/ptx_arithmetic/gb10.json) pins inputs, outputs, source and
generated statements. Use a fresh directory with CUDA 13.5 and a GB10. From the repository
root build the six capture binaries. The second block is the device stage.

```sh
set -eu
tests="$PWD/tests/ptx_arithmetic"
dest=$(mktemp -d)
cd "$dest"
python3 -IB "$tests/generate.py" .
build() {
  nvcc -std=c++17 -O3 -lineinfo -gencode arch=compute_121a,code=sm_121a -I. "$@"
}
build "$tests/arithmetic.cu" -o arithmetic
build -DNATIVE "$tests/arithmetic.cu" -o native
build -DCOMBINATION "$tests/arithmetic.cu" -o plain
build -DCOMBINATION -DLOAD_ORDER "$tests/arithmetic.cu" -o ordered
build -DQUOTIENT "$tests/arithmetic.cu" -o quotient
build "$tests/gap.cu" -o gap
for binary in plain ordered; do cuobjdump -sass "$binary" >"$binary.sass"; done
```

```sh
set -eu
for binary in arithmetic native plain ordered quotient; do
  "./$binary"
  "./$binary" --collision
  "./$binary" --equal
done
./gap
sha256sum *.in *.out
```

On the CPU, from a configured checkout with the emulator library built and fixtures enabled,
run `ctest --test-dir build -R inline_ptx_arithmetic --output-on-failure`.
The test checks the ordinary and equal-payload panels, projects each onto the two device
layouts and native calls, tests conflicting division inputs, replays the FTZ sweep, and
checks the independent fraction model. It also checks named refusals for ambiguous pairs.
Changing mul.rp to mul.rm changed 212,804 results. Removing saturation changed 202,861.
Replacing a fused operation with separate rounded operations changed 4,089. These controls
affect only disposable copies of the PTX.

See [default-rounding arithmetic](PTX_DEFAULT_ROUNDING.md) for unqualified add, subtract and multiply, the `--fmad-off` switch and where ptxas fuses them.
