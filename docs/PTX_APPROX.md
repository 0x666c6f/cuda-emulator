# Approximate PTX with the GB10's exact result bits

An approximate operation has a specific set of output bits on the measured device.
The [PTX specification](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions)
gives the instruction contracts. Error bounds alone do not identify those bits.
This study uses one NVIDIA GB10 with CUDA 13.5, `sm_121a` and PTX 9.5.
Other architectures and toolkits can differ. This is a functional test. No execution
time or cache behavior is modeled.

## Instruction coverage

Each spelling below occurs in [the paired panel and holdout](../tests/ptx_approx/approx.cu).
Braces mean an optional modifier. Each packed form uses two 16-bit lanes. Rows below
describe the implementation in `emu/ptx_inline.h` and the additional evidence for it.
The 32 distinct approximate or full-range instructions include the three original
flush-to-zero forms of `ex2`, `rcp` and `rsqrt`. Two explicit `div.rn` forms are
native-call controls. Unlisted modifiers, incorrect arities and wrong operand
widths stop with the instruction name.

| PTX | Measured operation | Additional evidence |
| --- | --- | --- |
| `sin.approx{.ftz}.f32`, `cos.approx{.ftz}.f32` | Cut radians to turns, then evaluate the existing integer wave. The subnormal range already falls below its phase resolution. | Native `__sinf` and `__cosf` in both compiler modes. |
| `sin.approx.2pi.ftz.f32`, `cos.approx.2pi.ftz.f32` | Direct turns, skipping the multiply by the reciprocal of 2π. | `__sin2pif`, `__cos2pif` and both outputs of `__sincos2pif`. Replacing turns by radians changed 276,483 sine results. |
| `lg2.approx{.ftz}.f32` | The ordinary form scales small inputs by 2²⁴ and subtracts 24 afterward. | Native `__log2f`, both modes. |
| `ex2.approx{.ftz}.f32` | Below −126 the ordinary form squares the unit's output at half the exponent. | Both sides of the normal boundary, overflow and NaNs. |
| `tanh.approx.f32` | Integer unit with the original input word. | Native `__tanhf` including both signs of subnormal inputs. |
| `rcp.approx{.ftz}.f32` | The ordinary form multiplies the input and result by 2²⁴ below the normal range or by ¼ above 2¹²⁶. | Directed threshold crossings and signed zero. |
| `rsqrt.approx{.ftz}.f32` | The ordinary form scales a small input by 2²⁴ and the output by 2¹². | Native `rsqrtf`, both modes. |
| `sqrt.approx{.ftz}.f32` | 128 integer parabolas plus exponent scaling, derived below. | Both forms, every one of the 2³² input words. Dropping FTZ changed 82,369 words in the first panel. |
| `div.approx{.ftz}.f32`, `div.full{.ftz}.f32` | Scale both operands, take the unit reciprocal, then multiply. Only `full` scales large denominators by ¼. Subnormal denominators in the ordinary form scale by 2²⁴. | Native `__fdividef` and `fdividef`. Losing the range correction changed 69,860 answers in the first panel. |
| `rcp.approx.ftz.f64`, `rsqrt.approx.ftz.f64` | Rebase the upper word, cut three extra fraction bits from the FP32 unit, restore exponent. The low output word is zero. | All 2³² high words with varied low words and a separate collision sweep. |
| `rsqrt.approx.f64` | Refine the previous high-word seed in double precision as described below. | Dense double inputs, including subnormal and signaling-NaN cases. |
| `tanh.approx.f16`, `tanh.approx.f16x2`, `tanh.approx.bf16`, `tanh.approx.bf16x2` | Exact expansion, integer unit, then truncation to the destination format. | Every 16-bit encoding, both lanes, 16 permutations. |
| `ex2.approx.f16`, `ex2.approx.f16x2`, `ex2.approx.ftz.bf16`, `ex2.approx.ftz.bf16x2` | Truncate the unit's exponential, with gradual FP16 underflow and overflow to infinity. | Every 16-bit encoding. Nearest rounding missed 19,415 FP16 and 3,496 BF16 results. |

The two panels contain 77,594,624 output words, including 64-bit results stored
as high word then low word. The same calls through CUDA functions add 46,137,344
words in two compiler modes. `fdividef` compiles to `div.rn{.ftz}.f32` here.
`__fdividef` compiles to `div.approx{.ftz}.f32`. These differ on 234,111 of the
first panel's 1,048,576 inputs with subnormals retained. The [projection check](../tests/ptx_approx/validate.cpp)
compares both native output streams with the corresponding columns of the raw PTX.
These results cover PTX only. They do not add any CUDA C++ declaration.

## From root outputs to the model

For a finite positive input normalized to `(1 + fraction / 2^23) * 2^e`, retain
the parity of `e` and the first six bits of the fraction. These choose one of
128 segments. Let `j` be the remaining 17 bits and `Q(j)` the sum of products
of bits in the integer square, omitting columns below bit 19 before carries.
Combine symmetric off-diagonal terms first. The fitted significand, including
the hidden bit, is

```text
(c0 + c1 * j + c2 * Q(j)) >> 17
```

Restore the exponent `floor(e / 2)`. Normalize positive subnormal inputs first
unless FTZ is selected. Negative normal inputs, negative infinity and NaNs
produce `0x7fffffff`. Both signs of zero survive, including a flushed negative
subnormal. A correctly rounded square root missed 86,725 results on the first
panel for the ordinary approximate form. A final multiply by the approximate
reciprocal square root also failed.

[The independent integer recovery](../tests/ptx_approx/fit.cpp) reads the answers
for all inputs in [1, 4). Each answer gives a closed interval of width 131,071 for
the polynomial before truncation. Differences at indices 0, 65,536 and 131,071
bound both slopes by a two-by-two linear system. For every integer pair in those
bounds, intersect the intervals on the constant across the whole segment.
There is exactly one triple per segment under the observed constraint that `c0 + 1`
is a multiple of 32,768. This proves uniqueness within that model. The physical circuit may differ. The recovered coefficients reproduce all 16,777,216
words. Replacing `Q(j)` with `j*j >> 19` changes 165,998 of them.

[The full exponent test](../tests/ptx_approx/periods.cu) executes every FP32
word in both modes. At each fraction it stores the two normalized roots,
the two signed exponent-zero answers and bitwise ORs of differences from
the expected scaling and exceptional results. No two errors can cancel.
The same test evaluates each high word of the two coarse double operations.
The low input words vary. In the captured binary the GPU instructions `MUFU.RCP64H` and `MUFU.RSQ64H`
consume only the high word. The [separate sweep](../tests/ptx_approx/sweep.cu)
also holds each of 16,777,216 high words fixed while changing its low word
from all zeros to all ones. It tests high words at both signed exponent
boundaries, including an infinity high word with a nonzero low payload.
The remaining low-word combinations are untested.

For `rsqrt.approx.f64`, the compiler uses the high-word answer `r` as a seed
for positive normal operands `x`. In the following expression each multiply
outside an FMA rounds separately. Subnormals are multiplied by 2⁵⁴ before
the sequence and the answer by 2²⁷ after it.

```text
d = fma(-(r * r), x, 1)
y = fma(fma(d, 0.375, 0.5), r * d, r)
```

In particular, the coarse form does not replace this operation. Input NaNs are
quieted with sign and payload preserved by the unqualified form. Zeros produce
signed infinities. Negative nonzero numbers produce `0xfff8000000000000`.
The register sequence above comes from the device binary, independently of
the original emulator's arithmetic.

## Reproduction

CTest replays both panels, native projections, the complete 201,326,592-word
mantissa and collision sweep, a 1/1,024 odd-stride sample of the exponent
test, coefficient recovery and corrupted programs. The `--every` variant runs
the complete exponent test, as performed locally. All [input and output digests](../tests/ptx_approx/gb10.json)
are over little-endian files. The exponent inputs are the indices generated
in the checked source, with no external data.

```sh
set -e
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target cuda_emulator_sim
ctest --test-dir build -R '^inline_ptx_approx$' --no-tests=error --output-on-failure
python3 -IB tests/ptx_approx/check.py g++ build/libcuda_emulator_sim.a 3 --every
```

To regenerate the reference, use a fresh directory per build on a GB10.
The native runs need separate directories since they use the same filenames.

```sh
set -e
src="$PWD/tests/ptx_approx"
work="$(mktemp -d)"
for variant in direct native native-ftz sweep periods; do
  mkdir "$work/$variant"
  file=approx
  flags=
  case "$variant" in
    native) flags=-DNATIVE ;;
    native-ftz) flags="-DNATIVE -ftz=true" ;;
    sweep|periods) file=$variant ;;
  esac
  nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -lineinfo $flags "$src/$file.cu" -o "$work/$variant/run"
  (
    cd "$work/$variant"
    ./run
    if [ "$file" = approx ]; then ./run --holdout; fi
    sha256sum ./*.out
    if [ "$file" != periods ]; then sha256sum ./*.in; fi
  )
done
```
