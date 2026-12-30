# Floating minimum and maximum on GB10

[Inline PTX](INLINE_PTX.md) supports the operand patterns in this table. It rejects
FP64 pairs that have two different answers after quieting the NaNs. **Full FP64
coverage remains open.** These are raw PTX operations, separate from the C++ math
functions.

| Operands | Forms with `min` and `max` | Output words | Cases per row |
|---|---|---|---:|
| Half scalar and half pairs | Binary with `.ftz`, `.NaN` and `.xorsign.abs` independently optional | 0 to 31 | 32 |
| BF16 scalar and pairs | Binary with `.NaN` and `.xorsign.abs` independently optional | 32 to 47 | 16 |
| FP32 | Same binary modifiers as half | 48 to 63 | 16 |
| FP32 | Ternary with `.ftz`, `.NaN` and `.abs` independently optional | 64 to 79 | 16 |
| FP64 | Plain binary, unambiguous NaN results only | 80 to 83 | 2 |

The 82 cases use 74 distinct mnemonic spellings. Eight FP32 spellings accept either
two or three inputs. Scalar half and BF16 use `h`, pairs use `r`, FP32 uses `f` and
FP64 uses `d`. Other arities, modifiers and registers stop by name. See the PTX ISA
[floating](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-min)
and [half-precision](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#half-precision-floating-point-instructions-min)
instruction descriptions.

## Bit rules

Compare the integer encodings with negative words before positive and reversed order
within negatives. Thus −0 is below +0. Flush subnormals to a zero with the same sign
only when requested. A plain instruction ignores NaNs if any number remains. For
FP16, BF16 and FP32 the all-NaN result is the positive NaN with all fraction bits set.
The `.NaN` modifier selects it on *any* NaN. For the binary XOR instruction the
magnitudes are compared first, and a numeric result receives the XOR of both original
signs, including the sign of a NaN input. A three-source absolute comparison returns
an unsigned magnitude. Each packed half has its own comparison. No host arithmetic
is needed.

## A case where a PTX spelling does not determine the bits

The two GPU programs pass identical ordered FP64 pairs to `min.f64` and `max.f64`.
Every pair contains two different quieted NaNs. The first kernel computes one min
and one max. The second also reverses the arguments and repeats the operations
with read/write registers. Both compile with CUDA 13.5 for sm_121a.

| Device program | Double comparisons in the machine code | Selected NaN |
|---|---|---|
| [extrema.cu](../tests/ptx_extrema/extrema.cu) with `--collision` | One `DSETP.MIN`, one `DSETP.MAX` | First input, quieted |
| [holdout.cu](../tests/ptx_extrema/holdout.cu) | Also just one of each for six PTX operations | Second input, quieted |

All **524,288 identical pairs** gave different bits for both operations, including
the original argument order. The differing answers keep the respective sign and
fraction and set fraction bit 51. A universal rule to prefer the first or the second
PTX operand fails one of the captures. The emulator rejects both-NaN inputs when
`(a | quiet) != (b | quiet)`, including a difference in sign alone. It returns
the common quieted word when they agree. With just one NaN it returns the number.
These findings describe the captured binaries and compiler, not a guarantee of
which payload other compilers will choose.

## Reproduction

The ordinary corpus is independent of the two collision runs. It contains every
16-bit pattern in each lane and operand, eight pairings, boundary cross-products,
FP32 sweeps of the high 16 bits, and mixed-width random data. For FP64 it also
includes same-payload pairs that differ only in the quiet bit. CTest compares
all 44,040,192 output words against the [device digests](../tests/ptx_extrema/gb10.json).
It requires a named refusal on both collision inputs and checks ten more negative
cases. It also compiles a wrong FP16 NaN policy and a wrong FP32 minimum, and checks
the entire changed result against the corresponding comparison columns.

From the source root, execute the three device commands in an allocated GB10 job.
The remaining commands require no device.

```sh
set -e
work=$(mktemp -d)
testdir=tests/ptx_extrema
for name in extrema holdout; do
  nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -lineinfo "$testdir/$name.cu" -o "$work/$name"
  cuobjdump -sass "$work/$name" | grep DSETP
done
(cd "$work" && ./extrema && ./extrema --collision && ./holdout)
(cd "$work" && sha256sum *.in *.out)
python3 -IB "$testdir/context.py" "$work"
ctest --test-dir build -R '^inline_ptx_extrema$' --output-on-failure
```
