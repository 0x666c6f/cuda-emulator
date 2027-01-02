# One NaN beside finite rows

Synthetic CPU fixture, which CTest runs too. One row of a batch has a NaN in its input. Its whole output must be
byte zero, the finite rows beside it must stay live, and a dense and a column-skipping path must give
the same bytes.

- The cases have 3, 12, 24 and 900 tokens, 10 slots, 4,096 hidden values and 768 latent values, with
  one FP16 NaN at token 1, column 7. It is little-endian `00 7e` at input bytes 1550 and 1551. This
  input encoding is independent of the emulator's NaN conversion.
- The activation is a clamped ReLU squared times one quarter. The clamp is 16.

## Local model and exact bytes

Each token gets one emulated warp and 6 to 10 routes in permuted slots. The buffers start at
zero. Set input column 0 to 36 and columns 6 and 7 to 256 before
injecting the NaN. All remaining inputs are zero. Only column 7 feeds this synthetic W1.
Its weights are +1 at hidden indices divisible by 32 and -1 elsewhere. A full-warp ballot
checks that the pre-activation is NaN on all lanes of token 1 and nowhere else.
For finite inputs the positive branch yields 16 squared divided by 4, or 64 in FP16.
For the NaN, `fmaxf(c, 0)` yields zero. The visit count includes the NaN token.

Synthetic W2 picks hidden index `4095 - 5*j` for output j. One path gathers each output,
the other uses a ballot to skip zero columns and scatters from the hidden indices.
A slot sum replaces normalization. The oracle constructs all three buffers directly from
integer indices and constants. It solves the slot permutation backwards and uses
`5*j = 31 (mod 32)`, hence `j = 19 (mod 32)`. It shares the route count generator.

| Buffer | Bytes per token | Nonzero bytes for finite tokens, little endian |
| --- | ---: | --- |
| h | 81,920 | Each live slot at indices 0, 32, …, 4064 has FP16 `00 54` |
| y | 30,720 | Each live slot at indices 19, 51, …, 755 has FP32 `00 00 80 42` |
| out | 1,536 | At those same y indices, BF16 `c0 43`, `e0 43`, `00 44`, `10 44` or `20 44` for 6 through 10 routes |

All other bytes are zero, including h bytes [81920,163840) and the entire y and out of
token 1. The y and out values are predictions for this fixture alone.

## Rejection witnesses

- For three tokens, read column 6 in both paths. Both results must still match each other.
  Route ordinal 3 of token 1 always exists and maps to slot 0. Its first hidden word
  becomes `00 54`. The first wrong h byte is exactly 81921, expected `00`, observed by
  the checker as `54` if the mutation behaves as predicted.
- For every length, replace that first zero with negative zero in just the column capture.
  Byte 81921 becomes `80`. Separately flip bit 0 of the last byte of y and then out.
  Both bytes start at zero since index 767 is outside the live residue class.
  Restore the original bits and require an exact match again.

## By hand

From the repository root on little-endian GNU/Linux with GNU C++17:

```sh
(
  set -eu
  work=$(mktemp -d)
  trap 'rm -f "$work/row" && rmdir "$work"' EXIT
  g++ -std=c++17 -O2 -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init \
    -ffp-contract=off -Iemu -Iemu/include emu/api.cpp emu/cuda_emu.cpp \
    tests/columns_nan/row.cpp -o "$work/row"
  "$work/row"
)
```

The check requires both layouts to match the oracle and each negative control to be rejected.
It runs no tensor instruction, routing or normalized reduction, and shows nothing about a device
or about timing.
