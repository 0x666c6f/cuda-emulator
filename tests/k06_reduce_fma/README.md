# Fused or not: the squares of the K06 slot reduction

`k_expert_reduce` of Sparkplug's `k06_experts.cu` adds its squares with `sq += acc * acc`. C++ and CUDA compilers may make one
instruction of it, which rounds once, or two, which round twice. The cases of `tests/k06_reduce` have the same output either
way. These do not: they say which of the two a build of the kernel did. The inputs are synthetic but for two rows of a GB10's.
The test earns no device or consumer coverage credit.

```sh
python3 -B tests/k06_reduce_fma/check.py "$SPARKPLUG"
```

Linux, GNU C++17 with `_Float16`, Python 3. The kernel and the headers must be the pinned ones of `tests/k06_reduce`, whose
launcher, oracle and comparison this test uses. Exit status: 0 pass, 1 fail, 2 a missing prerequisite or a wrong source.

## The counterexample

A thread has every 256th column. Its first square is added to zero and is rounded once either way, so a row of up to 256
columns never shows a difference. Let the thread have 1 in column 0 and 4097 in column 256:

| Step | Fused | Not fused |
| --- | --- | --- |
| 4097 * 4097 = 16,785,409, which takes 25 bits | kept | a tie, to 16,785,408 |
| plus 1 | 16,785,410, exact | 16,785,409, a tie, to 16,785,408 |

No smaller whole number will do: a value of up to 12 bits has an exact square in FP32. `scalar.cpp` tries all pairs.

With 289 columns and an eps of 0 the norm of the second is 17 / 4097. The weight 1.1875 then makes column 256 of `out` 20.1875,
a tie in BF16, which becomes `41a2`. The fused sum is a little larger, the result just below the tie, and the word `41a1`.

## Checks

| Case | One thread's values | Shows |
| --- | --- | --- |
| `pair` | 1, 4097 | One rounding or two |
| `sticky` | 2^-15, 4097 | One rounding, or the sum in FP64 and then in FP32. FP64 loses the 2^-30, so that is not a fused multiply-add |
| `swapped` | 4097, 1 | Nothing: the square that is not exact comes first |
| `width` | 768 columns without zeros, eps 1e-5 | One rounding or two, in four columns |
| `gb10_ring`, `gb10_moe` | [Two rows](../k06_reduce_gb10/README.md) of a run on a GB10, eps 1e-5 | One rounding or two, in one column each. The GB10 has the words of one rounding |

Each case runs three times, as in `tests/k06_reduce`, and all of `y` and `out` must be that of the way of rounding named here:

| Build | Must round |
| --- | --- |
| The unchanged file | Twice |
| `sq = fmaf(acc, acc, sq)` | Once |
| `sq = (float)((double)acc * acc + sq)` | In FP64, then in FP32 |
| `fmaf` for a thread's first square only | As if twice |

## The switch

[k06_fused_square.h](../../adapters/sparkplug/k06_fused_square.h) is included in place of `k06_experts.cu` and includes it,
unchanged, with that one line fused by `emu::fma_rn`. Without it nothing is different. The test also checks:

- With the switch every case rounds once. Two copies of it with a wrong sum round as they are written.
- After the preprocessor, that line is the only one of the kernels that is not the same.
- All cases of `tests/k06_reduce`, in which fusing changes nothing, still match the oracle: `y` and the numbers in `out` bit
  for bit. 717 words of `out` are NaNs there. They are only checked to be NaNs, not for their bits, which may differ with the
  switch.
- Nine changed copies of the kernel do not compile with it: the line moved, or is not one square added to a float.

The compiler sees the place of the line and its form, not the digest of the file. Check the digest before you build, as
`check.py` does: a line of the same form in the same place of another file would be fused too.

## Limits

- **Two rows of a device:** the emulator is built with `-ffp-contract=off` and rounds twice without the switch. For a device build the
  compiler decides, and nvcc fuses by default (`-fmad=true`). So without the switch the emulator's `out` can be one BF16 step away
  from a device's, and in the two rows from the GB10 it is. With the switch both rows are the device's bit for bit. That is evidence for
  this line in that build, not for the rest of the kernels.
- **No policy:** the switch is off unless a build asks for it. It copies what one compiler version, nvcc 13.0.88 with its
  default flags for `sm_121a`, was seen to make of this line. Another version or another flag may differ.
- **One line:** other products and sums in the kernels are not looked at, and the switch does not fuse them.
