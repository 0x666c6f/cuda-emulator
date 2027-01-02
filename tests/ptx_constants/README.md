# PTX constant expressions as selectors of matrix products

The sparsity selector of `mma.sp` and the `{byte, thread}` scale selectors of block-scaled `mma.sync` are
immediates. ptxas 13.5 takes any integer constant expression of PTX ISA 9.5 (4.5.1 and 4.6) there, as in
`mov.b64`: `0x1`, `01`, `0b11`, `1U`, `(1)`, `1+1`, `~0&1`, `1?2:3`, `(.u64)-1&3`. The translator took only one decimal digit.
`constant()` in `tools/inline_ptx.py` now computes such an expression as ptxas does. Only the selectors use it so far.

## What ptxas and a GB10 do (gpuq 2864, two identical runs)

- 64 bits that wrap. A literal is `.u64` with `U` or when it does not fit in `.s64`, else `.s64`. A literal past 64 bits
  wraps (`0x10000000000000000` is 0). Octal needs digits 0-7 (`08` is refused). `u`, `L` and `ULL` are refused.
- If either operand is `.u64`, the other one converts to it, as in C; comparisons, `!`, `&&` and `||` give `.s64` 0 or 1;
  `?:` groups to the right (`1?0?4:5:6` is 5).
- `/` rounds toward zero (`-7/2` is -3). `%` is computed on the bits without a sign, also for signed operands:
  `(-7)%(2)` is 1 and `7%-2` is 7. `%` directly before a letter or digit is a register (`7%2` is refused, `7%(2)` is 1).
  Division by zero is refused.
- Shifts use the count mod 64 (`1<<64` is 1, `1<<-1` is 2^63). `>>` is arithmetic for `.s64`.
- Only `(.s64)` and `(.u64)` casts are taken.

## Files

- `corpus.py` writes 607 candidates. `accept.py` checks them with ptxas. `ptxas.txt` is its result, with 5 more that
  have `%`: 565 taken and 47 refused, with ptxas' error.
- `values.cu` and `values.h` store `mov.b64` of each taken expression. `gb10_values.txt` is the GB10's output.
- `products.cu` and `cases.h` run 406 products: `mma.sp::ordered_metadata` m16n8k16 and m16n8k32 of f16, and
  `kind::mxf8f6f4.block_scale.scale_vec::1X` of e4m3. Every selector value is written in 15 to 30 spellings.
  Each case gives one digest of the 32 lanes' results, and `gb10_products.txt` is the GB10's output.
- `gen.py ptxas.txt` writes `cases.h` and `values.h`.

## Parts

- `values`: `constant()` gives the GB10's 64 bits for all 565 expressions.
- `statements`: `constant()` takes exactly what ptxas takes, and refuses the rest. As an `mma.sp` selector, the translator
  takes the 422 that ptxas takes, fit in 32 bits and have no white space (an operand of the translator has none). It
  refuses the others. A value that ptxas refuses for its range (a sparsity selector of 4) is taken, and the emulator then stops.
- `products`: the emulator prints `gb10_products.txt` exactly. On the GB10, the spellings of one value give one digest,
  and the values of a selector give different digests. On main, the translator refused every spelling except a single digit.
- `faults`: each of 5 changes of the translator is caught: octal read as decimal, literals past `.s64` kept signed,
  shifts by the whole count, signed `%`, and a selector read as 0.

## Reproducing the capture

```sh
nvcc -gencode arch=compute_121a,code=sm_121a -O2 -o values tests/ptx_constants/values.cu
nvcc -gencode arch=compute_121a,code=sm_121a -O2 -o products tests/ptx_constants/products.cu
./values > gb10_values.txt; ./products > gb10_products.txt
```
The size of the emulator's shared region in `products.cu` was raised after the capture. It is used only under
`CUDA_EMU_NVCC`, so the GB10 program is the same.
