# ldmatrix, stmatrix and movmatrix

[mma_rows.h](../../emu/mma_rows.h) runs them by their PTX names: the syntax blocks of the
[PTX ISA 9.5](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html), sections 9.7.16.5.15 to 9.7.16.5.17, as far as an `sm_121a` has them. That is 31 instructions,
91 with the spellings `.shared` and `.shared::cta`. [The scope page](../../docs/CUDA_SCOPE.md#rows-of-a-matrix-by-the-ptx-name) has the list.

## What a GB10 does

The PTX ISA shows the fragments in pictures. In words, for lane 4g + t and each matrix in turn:

| Instruction | The lane's registers |
|---|---|
| `ldmatrix` m8n8, and `stmatrix` m8n8 | row g, columns 2t and 2t + 1. With `.trans` column g, rows 2t and 2t + 1 |
| `ldmatrix` m16n16 `.trans` | column g of rows 4t to 4t + 3, and column g + 8 of them in the next register |
| `ldmatrix` m8n16 | row g, columns 4t to 4t + 3 |
| `stmatrix` m16n8 `.trans` | columns 2t and 2t + 1 of row g, then of row g + 8. A column of the matrix is a row of 16 bytes in memory |
| `movmatrix` m8n8 `.trans` | takes row g, columns 2t and 2t + 1, and gives column g, rows 2t and 2t + 1 |

- **Who gives a row:** lanes 0 to 7 the first matrix, 8 to 15 the second and so on. With m16n16 it is lanes 0 to 15 and 16 to 31, which the ISA does not say. The address of another lane is not looked at: a GB10 runs with
  ones far outside of shared memory there.
- **Alignment:** 16 bytes, but 8 for the rows of `.s8.s4`, which have 8. A GB10 refuses less with a misaligned address, also for the 4- and 6-bit rows with padding.
- **Elements of 6 and 4 bits** lie one behind the other from the lowest bit of a row, and get zeros above them. `.s8.s4` keeps the sign.

`ptxas` 13.5 also takes `.x8`, which the ISA does not have, with one, two or four registers. It says nothing and writes the instruction of `.x1`, so the other rows never move. The emulator refuses the name.

## What is compared

| Part of `check.py` | What it holds |
|---|---|
| `device` | 91 digests of a GB10 over 14,909,440 bytes: the registers of all lanes and the shared memory after 64 cases of each instruction, with rows in a mixed order, side by side or apart, and one row for several lanes |
| `model` | 728 of these cases once more from the table above, written again in Python |
| `names` | 784 spellings, taken or not as by `ptxas` 13.5, and what each needs. Only `.x8` is refused although `ptxas` takes it |
| `idle` | the same instructions and as many cases, where the lanes that give no row bring an address as good as that of a row. Nothing is read or written there: 91 digests of a GB10, and all 5,824 cases by the table. As a control such lanes store at that address |
| `stops` | 10 calls that must stop, each with its words, and one with addresses that nobody looks at |
| `races` | 10 small kernels with the race check, in three orders of the lanes: a row is a load or store of the lane that gives it |

On 29 December 2026 one GB10 (`sm_121a`, CUDA 13.5) gave the digests. Two more captures with other numbers have the same bytes too, 29,818,880 in all.

With a CUDA toolkit and a GB10, from this folder:

```sh
python3 -IB forms.py > kernels.inc
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a -I. -I../../emu capture.cu -o capture
./capture words 7 && python3 -IB check.py PROGRAM compare words 7    # PROGRAM is mma_rows of the CMake build, 7 a seed
```
