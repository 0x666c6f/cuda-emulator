# Matrix products, row instructions and copies as source has them

Kernels write these instructions as `asm volatile("mma.sync…")`. [inline_ptx.py](../../tools/inline_ptx.py) takes all 368 matrix products and all 91 spellings of `ldmatrix`, `stmatrix` and
`movmatrix` that `ptxas` 13.5 takes for an `sm_121a`. They run by [mma_sync.h](../../emu/mma_sync.h) and [mma_rows.h](../../emu/mma_rows.h).

## What ptxas takes, and so does the translator

Each line was asked of `ptxas` 13.5 for all instructions concerned, 1,353 names with their modifiers in a random order among them.

- **Modifiers in any order.** Only `row.col`, `kind::….block_scale.scale_vec::…`, `xor.popc`, `s8.s4` and `b8x16.…` stay together, the element types keep their order, and the type of the scales comes behind them.
- **Registers:** an FP32 C or D in `"f"` or `"r"` registers, FP64 in `"d"` or `"l"`, everything else in `"r"`. The registers of a row in `"r"` or `"f"`. Factors may be in `"f"` too if they
  have no scales, but not FP16, dense BF16 and TF32, and A of m8n8k16. Constants `0f…` stand wherever an FP32 register may.
- **Selectors:** `{byte, thread}` as immediates or 16-bit registers. The sparsity selector is an immediate.
- **Addresses:** 64 bits, or with `.shared` also 32, with or without a constant added. With `.shared` a GB10 does not look at the upper half of 64. Of a lane that gives no row the address does not count.

`ptxas` also takes a 32-bit address without `.shared`, and `.x8` for a row, which it turns into `.x1`. The translator refuses both.

## What is compared

| Part of `check.py` | What it holds |
|---|---|
| `products` | The 432 statements that a GB10 ran for [mma_forms](../mma_forms/README.md), one for each instruction and sparsity selector: its 495 digests over 45,924,352 bytes |
| `rows` | The 91 statements of [mma_rows](../mma_rows/README.md): its 91 digests over 14,909,440 bytes. The same digests once more where each lane that gives no row has the address of a free place among the rows, which must stay as it is. As a control such lanes store there, which shows in just the 18 instructions that have them |
| `pipeline` | [pipeline.cu](pipeline.cu), 120 kernels: tiles come by `cp.async` (`.ca` of 4, 8 and 16 bytes, `.cg` of 16, and `.cg` with 0 to 12 bytes of the source and zeros behind them) into a ring of three stages with 0, 1 or 2 groups in flight, then `ldmatrix`, two products of one kind a step, `movmatrix` and `stmatrix`. 120 digests over 31,457,280 bytes. A wait for one group too few shows, and so does each of 7 faults in the PTX, in just the kernels that have the instruction. One program has all 7 and runs all kernels with one of them at a time |
| `races` | The same kernels under the race check. All are clean, and the one that waits for one group too few stops |
| `loads` | [idle_loads.cu](idle_loads.cu): six `ldmatrix` with one matrix and three with two, whose rows the first 8 or 16 lanes give. A lane stores, with no barrier, at the place of each other lane, before the load and behind it: 352 launches with the registers of [mma_rows](../mma_rows/README.md)'s table and no race, in three orders of the lanes. As a control the same store at the first and the last row stops each time |
| `operands` | [operands.cu](operands.cu): factors and rows in FP32 registers, constants for C, 64-bit addresses of shared memory with something in the upper half. 20,971,520 bytes |
| `names` | Every spelling, taken or refused as by `ptxas`, and 12 statements that must not run |

On 29 December 2026 one GB10 (`sm_121a`, CUDA 13.5) gave the digests of `pipeline` and `operands`, twice the same. From this folder, with a CUDA toolkit and a GB10:

```sh
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a pipeline.cu -o pipeline
./pipeline words && python3 -IB check.py digests words    # the lines of gb10.txt
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a operands.cu -o operands
./operands words && sha256sum words                       # operands.txt
```
