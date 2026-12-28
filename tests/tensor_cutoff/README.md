# Cutoff rules of the FP16 and E4M3 sums, frame by frame

Build the `tensor_cutoff` target with tests enabled, then run
`ctest --test-dir build -V -R '^tensor_cutoff_frames$'`.

The kernel runs `emu::mma_fp16`, `emu::mma_gb10::e4m3` with four sets of selectors, and `emu::bf16x2_rn` on operands that were
fixed before this test was written. Each of the five cases has three frames: large and small products from C = 0, the large
products alone, and the small products on top of the FP32 result of the second frame. The large sums sit halfway between two
BF16 numbers, so a small product that is cut off also changes the packed BF16.

`check.py` works out the results under four rules in exact integers, and their bytes must have the hashes of the
expectations fixed earlier. For each frame it reports how many FP32 words and BF16 halves differ from each rule:

| Rule | An addend is cut off |
| --- | --- |
| `grid24`, `grid25`, `grid26` | 24, 25 or 26 places below the largest exponent, products not normalized |
| `norm25` | 25 places below the largest exponent, products normalized first |

The second frame is the same under all four. The third is the same under `grid25` and `norm25`; the first tells them apart.
The emulator must follow `grid25` alone, as `tensor_sum.h` states. If that rule changes, change `EMULATOR` with it.

Each block has two warps that run different cases, and each case runs in two blocks. Both copies must agree, and all 15
schedules must give the same bytes. The kernel also records the order of its MMAs, so the test knows that the warps did interleave.

Two faults must give exactly the words the integers predict for them, unlike every rule in every frame: lanes 22 and 29 read
each other's operands, and each selector set is wrong in one part, the last one in two. Without the second fault's override, a case whose
selectors are not those of its input refuses and writes no result. So does one with a damaged header.

## What this does not show

- Which rule a GB10 follows. No result of a device is used here.
- Anything about the PTX text. The emulator does not read it; its functions stand in for the instructions.
- NaN or infinity operands, NaN scales, a C or result that is subnormal or past FP32, or other packed conversions than round to nearest.
