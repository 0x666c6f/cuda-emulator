# The signed byte `mma` that K03 uses: the rest of its contract

[tests/mma_s8](../mma_s8) checks the arithmetic of `emu/mma_s8.h` and two of its calls in K03. This manual CPU check adds what
that one leaves open. It changes nothing in `emu/`. All inputs are synthetic.

From the repository root, on Linux with GNU C++17 and Python 3.10 or later, in less than a minute:

```sh
python3 -IB tests/mma_s8_contract/check.py --sparkplug SPARKPLUG_GIT_REPOSITORY [--sanitize] [--faults] [-O LEVEL]
```

The expected values come from a Python program with the row and column formulas of
[PTX ISA 9.5, 9.7.16.5.10](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html), and its rule for integers: without
`.satfinite` the sum wraps. It shares no code with the emulator.

| Layout and arithmetic of `emu::mma_s8` | |
| --- | --- |
| 10,240 single bits | Each bit of A, B and C of a warp is flipped alone. Exactly the words that the formulas name change, by the amount they name |
| 65,536 byte pairs | At each of the 32 places of K. `tests/mma_s8` has them at the first |
| Ends of int32 | Sums that end at, one before and one after each end, and the ends of K03's range, bias ± 65,280 |
| 9 schedules | Three orders of blocks and lanes, with 1, 2 and 3 warps a block, give the same words |
| D over A, B or C | 15 places. The operands are read first, and no other word changes |
| 144 refusals | Each pointer off by 1, 2 and 3 bytes, each lane that leaves, waits at a barrier or runs another warp instruction, a call outside a launch |

| K03, unchanged lines of Sparkplug `daa208b9`, checked by SHA-256 | |
| --- | --- |
| `k03_batch.cu` 50-55 | The `asm` statement has the opcode above, and its operands are in the order of `emu::mma_m16n8k32_s8s8` |
| `k03_batch.cu` 139-177, 211-224 | The staging of the activations and the two `mma` calls, for the seven sizes of the launcher. Every integer is the bias plus the sum of (code - zero point) x digit pair, and every factor has the predicted bits |
| `k03_linear.cuh` 209-210 | Every code with every zero point at every place of K, in both halves of a tile |

K03 does not put column k of the matrix at place k of the `mma`. Both operands use the order of `WEIGHT_FORMAT.md` 6.2, where a lane
has columns 2t, 2t + 1, 2t + 8 and 2t + 9 of 16. The sum is the same, as long as both sides agree. The check feeds both from the
documented formats, so a change on one side shows.

With `--faults`, nine faults are compiled, each in a private copy: four in the header, five in K03's lines. Each must give exactly the
wrong words, or the missing refusals, that the Python program predicts. `tests/mma_s8` passes with each of the four header faults.

## Limits

- **GPU parity is unknown.** No device ran this instruction for the check. Layout and wrapping are as documented, not as measured.
- A call from two places in the source by lanes of one warp is undefined in PTX. The emulator accepts it.
- An order of K that is wrong in A and B alike gives the same sums, and no check of the results can see it.
- The kernel itself does not run: no L2 prefetch, no weight loads, no floating-point sums after the `mma`, no launcher. An activation
  row that a batch lacks is not compared.
- Other shapes and types, `.satfinite` and raw `asm` are outside the header. The emulator stops at them.
- No production coverage. The check is not in CI.
