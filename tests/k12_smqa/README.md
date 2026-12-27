# K12 attention over selected KV rows

Manual CPU check of Sparkplug's `spk_k_smqa_attend`, the attention a long context goes through: each query attends to a list of
selected positions out of up to a million. The unchanged `k11_dsa.cu`, which holds K12, runs on the emulator, and
[oracle.py](oracle.py), a scalar program that shares no code with it, says what has to be in memory afterwards. Every input is
synthetic.

From the repository root, on Linux with GNU C++17 and Python 3.9 or later:

```sh
python3 tests/k12_smqa/check.py SPARKPLUG_GIT_REPOSITORY
```

It reads five Sparkplug files by blob, checks their SHA-256 and changes none of them. It takes about half a minute and little
memory: a slot of a million rows is address space, and only the pages with a selected row are filled.

| Exit | Meaning |
| --- | --- |
| 0 | Every case, refusal and fault below behaves as described |
| 4 | `UNRESOLVED DEPENDENCY`: the core lacks `tensor_inputs.h`, `mma_exact.h` or `fsub_rn.h`. No case ran |
| 1 | Anything else |

This directory implements no instruction. The conversions and the 16-byte load are the core's
[tensor inputs](../tensor_inputs/README.md), and the tensor core product is its `mma_exact.h`.

## Cases

Each runs with three scheduler seeds, in the build that loads KV rows by the sector and in the one that loads whole lines. All
six runs must leave the same bits.

| | Kernel | Heads x dimension, top-k | Rows, blocks a row | What it is for |
| --- | --- | --- | --- | --- |
| 1 | Tensor core | 16 x 256, 2,048 | 1, 32 | Sparkplug's own shape. Positions 0 and 1,048,575 of a flat slot |
| 2 | Tensor core | 16 x 256, 96 | 4, 1 | A page table over 1M positions, KV rows past 4 GiB, rows of six lines |
| 3 | Tensor core | 5 x 160, 70 | 2 x 2 entries, 3 | One entry with a page table, one without |
| 4 | Tensor core | 9 x 32, 33 | Commit row 2 of 3, 1 | The commit row, a capacity inside a page |
| 5 | Tensor core | 2 x 128, 200 | 9, 4 | Too many rows to split each as far as one |
| 6 | Scalar | 5 x 20, 70 | 2, 2 | A dimension the tensor core kernel does not take |
| 7 | Scalar | 16 x 200, 100 | 4, 1 | Case 2's page table and distances |

Selections mix valid positions with -1, positions past the capacity and positions on pages that are not mapped. Some leave the
first chunk empty, some have one valid position, and some have none, for which the output is zeros.

**`out`** is BF16 and must be the nearest one to the oracle's FP64 result. Where that result is within the tolerance below of a
tie, either neighbour passes. The output counts those: at most 3.2 percent of a case.

**`parts`**, the partial sums of a split row, is FP32. PTX does not say in which order the tensor core adds, so there is no one
answer to the bit. The tolerance is 1e-5 of the sum of the sizes of what is added, and 2e-6 for the scalar kernel. The kernel
splits each weight into two BF16 halves, which alone may be 2^-17, or 7.6e-6, off.

**A row alone:** each row of a window, of a batch and behind the commit row is also run as a call of its own with the same
split, and must have the same bits.

The launched kernels and their grids are predicted from the published rule. Every byte of `out` and `parts` is accounted for,
and the inputs and the guards around all buffers must not change.

## Refusals and faults

- **18 calls outside the contract** return the published status and message, with nothing launched or written.
- **30 copies of the kernel with one fault each** must build and be found by exactly the cases listed in `check.py`. A fault
  shows as another result, or as a load of a KV row that is not there: memory without a selected row cannot be touched, and the
  bytes around the rows are NaN codes.
- **A launch of any kernel but K12's three** stops, K11's in the same file included.
- **Without one of the three headers** the wrapper must fail to build for that reason alone, and an unrelated build error must
  not be reported as a missing primitive.

## PTX and load paths

`launch.cpp` binds each PTX statement of K12 by its line and its exact text. The check puts a trap on each path and lists the
cases it stops, so which of them run is measured.

| Path | On the emulator |
| --- | --- |
| **Run by K12** | |
| `cvt.rn.f16x2.e4m3x2`, `cvt.rn.bf16x2.f32` | Emulated. A NaN code stops |
| `mma.sync.aligned.m16n8k16`, BF16 | Exact sum, rounded once. A device may round otherwise |
| `ld.global` of 16 bytes with an L2 policy | Emulated and bounded to the slots' KV rows. Cases 1 to 5 |
| KV rows by the line, and by the scalar kernel | Host loads. Memory without a selected row cannot be touched |
| Plain loads of queries, selections, page table and control block | Host loads. Their bounds are not checked |
| **Unsupported: does not build** | |
| Another text, other operands or one more PTX statement | No binding |
| **Unsupported: stops the process** | |
| Another load with an L2 hint, `createpolicy` by hand | No such instruction |
| A 16-byte load off its boundary or outside the KV rows | Refused |
| K11's E4M3 conversion | Trapped. This check says nothing about K11 |
| **Accepted without effect: a wrong one is not found** | |
| `griddepcontrol.wait`, `__launch_bounds__`, the L2 policy's mode | Nothing happens |

One last copy has all of the last group wrong at once, and has to pass every case. That is a gap, not a feature.

## Limits

- **Curves:** `expf` is the host C library's. Nothing here says what a GPU returns for it.
- **Time:** launches do not overlap, so a missing wait between the two launches is not found.
- **Not covered:** how K11 selects the positions, how rows get into a slot, real KV contents, weights and captures.

It runs no GPU. It shows no device parity and counts for no production coverage.
