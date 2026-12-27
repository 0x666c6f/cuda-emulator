# K04's prefill in more than one slab

Manual CPU check of Sparkplug's `spk_k_linear_prefill` at commit `daa208b9142bcdd594e85aae89a371ba24d63e94`. The launcher
cuts the rows of a long prefill into blocks of 144, and the blocks into slabs that have at most 6 MiB of activations. The
slab is the z axis of the grid. The two calls are those of `more_than_one_slab` in Sparkplug's `tests/prefill.rs`: INT4,
N = 32, epilogue `F32`. The unchanged launcher and `k_linear_gemm` run on the emulator, on synthetic inputs.

| K | Rows | Grid | Last slab |
| --- | --- | --- | --- |
| 12,288 | 500 | 1 x 1 x 4 | one block with 68 rows |
| 3,072 | 1,100 | 7 x 1 x 2 | one block with 92 rows, six with none |

From the repository root, on Linux with GNU C++17 and Python 3.9 or later:

```sh
python3 -IB tests/k04_slabs/check.py SPARKPLUG_ROOT
```

It takes about a minute. Six Sparkplug files are checked by SHA-256 and copied to a temporary directory before anything is
compiled. Exit 0 means that every line below holds.

- **Oracle**: a sequential Python program, written before the first build. It predicts every byte of memory: the output,
  the inputs, and at least 2,048 guard bytes around each buffer. `check.py --freeze` prints its digests and builds nothing.
- **4 runs a call**: ascending, descending and two seeded block orders, two memory fills, four warp and lane orders.
- **7 faults**, each one edit in a private copy of the kernel file, in two runs. Grid and memory are predicted for each,
  down to which rows nobody writes and which get the answer of another row. Two faults show with one of the two shapes
  only. One puts everything in one slab: the output keeps its bits, and only the grid tells.
- **Refusals**: an output 4 bytes off, an unknown block order, a source with one more byte.

## What the probe replaces

- The two BF16 `mma` with `emu/mma_exact.h` (one rounding of the exact sum), and `add.rn.bf16x2` with an addition that stops
  if it is not exact. Each statement is matched by its line and its text.
- **The lanes of a warp meet once per group of 32 columns.** Each lane puts a word of scales or zero points into the warp's
  scratch, and then reads words of other lanes. The source has no barrier or warp-wide instruction between the two. The
  emulator lets one lane run ahead until there is one, so it would read old words. The probe adds the meeting point at the
  load between the two. A control without it gets both calls wrong. So this check assumes that a warp runs that stretch in
  step. It does not show that a device does.

## Limits

- Not found by these two calls: a launcher without its lower bound of one block a slab, which takes K above 21,845, and a
  kernel that lets blocks past the last row run on, since they write nothing.
- The inputs are not those of the Sparkplug test, and all sums are exact here in any order. How they round, and what `mma`
  does on a device, is not the subject.
- Not shown: that the lanes of a warp have finished reading a line of scales before the kernel writes the next one over
  it. That happens every 128 columns. Every second time a `__syncthreads` comes first. The other times the source has no
  `__syncwarp`, only `mma`, for which CUDA
  [documents no order of memory](../../docs/CUDA_SCOPE.md#opt-in-race-check-for-shared-memory). On the emulator the lanes
  meet there, so these runs cannot show a fault. What a device does is open.
- One tile group. MXFP8, BF16, the other epilogues, NaN, infinities and the FP8 path are not covered.
- Launches and blocks run one after the other. This says nothing about the L2 cache, for which the slabs are there, nor
  about device memory order, speed or occupancy.
- No device parity and no production coverage. The fixture is not in the runner's list or in CI.
