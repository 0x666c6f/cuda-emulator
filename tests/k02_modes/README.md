# K02 modes beyond the trunk's combined call

Manual CPU check of Sparkplug's `spk_k_resid_norm` at commit `daa208b9142bcdd594e85aae89a371ba24d63e94`: the plain norms, the
two norms side by side (`PAIR`), each operation of a wide residual alone, and rows wide enough for the kernel with four words a
thread. The unchanged launcher and kernel run on the emulator. Every input is synthetic.

From the repository root, on Linux with GNU C++17 and Python 3.9 or later:

```sh
python3 -IB tests/k02_modes/check.py SPARKPLUG_ROOT
```

It takes seconds. Five Sparkplug files are checked by SHA-256 and copied to a temporary directory before anything is
compiled. Exit 0 means that every line below holds.

- **10 cases**: `PLAIN` at 2, 66, 4,096 and 8,192 columns, `PAIR` at 66 and 4,098, `READ_A` at 66, and `READ_B`, `WRITE` and
  all with `SUM` at 4,098. Three to five rows each. The launched kernel, grid and block are predicted too.
- **Oracle**: a sequential Python program, exact fractions for the norm's factor, written before the first build. It predicts
  every byte of memory: outputs, inputs, and 256 guard bytes around each buffer.
- **`READ_B` alone** also gets an `out_a` of full size. The kernel forms the row's address there before it looks at the
  operations, which is undefined for a null pointer. Nothing may be written to it.
- **6 runs a case**: ascending, descending and `seeded:17` blocks, each with its own warp and lane order and two memory fills.
  The probe reports the orders it saw, and they must differ.
- **33 calls refused before a launch**, with the published status and message and no byte written. An unknown block order and
  a source with one more byte are refused too.
- **11 faults**, each one edit in a private copy of the kernel. Each must be found in exactly the listed cases, in all runs.

## Limits

- The kernel adds squares with a plain `s += m * m`, which a device compiler may fuse and the emulator does not. The inputs
  make every partial sum exact, so the answer is the same either way; a build with the fused form shows it. Sums that round
  are not covered.
- NaN, infinities and subnormal numbers are not covered.
- `red` is static shared memory, which the emulator does not poison between blocks.
- Blocks run one after the other. This says nothing about overlap, device memory order, speed or occupancy.
- No device parity and no production coverage. The fixture is not in the runner's list or in CI.
