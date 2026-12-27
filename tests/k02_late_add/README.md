# K02's late add and K03's epilogue

Manual CPU check of two Sparkplug launchers in a row, `spk_k_linear_decode` and then `spk_k_resid_norm`, at commit
`daa208b9142bcdd594e85aae89a371ba24d63e94`. The end of a block can add its last addend in two places, and both must store the
same bits, which is the rule of `the_late_add_of_k02_stores_what_the_epilogue_of_k03_stores` in Sparkplug's `tests/linear.rs`:

| | K03 stores | K02 gets |
| --- | --- | --- |
| K03 adds | BF16 of sum + addend (`SPK_EPI_ADD_BF16`) | that as `update` |
| K02 adds | the sum as f32 (`SPK_EPI_F32`) | the sum as `plain_in`, the addend as `update`, and `SPK_RN_SUM` |

K02 then writes the three streams and both normed mixes. The unchanged launchers and kernels run on the emulator. Every input
is synthetic.

From the repository root, on Linux with GNU C++17 and Python 3.9 or later:

```sh
python3 -IB tests/k02_late_add/check.py SPARKPLUG_ROOT
```

It takes seconds. Eight Sparkplug files are checked by SHA-256 and copied to a temporary directory before anything is
compiled. Exit 0 means that every line below holds.

- **4 calls**: 1 and 3 rows, each in both orders. 3,072 columns, gains, retains and eps are those of `tests/linear.rs`. Both
  launches of a call are predicted too, and no other launch may happen.
- **Oracle**: a sequential Python program, written before the first build. It predicts every byte of memory: what K03 stores,
  streams, both outputs, inputs, and 256 guard bytes around each buffer. K03's sums have more bits than BF16 keeps, so it
  counts where a value is rounded.
- **6 runs a call**: ascending, descending and `seeded:17` blocks, two memory fills, six warp and lane orders. The probe reports
  the orders it saw, and they must differ.
- **8 faults**, each one edit in a private copy of a kernel file. Each must be found in exactly the predicted calls, in three
  runs. Seven make the two orders part. The eighth is wrong in both orders alike, so only the oracle finds it.
- **Refusals**: f32 rows that are not 8-byte aligned, an unknown block order, and a source with one more byte.

## Limits

- The matrix is INT4, 3,072 x 480, and goes to `k_linear_decode`. The 4,096 columns of `tests/linear.rs` go to `k_linear_u4`
  and `k_linear_u4_rows`, whose integer `mma` the emulator's adapter refuses (see `tests/k03_int_mma`). All three store through
  the same `store_out`, but nothing here shows what the integer kernels hand to it.
- K03's sums are exact here in any order. How they round is not the subject.
- The oracle adds K02's squares in the kernel's order with every product rounded. A device compiler may fuse `s += m * m`, so
  the bits of `out_a` and `out_b` on a device may differ from these. The streams do not depend on it.
- NaN, infinities and subnormal numbers are not covered. `red` is static shared memory, which the emulator does not poison.
- Launches and blocks run one after the other. This says nothing about K02 starting before K03 has ended, device memory order,
  speed or occupancy.
- No device parity and no production coverage. The fixture is not in the runner's list or in CI.
