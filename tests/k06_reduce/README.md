# K06 slot reduction on the CPU

Runs `k_expert_reduce` of Sparkplug's unchanged `k06_experts.cu` on the CPU emulator, through its launcher
`spk_expert_reduce_launch`. K06, K07 and K08 calls all end in it: it fills the slots that no route wrote with zeros, adds the
slots of a row, and normalizes the sum into BF16. Every output word is compared with an independent definition. The inputs are
synthetic. The test earns no device or consumer coverage credit.

```sh
python3 -B tests/k06_reduce/check.py "$SPARKPLUG" --falsify
```

Linux, GNU C++17 with `_Float16`, Python 3. The kernel and the headers must be the pinned ones. Exit status: 0 pass, 1 fail,
2 a missing prerequisite or a wrong source.

`tests/k06_line` reaches the reduction too, but only behind the line kernel, 768 columns wide and with up to four slots. This
test calls the launcher itself.

## What the whole file needs

| Need | From |
| --- | --- |
| Unsigned `atomicAdd`, `make_uint4`, `__shfl_sync`, `cudaLaunchKernelEx` (other kernels, but for the last) | The emulator, opted into by `launch.cpp` |
| `make_float4`, `cudaMemsetAsync`, kernels of `k06_batch.cu`, `k07_ring.cu` and four K08 files | `launch.cpp`, only to compile and link. A call to a kernel or the memset stops the process; `spk_s2_takes` says no |

The emulator, the adapter and the kernel's default options are as they are. `launch.cpp` keeps a record of each launch and
then passes it on to the emulator.

## Checks

| Case | Rows, slots, columns | Contents |
| --- | --- | --- |
| `closed` | 3, 4, 512 | Every step before the last rounding is exact, and many results are ties in BF16. The bytes are also pinned by digest |
| `nano` | 4, 8, 768 | The model's width. One row without any route. A flag of another kernel |
| `widest` | 2, 32, 8192 | The most there can be. A row with slot 31 only, and one whose sum depends on the order of the slots |
| `narrow` | 5, 3, 32 | Fewer columns than threads. NaNs that are nearly the mark of an empty slot, and the mark in another column |
| `special` | 6, 2, 288 | Infinities, squares that overflow, subnormal values, zeros with an eps of 0, BF16 limits as weights |
| `skipped` | 3, 5, 320 | No norm. `out` and the weight are null in two of the runs |
| `single` | 1, 1, 2112 | One row of one slot. Results next to a tie in BF16, where the order of the squares and of the factors shows |

Each case runs three times, with three scheduler seeds, two fills, both lanes, and with and without the programmatic
attribute. Compared are all of `y` and `out`, and of the launch the kernel, grid, block, shared memory, stream and attributes.
The arrays lie between pages that cannot be touched, against the one behind or the one in front, and the weights cannot be
written.

There are also 24 refused calls, eight through each of the K06, K07 and K08 entries (status, message, nothing written, nothing
launched), and two launches that must stop: no rows, and more shared memory than a block may have. `--falsify` builds 41 copies
of the file with one fault each and checks what shows first in each case.

`oracle.py` shares no code with the kernels or the emulator. It takes the order of the sums from the kernel's text.

## Limits

- **Fusing:** `sq += acc * acc` is written so that a device compiler may fuse it. The emulator rounds twice. `check.py` counts
  the values of `out` that would change ("open"). There is none in these cases, so they do not tell the two apart either.
- **NaNs:** in `out` any NaN is as good as another, as their bits are the host's.
- **Order and timing:** the blocks run one after another and the warps in an order drawn from a seed. A lost barrier is found
  because it shows in that order. Races between blocks, a missing wait between two launches and streams are not modelled.
- **Rounding:** a fault in the last place of the norm shows only next to a tie in BF16. `single` has such results for the orders
  that `--falsify` tries, not for every other way to compute the norm.
- **Refusals:** the launcher itself checks nothing. Its callers do, and of those only the three entries in this file are here.
  Their checks are in a pinned header, which `--falsify` does not change.
- **Not here:** the kernels that write the slots, and the callers in `l2_sparse_w2.cu`, `k07_ring.cu` and the K08 files.
