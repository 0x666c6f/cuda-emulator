# K06 batch kernel on the CPU

Runs Sparkplug's unchanged `k06_batch.cu` (`spk_expert_batch`, both kernels) on the CPU emulator and compares every output
word with an independent definition. The inputs are synthetic. The test earns no device or consumer coverage credit.

```sh
python3 -B tests/k06_batch/check.py "$SPARKPLUG" --falsify
```

Linux, GNU C++17 with `_Float16`, Python 3. The kernel and the headers must be the pinned ones. Exit status: 0 pass, 1 fail,
2 a missing prerequisite or a wrong source.

| Prerequisite | Without it |
| --- | --- |
| Opt-in unsigned `atomicAdd` in `emu/cuda_builtins.h` | Status 2, nothing runs |
| `cudaLaunchKernelEx` in `emu/launch_ex.h` | The kernels run through `emu::launch`, a stand-in in `check.cpp`. `spk_launch_alone` and its launch configuration are not run, and the first line of the output says so |

## Checks

| Case | Contents | Depends on |
| --- | --- | --- |
| `impulse` | 5 tokens, 2 experts, 10 routes. Nine routes of one expert, one more than an item takes | Nothing below: its bytes are also pinned by digest |
| `window` | 17 tokens, 3 experts, 27 routes, 24 of 51 slots without one, default clamp | `tanhf`, order of a tensor sum |
| `edges` | Tokens, slots, experts and counts out of range, more groups stated than there can be, a NaN activation, weights below zero and -0, another clamp and mask | `tanhf`, order of a tensor sum |

Each case runs three times on one runtime, with three scheduler seeds, two fills, both lanes, and three SMs or one. It checks
all of `h` and `y`, their guards, the marks and untouched words of slots without a route, both queues and the inputs. The second
call starts from the queues that the first one left.

There are also 19 refused calls (status, message, nothing written), 5 answers of `spk_expert_batch_takes`, and 2 runs that must
stop: a record that is not registered as weights, and the default load hint. `--falsify` builds 18 copies of the kernel with one
fault each and checks in which case and output each one shows first.

`reference.cpp` shares no code with the kernel or the emulator. It adds the tensor products as integers, the way
[a GB10 does](../mma_gb10/README.md).

## Limits

- **Tensor instruction:** PTX leaves the order of its additions open, and kernel and reference take a GB10's. `check.cpp` counts the sums whose value depends on it.
- **`tanhf`:** the kernel and the reference both call the host's. A device's may differ in the last bits.
- **Load hint:** the kernel is built with `SPK_L2HINT_K06=0`. The default is inline PTX, which the emulator refuses.
- **Blocks:** they run one after another, so the first takes every item. Two blocks never share a queue, and a missing
  overlap or wait between W1 and W2 is not found.
- **Not here:** the reduction (`flags` 0 is only refused), the line kernel, a comparison with it, streams and timing.
