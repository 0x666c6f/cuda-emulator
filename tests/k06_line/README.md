# K06 line kernel on the CPU

Runs the W25 line kernel of Sparkplug's unchanged `k06_experts.cu` on the CPU emulator, through `spk_k_w25_decode`: both
`k_expert_line` stages, then `k_expert_reduce`. Every output word is compared with an independent definition. The inputs are
synthetic. The test earns no device or consumer coverage credit.

```sh
python3 -B tests/k06_line/check.py "$SPARKPLUG" --falsify
```

Linux, GNU C++17 with `_Float16`, Python 3. The kernel and the headers must be the pinned ones. Exit status: 0 pass, 1 fail,
2 a missing prerequisite or a wrong source.

## What the whole file needs

| Need | From |
| --- | --- |
| Unsigned `atomicAdd`, `make_uint4`, `__shfl_sync`, `cudaLaunchKernelEx` | The emulator, opted into by `check.cpp` |
| `make_float4` (`k_expert_gemm` only), `cudaMemsetAsync` (the queues after a failed stage) | `check.cpp` |
| Kernels of `k06_batch.cu`, `k07_ring.cu` and four K08 files | `check.cpp` refuses each call and never runs another kernel instead |

`spk_launch` and `spk_launch_alone` are those of `common.cuh`.

## Checks

| Case | Contents | Depends on |
| --- | --- | --- |
| `single` | 1 token, 3 routes of 4 slots, default clamp. One route an item | `tanhf`, order and fusing of sums |
| `impulse` | 3 tokens, 5 routes. Four of one expert, one more than an item takes | Nothing below: the bytes of `h` and `y` are also pinned by digest |
| `window` | 4 tokens, 9 routes of 12 slots. Four, three and two tokens share an expert | `tanhf`, order and fusing of sums |
| `edges` | Tokens, slots, experts and counts out of range, more groups stated than there can be, a NaN activation, weights below zero and -0, another clamp and mask | `tanhf`, order and fusing of sums |

Each case runs three times on one runtime, with three scheduler seeds, two fills, both lanes, and three SMs or one. The third
run also normalizes into `out`. Compared are all of `h`, `y` and `out`, their guards, slots without a route (`h` untouched, `y`
zero), both queues and the inputs. The second run starts from the queues that the first one left.

There are also 25 refused calls (status, message, nothing written, queues) and 3 runs that must stop: a record that is not
registered as weights, the default load hint, and `spk_k_w25_prefill`, whose kernel is inline PTX. `--falsify` builds 21 copies
of the kernel with one fault each and checks in which case and output each one shows first.

`reference.cpp` shares no code with the kernels or the emulator. It adds the tensor products as integers, the way
[a GB10 does](../mma_gb10/README.md). It takes the order of the other sums from the kernel's text.

## Limits

- **Tensor instruction:** PTX leaves the order of its additions open, and kernel and reference take a GB10's. `check.cpp` counts the sums whose value may depend on it.
- **Fusing:** `sum += scale * value` is written so that a device compiler may fuse it. The emulator rounds twice. `check.cpp`
  counts the sums that would change.
- **`tanhf`:** the kernel and the reference both call the host's. A device's may differ in the last bits.
- **Load hint:** the kernel is built with `SPK_L2HINT_K06=0`. The default is inline PTX, which the emulator refuses.
- **Blocks:** they run one after another, so the first takes every item. Two blocks never share a queue, and a missing wait
  between two launches is not found. The adapter does not ask for a kernel's occupancy, so there is one block an SM.
- **Not here:** five tokens or more, other geometries and unaligned records (`k_expert`), MXFP4, the ring, streams and timing.
