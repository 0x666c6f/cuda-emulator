# K07 ring on the CPU

Runs Sparkplug's unchanged `k07_ring.cu` on the CPU emulator: W25 prefill whose hidden activations go through a ring of 24
places. It is reached through `spk_k_w25_prefill` of the unchanged `k06_experts.cu`, which also normalizes. Every output word
is compared with an independent definition. The inputs are synthetic. The test earns no device or consumer coverage credit.

```sh
python3 -B tests/k07_ring/check.py "$SPARKPLUG" --falsify
```

Linux, GNU C++17 with `_Float16`, Python 3. The kernels and the headers must be the pinned ones. Exit status: 0 pass, 1 fail,
2 a missing prerequisite or a wrong source. Not part of CTest, which has no Sparkplug source.

## What the two files need

| Need | From |
| --- | --- |
| Unsigned `atomicAdd`, `make_uint4`, `__shfl_sync`, `cudaLaunchKernelEx` | The emulator, opted into |
| `cp_async4z`, and the file's one `asm`, a 16-byte `cp.async` with an L2 hint | `ring.cpp`, as `emu::copy_async`. The text of the `asm` must be the expected one, any other stops |
| `__threadfence` | `ring.cpp`, as nothing |
| Room for the ring's state | `check.cpp`. The adapter's `expert_next` holds the four line queues only, 512 of 768 bytes |
| Other kernels of `k06_experts.cu`, and those of `k06_batch.cu` and four K08 files | Refused, never replaced |

## Checks

| Case | Contents | Depends on |
| --- | --- | --- |
| `empty` | No routes and 2,686 declared experts. With 73 rows × 32 slots, the cap is 2,336 groups (95,504 bytes of shared memory). This case does not exercise the 98,304-byte limit. | Nothing below |
| `closed` | Two chunks, of ten routes and one | Nothing below: the bytes of `h` and `y` are also pinned by digest |
| `chunks` | An expert of 100 routes, so chunks of 96 and 4, one of nine routes, and a group more than there can be | `tanhf`, order of sums |
| `wrap` | 27 chunks, so three places get a second tenant. Tokens, slots, experts and counts out of range, a NaN activation, weights below zero and -0, another clamp and mask | `tanhf`, order of sums |

Each case runs twice, with two scheduler seeds, two fills, both lanes, and three SMs or one. The second run also normalizes
into `out`. Compared are all of the ring, `y` and `out`, their guards, slots without a route, the ring's state (zero after each
call), the line queues next to it (untouched) and the inputs.

There are also 19 refused calls (status, message, nothing written) and 2 runs that must stop: the kernel with its inline PTX
left in, and a prefill without a ring, whose kernels are not here. A wait that nothing ends stops with a message.
`--falsify` builds 27 copies of the kernel with one fault each and checks in which case and output each one shows first.

`reference.cpp` shares no code with the kernels or the emulator. It adds the tensor products as integers, the way
[a GB10 does](../mma_gb10/README.md). It takes the order of the other sums from the kernel's text.

## Limits

- **Blocks:** they run one after another, so the first takes every item and the others find the queue empty. No two blocks ever
  share the ring. A missing fence, a wait that is too short, and an overlap of two launches are **not** found. A count that is
  never reached is.
- **Tensor instruction:** PTX leaves the order of its additions open, and kernel and reference take a GB10's. `check.cpp` counts the sums whose value may depend on it.
- **`tanhf`:** the kernel and the reference both call the host's. A device's may differ in the last bits.
- **L2 hint:** checked as text only. It changes no value.
- **Not here:** `k_expert_gemm` and the claim that the ring equals it bit for bit, other geometries, streams and timing.
