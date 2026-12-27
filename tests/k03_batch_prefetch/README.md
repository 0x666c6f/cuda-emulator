# The L2 prefetch of `k03_batch.cu`

`k_linear_u4_batch` asks L2 for its first weight lines with `prefetch.global.L2` as inline PTX (`k03_batch.cu:117`). The
emulator does not have that instruction. This check shows that the unchanged kernel stops there, before it writes
anything. It adds no replacement for the instruction. Run from the repository root on Linux with GNU C++17, binutils
and Python 3.12:

```sh
python3 -IB tests/k03_batch_prefetch/check.py SPARKPLUG_GIT_REPOSITORY
```

It reads the sources from Sparkplug commit `daa208b9` and calls `spk_k_linear_decode` with synthetic INT4 weights.

| Check | Expected |
| --- | --- |
| Closure | The compiler's dependency files name exactly the 9 pinned Sparkplug files, with their SHA-256. Everything else is from this repository or a system header. One changed byte is refused |
| 7 calls, one for each `k_linear_u4_batch<NS, W>` of the launcher, in 4 lane orders | SIGABRT, the emulator's message, and `k03_batch.cu:117` in that kernel as the innermost Sparkplug line on the stack. The lane is one that prefetches |
| Memory at the stop | Weights, activations, the block's shared memory, the scratch of partial sums and the output are unchanged |
| Control: only the prefetch falls through | Refused. The kernel stages its activations and stops at the s8 `mma`, `k03_batch.cu:51` |
| Control: all inline PTX falls through | Refused. The launcher returns success and every byte of the output is overwritten, without one integer `mma` |

The first control ends with the same signal and message as the real stop, and with scratch and output unchanged. Only the
source line and the shared memory tell them apart, so a check of the message alone, as for `batch_u4` in
[slice.py](../k03_primitives/slice.py), does not notice a prefetch that falls through.

## Limits

- The kernel is compiled with `SPK_L2HINT_K03` 0, as in the K03 slice. Without that switch the kernel
  stops earlier, at the cache policy in `spk_l2hint.cuh:26`.
- The build is `-O0 -g`, so that each stop keeps its source line.
- The calls of the helper `spk_prefetch_l2` in the FP16 batch kernel are another route. The Sparkplug adapter defines that
  helper as nothing, and this check does not cover it.
- A stop is no result: this says nothing about the kernel's sums, a GPU, performance or production coverage. When the
  emulator gets the instruction, this check has to change.
