# The L2 prefetch of `k03_batch.cu`

Run from the repository root on Linux with GNU C++17, binutils and Python 3.12:

```sh
python3 -IB tests/k03_batch_prefetch/check.py SPARKPLUG_GIT_REPOSITORY
```

The check reads nine compiler inputs from Sparkplug commit `daa208b9` and calls `spk_k_linear_decode` with synthetic INT4
weights. It checks dependency files and SHA-256, including the staged kernel, and refuses a changed original byte.

The default raw PTX trap has no C++ access to the operand inside GNU asm. In a private copy only, the fixture binds the
exact volatile L2 statement at line 117, including the single `"l"` input, to the [address check](../../adapters/sparkplug/prefetch_l2.h).
It evaluates the original pointer expression once. The hint has no transfer width, writes, cache effects or synchronization.
The address must fall inside the declared weights. The check never reads the pointed-to bytes.

| Check | Expected |
| --- | --- |
| Seven batch specializations, four lane seeds, original | Abort at line 117, prefetch lane, no changed bytes |
| Same calls with the binding | Abort at line 51, s8 MMA, shared bytes changed, weights, activations, partial sums and output intact |
| Empty weight range | Abort at line 117 without changes |
| Unsupported L1 variant | Raw trap at line 117, rejected as an MMA stop |
| Skip all inline PTX in the batch file | Returns and changes partial sums and output, rejected |
| Standalone range | 32 addresses and intact guards. Null, below, one past, shared, wrapping and outside a launch abort |

The build uses `-O0 -g` to preserve the stop site and `SPK_L2HINT_K03=0` for plain loads. The other cache policy can stop
earlier at `spk_l2hint.cuh:26`. The FP16 helper route, MMA arithmetic, device behavior and production coverage are outside
this check.
