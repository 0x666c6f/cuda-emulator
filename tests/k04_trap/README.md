# The `__trap` in K04's E4M3 conversion

Without `sm_121a`'s MXFP8 instructions, `fp8::pack_e4m3` ends in `__trap()` (`fp8.cuh:223`). That is the branch the
emulator compiles. This check shows that Sparkplug's unchanged FP8 prefill stops there, before it writes a code or an
output. It adds no replacement for the conversion. Run from the repository root on Linux with GNU C++17, binutils and
Python 3.12:

```sh
python3 -IB tests/k04_trap/check.py SPARKPLUG_GIT_REPOSITORY
```

It reads the sources from Sparkplug commit `daa208b9` and calls `spk_k_linear_prefill` with `SPK_LINEAR_FP8` and synthetic
data.

| Check | Expected |
| --- | --- |
| Closure | The compiler's dependency files name exactly the 7 pinned Sparkplug files behind `k04_fp8.cu`, and 9 with its launcher, by SHA-256. Everything else is from this repository or a system header. A changed `fp8.cuh` is refused |
| MXFP8 and INT4 weights, 1 row of 64 and 13 rows of 1024 columns, in 16 lane orders each | SIGABRT, the message of `__trap`, and `fp8.cuh:223` called from `k04_fp8.cu:81` in `k_fp8_quant` as the innermost Sparkplug lines on the stack |
| Memory at the stop | Weights, activations, output and every E4M3 code of the operands are unchanged |
| The row's scale | `k04_fp8.cu:78` stores it before the conversion. If thread 0 to 3 is the one that stops, its own word is there, with the right value; nothing else is |
| Control: `__trap` falls through | Refused. Every code is 0, and the call stops later, at the zero-filling copy of `k_fp8_gemm` (`common.cuh:165`) |

So "nothing written" is true of the output and of the codes, not of the whole scratch. The control also ends with SIGABRT
and an untouched output: the message, the source line and the codes tell it apart.

## Limits

- Sparkplug's own build is for `sm_121a` and has inline PTX in this place (`fp8.cuh:220`), not `__trap`. This check is about
  the other branch only.
- The build is `-O0 -g`, so that the stop keeps its source line, with `SPK_L2HINT_K03` 0, as in the K03 slice.
- The two other `__trap()` of `fp8.cuh`, in place of the MXFP8 `mma`, are not reached.
- One emulated thread runs at a time, and the first to convert ends the process. A GPU can store more scales before it
  reports the trap.
- A stop is no result: this says nothing about the conversion's values, a GPU, performance or production coverage.
