# K09 gated delta-product decode

Manual CPU check of Sparkplug's `spk_k_gdp_decode`. The unchanged `k09_decode.cu` and `k09_gdp.cuh` run on the emulator, and
[oracle.py](oracle.py), a scalar program that shares no code with them, says what has to be in memory afterwards. Every input
is synthetic.

From the repository root, on Linux with GNU C++17 and Python 3.9 or later:

```sh
python3 tests/k09_gdp/check.py SPARKPLUG_GIT_REPOSITORY
```

It reads the six Sparkplug files by blob, checks their SHA-256 and changes none of them.

| Exit | Meaning |
| --- | --- |
| 0 | Every case, refusal and fault below behaves as described |
| 4 | `UNRESOLVED DEPENDENCY`: the core lacks `atomicOr` or `cudaLaunchKernelEx`. No case ran. There is no stand-in for either |
| 1 | Anything else |

## Cases

Each runs through `spk_launch` and through `spk_launch_alone`, with three scheduler seeds.

| | Heads, dk, dv, updates, d_model | Rows x entries | What it is for |
| --- | --- | --- | --- |
| 1 | 2, 16, 4, 2, 32 | 2 x 2 | Two heads and entries, rings that wrap |
| 2 | 2, 16, 4, 2, 32 | 4 x 2 | Factor records written and replayed, a full state where the position is a multiple of 64 |
| 3 | 1, 64, 2, 1, 496 | 1 x 1 | All eight segments of a gate's sum |
| 4 | 1, 16, 2, 1, 32 | 4 x 3 | Two rings that cannot hold the step, beside one that can |
| 5 to 7 | 2, 128, 4, 2, 32 | 1, 2, 3 x 1 | The three templates for 16 threads a row, with ordinary numbers. 7 also has records |

**Cases 1 to 4 are exact.** The kernel adds in its own order, and a scalar program in another. The oracle therefore refuses
inputs unless every sum of the state, the records and the gated reads is the same in FP32 in every order, and every curve is
at a point that FP32 has exactly. What is left is one answer, compared to the bit, zero signs included.

**Cases 5 to 7 are ordinary.** They cover the bends of the curves, which the exact ones cannot. The oracle works in FP64. The
state, records and gated reads must be within 2e-6 of a head's largest value.

`out` is BF16 and is compared to the bit in every case. The oracle refuses inputs that put a value within 2e-5 of a tie.

Every byte of `out`, the records buffer and the rings is accounted for: what a step does not own keeps its old value. The
inputs and the guards around all buffers must not change.

## Refusals and faults

- **A ring too small for the step** raises `NUMERIC_FAULT` for its entry and keeps every byte. The contract does not say what
  `out` holds then, so it is not compared.
- **16 calls outside the kernel's limits** return the published status with nothing written.
- **24 copies of the kernel with one fault each** must build, finish and differ from the oracle. The output lists the cases
  that find each. A fault in a curve or an epsilon has to be found by an ordinary case.
- **The wrapper without either primitive** must fail to build for that reason alone, and an unrelated build error must not
  be reported as a missing primitive.

## Limits

- **Curves:** `expf` and `log1pf` are the host C library's. Nothing here says what a GPU returns for them.
- **Time:** launches do not overlap, so a missing wait or stream dependency is not found. K09 reads its ring before that wait.
- **Shapes:** production's shape, more than four rows, the layouts that reuse shared memory and records replayed in parts do
  not run.
- **Not covered:** the prefill kernels of K10, draft trees, weights and captures.

It runs no GPU. It shows no device parity and counts for no production coverage.
