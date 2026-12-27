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

`atomicOr` is the core's [opt-in OR](../atomic_or/README.md), and `cudaLaunchKernelEx` is
[launch_ex.h](../launch_ex/README.md). This directory implements neither.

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
- **25 copies of the kernel with one fault each** must build, finish and differ from the oracle. The output lists the cases
  that find each. A fault in a curve or an epsilon has to be found by an ordinary case.
- **The wrapper without either primitive** must fail to build for that reason alone, and an unrelated build error must not
  be reported as a missing primitive.

## PTX and load paths

The adapter replaces the PTX helpers of `common.cuh`. The check puts a trap on each path of K09 and lists the cases it stops,
so which of them run is measured, plain loads aside. In the third group, a copy of the kernel that uses the instruction must
stop with the emulator's own message and not give a number.

| Path | On the emulator |
| --- | --- |
| **Run by K09** | |
| `cp.async.cg` 16 bytes, `cp.async.ca` 4 bytes, commit, wait | Emulated. All seven cases run both sizes |
| Factor records staged at once | Emulated. Cases 2 and 7 |
| `atomicOr` on the control block | Emulated. Case 4 |
| Plain loads of the ring, slot and control block | Host loads. Their bounds are not checked |
| **In K09, run by no case** | |
| Factor records staged in parts, over x | Not tested |
| Segments and vectors over `gate_w` and x | Not tested |
| **Unsupported: stops the process** | K09 uses none of these |
| `rcp.approx`, `rsqrt.approx`, `ex2.approx`, raw `cvt.rn.bf16x2` | No such instruction |
| `cp.async` with a byte count (`cp_async16z`, `cp_async4z`) | No such instruction |
| `createpolicy`, `ld.global` with an L2 hint | No such instruction |
| `__ldg` outside registered weights | Refused. This wrapper registers none |
| `cp.async` from an odd source, or never committed or waited for | Refused |
| **Accepted without effect: a wrong one is not found** | |
| `griddepcontrol.wait`, `griddepcontrol.launch_dependents`, `prefetch.global.L2` | Nothing happens |
| `__launch_bounds__`, `cudaFuncSetAttribute` | Nothing is checked |

One last copy has all of the fourth group wrong at once, and has to pass every case. That is a gap, not a feature.

## Limits

- **Curves:** `expf` and `log1pf` are the host C library's. Nothing here says what a GPU returns for them.
- **Time:** launches do not overlap, so a missing wait or stream dependency is not found. K09 reads its ring before that wait.
- **Shapes:** production's shape, more than four rows, the layouts that reuse shared memory and records replayed in parts do
  not run.
- **Not covered:** the prefill kernels of K10, draft trees, weights and captures.

It runs no GPU. It shows no device parity and counts for no production coverage.
