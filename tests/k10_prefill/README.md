# K10 prefill, short windows and generic geometries

Manual CPU check of Sparkplug's `spk_k_gdp_prefill`, the gated delta-product mixer over a window of a prompt. The unchanged
`k10_prefill.cu` runs on the emulator, and [oracle.py](oracle.py), a scalar program that shares no code with it, says what has
to be in memory afterwards. Every input is synthetic.

**The production route is not covered.** From 16 rows on, the model's geometry (128 keys, 3 updates, values a multiple of 32,
aligned buffers) runs `k_gdp_prep_scan`, which needs instructions the emulator does not have. It must stop, and does.

From the repository root, on Linux with GNU C++17 and Python 3.9 or later:

```sh
python3 tests/k10_prefill/check.py SPARKPLUG_GIT_REPOSITORY
```

It reads six Sparkplug files by blob, checks their SHA-256 and changes none of them. It takes about a quarter of a minute.
Exit 0: everything below behaves as described. Exit 1: anything else.

## Routes

| Window | Kernels launched | Approximate PTX | Here |
| --- | --- | --- | --- |
| Under 16 rows, any geometry | `k_gdp_prep`, `k_gdp_scan` | None | Compared |
| 16 rows or more, values in four even parts, at most 4 updates | `k_gdp_gates`, `k_gdp_prep_rows`, `k_gdp_scan_rows`, `k_gdp_norm` | None | Compared |
| 16 rows or more, other geometry or alignment | `k_gdp_gates`, `k_gdp_prep_rows`, `k_gdp_scan` | None | Compared |
| 16 rows or more, 128 keys, 3 updates, values a multiple of 32, aligned | `k_gdp_gates`, `k_gdp_prep_scan`, `k_gdp_norm` | `rcp.approx.ftz.f32`, `rsqrt.approx.ftz.f32` | Stops |

`k_gdp_prep_scan` needs three things, in this order:

1. `prefetch.global.L2`, written in the kernel itself. It is a hint, but the emulator stops at any PTX.
2. `rcp.approx.ftz.f32`, in `rcp_in_range`, for SiLU and for the inverse norm.
3. `rsqrt.approx.ftz.f32`, in `sqrt_in_range`, for the inverse norm.

`ex2.approx` is not among them: only `clamp_tanh` in `common.cuh` uses it, and K10 does not call that. Nothing here replaces or
approximates any of these. Copies in which each statement stops by name show the order. To reach the next statement a copy drops
the prefetch or calls the plain function the kernel has for values out of range. Every copy still stops with no output, and the
one with nothing left to stop at is neither built nor run.

`launch.cpp` defines two names the core lacks, `__popcll` (the number of set bits) and `make_float4` (four floats as a value).
Neither has a choice in its result.

## Cases

Each runs with three scheduler seeds.

| | Numbers | Heads, keys, values, updates | Rows | What it is for |
| --- | --- | --- | --- | --- |
| 1 | Exact | 1, 64, 2, 1 | 1 | All eight segments of a gate's sum; a window shorter than the convolution |
| 2 | Exact | 2, 16, 4, 2 | 12 | Ends in the ring entry it starts from; a checkpoint after row 1; ring indices past the end |
| 3 | Exact | 2, 16, 8, 2 | 20 | The ring of eight stages in shared memory wraps; a checkpoint |
| 4 | Exact | 2, 16, 4, 1 | 17 | Eight segments; a grid position that the bitmap does not ask for |
| 5 | Ordinary | 2, 128, 32, 3 | 15 | The production shape one row short of the fused kernel, and one short of the grid |
| 6 | Ordinary | 2, 32, 8, 4 | 140 | Three grid positions, the first and the third asked for |
| 7 | Ordinary | 2, 128, 32, 2 | 16 | The fused kernel's shape with one update fewer |
| 8 | Ordinary | 2, 8, 40, 5 | 18 | One thread a state row; more updates than `k_gdp_scan_rows` takes; a checkpoint after row 0 |
| 9 | Ordinary | 1, 128, 32, 3 | 16 | The fused kernel's shape with `u` two bytes off a word |

**Exact** cases use numbers for which every FP32 sum is the same in any order, and curves only where they are flat or at exp(0).
The oracle refuses anything else. Records and states must match to the bit, whatever the math library.

**Ordinary** cases use random numbers in the curves' bends, against FP64. A value may be 1e-5 of its vector's largest off. The
largest seen is 3.1e-6. `expf` and `log1pf` are the host's.

**`out`** is judged on the kernel's own gated reads, after those have been compared: it must be the BF16 nearest to the norm in
FP64. Within 1e-6 of a tie either neighbour passes, and the output counts those.

Every byte of `out`, the records, the ring and the checkpoints is accounted for. The launched kernels must be the ones in the
table, and the inputs and the guards around all buffers must not change.

## Refusals and faults

- **25 calls outside the contract** return the published status and message, with nothing launched or written.
- **25 copies with one fault each** must build, run and be found. A fault in a curve must be found by an ordinary case.
- **9 altered results** must be rejected by the comparison itself, among them a NaN behind an ordinary number.

## Limits

- No device ran. This says nothing about device bits, speed, the order of blocks on a device or how `expf` rounds there.
- Prefill is not compared with K09's decode here, bit for bit or otherwise.
- The checkpoint bitmap's second word needs a window of more than 4,096 rows and is not reached.
- The adapter accepts `spk_prefetch_l2`, `spk_pdl_entry` and the shared memory attribute without effect. A wrong one goes unseen.
- Blocks run one after another, in one order.
- No production coverage is claimed.
