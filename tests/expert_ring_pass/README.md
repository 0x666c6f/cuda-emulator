# A pass through the expert ring, and one that keeps everything

`a_pass_through_the_ring_has_the_bits_of_one_that_keeps_everything` in Sparkplug's `tests/expert_ring.rs` makes a W25
prefill call twice: with room in `h` for every route, which takes `k_expert_gemm`, and with the ring's room, which takes
`k_expert_ring`. `y` and `out` must have the same bits. This check makes both calls for the first of the test's five passes
and compares each with the same frozen bytes. The inputs are synthetic, made by the test's own formulas. It earns no device or
consumer coverage credit, and it **says nothing about blocks at work at the same time**, which the test is also for.

```sh
python3 -IB tests/expert_ring_pass/check.py "$SPARKPLUG_ROOT"
```

Linux, GNU C++17 with `_Float16` and `_Float128`, Python 3. The Sparkplug files must be those of
`daa208b9142bcdd594e85aae89a371ba24d63e94`: [consumer.sha256](consumer.sha256) and the adapter's own list. It builds from
private copies, in about half a minute on six cores. Exit status: 0 pass, 1 fail, 2 a missing or wrong source. Not part of
CTest, which has no Sparkplug source.

## The pass

256 rows of 10 slots and 64 experts, ten of them with 1, 96, 97, 0, 8, 49, 200, 3, 192 and 193 routes: 839 routes in 15 chunks.

[expected.cpp](expected.cpp) makes the inputs and the expected `h`, `y` and `out` before a kernel is built. It uses the scalar
references of [k07_ring](../k07_ring/README.md) and [k06_line](../k06_line/README.md), which share no code with the kernels or
the emulator. The eight files must have the digests in [frozen.sha256](frozen.sha256).

[probe.cpp](probe.cpp) then makes one call through `spk_k_w25_prefill` of the unchanged `k06_experts.cu`. Compared are the
launches, every byte of `h` (a slot a route, or the whole ring with the rows no route has), `y` and `out`, 4,096 guard bytes on
both sides of every buffer, the inputs, and the ring's state, which must be zero again. Each call runs with two scheduler
seeds, on three SMs and on one.

| Replaced for `k_expert_gemm` | By |
| --- | --- |
| Its two `asm` statements, a tensor instruction from zero and one that adds | `emu::mma_fp16`. The text must be the expected one, any other stops |
| `cp_async4z`, `cp_async16z` | `emu::copy_async`, whole or zeros |
| Two approximate instructions in `clamp_tanh`, whose other text is the consumer's | NaN. A value that would need them stops the run |

## Faults

Each is one change in a private copy. The counts are rows that differ from the frozen bytes, and must be exact.

| Fault | `h` | `y` | `out` | Why |
| --- | --- | --- | --- | --- |
| A chunk of the ring stops at 95 routes | 8 | 8 | 7 | Eight chunks are full. Two of the lost routes have the same token |
| The ring adds a window's scale groups in reverse | 836 | 839 | 237 | Rounding. The scalar reference in that order gives the same counts |
| A chunk in the next place | 1123 | 0 | 0 | Rows that the chunk or the one before it has. `y` cannot show it |
| A value written behind the ring's room | 0 | 0 | 0 | The guard of `h` changes |
| An item of the GEMM stops a route early | 8 | 17 | 16 | At 95 of 96 for `h`, at 47 of 48 for `y` |
| The GEMM adds a window's scale groups in reverse | 836 | 839 | 237 | As for the ring |

These must stop or be refused: the GEMM with its PTX left in, either call with a clamp of 4, which brings values into the
approximate part of `tanhf`, and any of the eight files with one bit changed.

## Limits

- **Blocks:** they run one after another. The ring's first block takes every item. Fences, waits, the order of blocks and the
  test's 20 repeats are not checked.
- **Laps:** 15 chunks leave 9 of the 24 places empty, so no place is used twice. [k07_ring](../k07_ring/README.md) has such a case.
- **The other four passes** (700, 240, 1,500 and 4,096 rows) are not here.
- **`tanhf`:** below 0.6 the ring gets the steps that `common.cuh` states for the device's. That the device takes them is the
  consumer's statement. The largest argument here is 0.573.
- **Tensor instruction:** PTX leaves the order of its additions open, and it matters for every sum here. The emulator and the
  reference add [as a GB10 does](../mma_gb10/README.md). That a device gives an element the same bits wherever its row and column are in the
  instruction is assumed, as in `k07_ring.cu`.
- **Rust and the device:** the test itself, the backend, streams and hardware are not run.
