# A pass through the expert ring against the CPU reference

`a_pass_through_the_ring_meets_the_reference` in Sparkplug's `tests/expert_ring.rs` makes one W25 prefill call through the ring
of hidden activations on the shadow backend, which repeats it on the CPU reference and compares `y` and `out`. This check makes
the same call with the unchanged kernels on the emulator, and compares with a C++ copy of that reference by the shadow's rule.
The inputs are synthetic, made by the test's own formulas. It earns no device or consumer coverage credit.

```sh
python3 -IB tests/expert_ring_reference/check.py "$SPARKPLUG_ROOT"
```

Linux, GNU C++17 with `_Float16`, Python 3.10 or later. The Sparkplug files must be those of
`daa208b9142bcdd594e85aae89a371ba24d63e94`: [consumer.sha256](consumer.sha256) and the adapter's own list. It builds from
private copies, in about ten seconds on four cores. Exit status: 0 pass, 1 fail, 2 a missing or wrong source. Not part of CTest,
which has no Sparkplug source.

## The pass

240 rows of 10 slots and 8 experts with 100, 1, 0, 9, 17, 0, 3 and 97 routes: 227 routes in chunks of 96, 4, 1, 9, 17, 3, 96
and 1. The ring has 24 places of 96 routes.

- [expected.cpp](expected.cpp) follows `reference/k06.rs`: weights decoded to FP32, then one product and one sum at a time in
  column order. It includes nothing of the kernels or the emulator. Inputs and results must have the digests in
  [frozen.sha256](frozen.sha256).
- [probe.cpp](probe.cpp) calls `spk_k_w25_prefill`. `k_expert_ring` and the reduction must be all that runs. The inputs, 4,096
  guard bytes on both sides of every buffer and the ring's state must be as before. It runs with two scheduler seeds, on three
  SMs and on one, and must leave the same bytes.
- [check.py](check.py) has the shadow's rule: the L2 norm of the difference over that of the reference, at most 5e-3 for all of
  `y` and for all of `out`.

| | `y` | `out` |
| --- | --- | --- |
| Unchanged kernel | 2.0e-5 | 2.7e-4 |
| W2 of a chunk reads the place before its own | 4.6, refused | 1.1, refused |
| The same, against the wrong answer predicted for it | 3.5e-6 | 2.0e-4 |
| The ring adds a window's scale groups in reverse | 2.0e-5, passes | 2.6e-4, passes |

The second fault reads rows of another expert's chunk, and rows of the ring that nobody wrote. Its answer is among the frozen
files. The third changes only rounding, which this rule is not made to find: it says nothing about bits. The rule does refuse a
`y` without the one route that adds least to it, at 6.0e-3, and a NaN.

## Limits

- **Blocks:** they run one after another. Fences, waits and the order of blocks are not checked.
- **Laps:** 8 chunks, so no place is used twice. [k07_ring](../k07_ring/README.md) has such a case.
- **`h`:** not compared, as in the test.
- **`tanhf`:** the kernel calls the host's. The reference here rounds FP64's `tanh`, where the consumer's calls Rust's.
- **Rust and the device:** the test itself, the shadow backend, streams and hardware are not run.
