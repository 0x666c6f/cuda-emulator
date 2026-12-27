# K08 W2 storage differential

From the repository root, with little-endian Linux, GNU C++17 with alignment
sanitizer support and Python 3.8+, run

```sh
nice -n 15 python3 -IB tests/k08_storage/check.py "$SPARKPLUG_ROOT"
```

This manual CPU check targets the storage obligation of
`columns::w2_is_stored_as_the_definition_has_it` at Sparkplug
`daa208b9142bcdd594e85aae89a371ba24d63e94`. It pins the source bytes
before building in a temporary directory. The Rust test calls the backend
(src/lib.rs:447, src/device.rs:528, src/ffi.rs:72). Execution here begins
at the C entry point for valid MXFP4 geometry and its own rejection cases.

The generated include concatenates unchanged lines of k08_columns.cu:
36 (namespace), 42–59 (constants), 670–759 (storage parameters, kernels and
namespace end), 772–804 (spk_rt_w2_columns). Product kernels and their
dependencies are excluded. The fixture includes common.cuh and
sparkplug_columns.h directly. The original spk_launch_alone calls
spk_launch_as. Its configuration and argument pointers are checked before
forwarding to the emulator's launch_ex.h. The test keeps SPK_CUDA active.
It implements only the exact ordered clear, synchronization, counter read
and pitched copies on a single synchronous CPU stream. Any other sequence
fails. The emulator supplies uint32 atomicAdd, block barriers and one
block's static shared arrays per host thread. Alignment violations stop
the run. No consumer files are modified.

reference.h generates the Rust test's records and defines the output by
individual nibbles, row extrema, two-bit deltas and a row-ordered far list.
Both populations use 12 experts and scratch for 12, 5, 1 or 15 experts.
Check all 40,108,032 record bytes, stats, counters, launch sequence, guards
and the entire last scratch image including untouched slots. Poison scratch
again before rereading the records. The schedules start at seed 133.
Exercise five pre-launch refusals and two invalid exponent count-only
returns. In separate processes flip one input bit after freezing the oracle,
at row 133 of expert 11 in the short final batch for room 5. Code column
34 must change the high nibble at record-buffer offset 38449986. Scale
group 17 is in a crowded tile and must change byte 40026769. Both
controls require the precise first mismatch and exit 1.

Synthetic CPU evidence only. No Rust execution, device memory ordering,
GPU parity, product arithmetic or production coverage.
