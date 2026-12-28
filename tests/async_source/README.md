# The source of a cp.async in flight

Synthetic CPU tests. No GPU ran.

```sh
cmake -S . -B build && cmake --build build --parallel 2
ctest --test-dir build -R '^async_(source|legal|fibers)' --output-on-failure
```

`check.cpp` makes one ordinary store to the last source byte of a copy of 4, 8 or 16 bytes, at byte 19, 23 or 31. It calls no
function of the [race check](../global_races/README.md) for it, so the check only knows of the store if the compiler reports
it. One object at each of `-O0`, `-O2` and `-O3` is linked twice. Each case runs in a process of its own.

| CTest | Linked with | Copy in flight | No copy | After the wait |
|---|---|---|---|---|
| `async_source_O*` | `cuda_emulator::races` | stops with the whole message | reported, then refused by the page | stored, two accesses counted |
| `async_source_removed_O*` | the same without its look at a store | reported, then refused by the page | the same | the same |
| `async_source_plain` | `cuda_emulator::cuda_emulator` | refused by the page, not reported | the same | stored |

Where the page refuses the store, it is read-only: the store faults at exactly that byte and changes nothing. CMake makes the
library of the second row from `emu/shared_races.cpp` by switching off one call, and fails if the call is not there.

`legal.cpp` has 12 legal cases of one lane: a stable source, a store after the wait, and one on either side of the source before it.
It compares both 64-byte buffers whole and must find a copy that lands one width late.

`fibers.cpp` does this in 64 lanes at the same time, with three scheduler seeds. A block barrier makes sure that all copies are in
flight before the first wait. Lane `i` copies `4 << i % 3` bytes. `i / 3 % 4` selects no store, one before or behind the
source, or one to its last byte after the wait. All 8192 bytes must match, and a copy from another lane's slot must be found.
With the race check it must also run without a stop, with 110 global accesses counted.

Only the copying lane stores to its source here. [`async_barriers`](../async_barriers/check.cpp) has other lanes and barriers.
These tests say nothing about when a device reads the source, or about timing.
