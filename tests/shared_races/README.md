# Races in shared memory

These tests hold the [race check](../../docs/CUDA_SCOPE.md#opt-in-race-check-for-shared-memory) to its rules, and every other
program to having no part of it:

```sh
cmake -S . -B build && cmake --build build --parallel 2
ctest --test-dir build -R shared_races --output-on-failure
```

`check.cpp`, linked with the check at `-O0`, `-O2` and `-O3`:

- 46 small kernels with two warps and three blocks, each with 8 seeds in a process of its own. In the 34 with a race the
  process must stop, and name the two kinds of access. The 12 others must run to the end with the right values.
- Among them: a store that another lane loads behind nothing, a shuffle, a ballot, an `mma` or an `ldmatrix`; a store over what
  another lane may still read; the same with `__syncwarp`, `__syncthreads` or `__syncthreads_or`; `__syncwarp` between lanes of
  two warps; neighbouring bytes and overlapping sizes; copies of a fixed size, which the compiler may write without a call;
  `ldmatrix` rows and atomics; and a `cp.async` that races where it is issued, or only where the thread waits for it.
- One more that uses only global memory and its stack, of which nothing is checked. Each launch counts its accesses anew.
- 600 kernels drawn at random, with loads, stores and atomics of 1, 2 and 4 bytes. The test decides from the definition, pair by
  pair, whether each one has a race. The process must stop in exactly those.

The same file without the check, `shared_races_off`: all kernels run to the end, also those with a race.

`cp_async.cpp` has two kernels: `cp.async`, wait, shuffle, `ldmatrix` of another lane's row; and `cp.async` issued to a row that
another lane may still read, with a block barrier before the wait.

| Linked with | Must |
|---|---|
| `sparkplug::cuda_emulator` | run both to the end with the right values |
| `sparkplug::cuda_emulator_races` | stop in both |
| the same, with one file compiled without the check | stop at the first launch |

`absent.cmake` reads the symbols of every test program that does not link the check. None may define a function of the check, or
its own `memcpy`, `memmove` or `memset`.

All kernels are synthetic. No GPU ran.
