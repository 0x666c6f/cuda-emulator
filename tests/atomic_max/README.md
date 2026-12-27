# Unsigned atomic maximum and S2 storage

Define `SPARKPLUG_EMU_ATOMIC_MAX_U32` before including `cuda_builtins.h`.
The operation returns the old word, including for a tie or a smaller input.
Global pointers must refer to live writable words. As with the other atomics,
the emulator cannot validate arbitrary host allocations or model device ordering.

Build target `atomic_max_u32` with testing enabled. The focused CTest filter
`^(reject_)?atomic_max_` covers global and shared old/store pairs, guard words,
unsigned comparisons and six access refusals.

## Optional pinned regression

From this repository on little-endian Linux with GNU C++17 and Python 3,
supply Sparkplug at `daa208b9142bcdd594e85aae89a371ba24d63e94` and a new build path.

    nice -n 15 python3 -IB tests/atomic_max/s2.py "$SPARKPLUG_ROOT" /tmp/new-s2-storage

The driver checks source hashes and takes lines 408–519 of `k08_s2.cu`
unchanged. The host calls both storage bodies through CPU fibers. Include
`s2_shared.h` in the same translation unit as those bodies. The adapter binds
the external bitmap and prefix array to one thread-local buffer with 1,024
payload bytes and 4,096 guard bytes. Check the binding before each grid.

The scalar oracle uses the byte layout in `k08_s2.cuh` without its helpers.
Three records have W1 far counts [3, 1674 or 1675, 1]. Each has a W2 all-255
row and a wide row. Compare all four little-endian counters followed by the
three complete 98,304-byte planes. Check both capacity cases in three block
orders. The overflow case contributes 24 mismatches. Flipping the last
in-capacity overflow byte contributes one. A last-writer mutant leaves the
image intact but reports a maximum of 1 or 3. Reject short or unrelated backing.

This test bypasses the runtime launcher. It supplies cleared buffers and calls
the bodies serially. The adapter discards `SPK_CUDA` calls and the emulator
ignores stream identity. This exercises neither stream dependencies nor
installation, expert arithmetic or device parity.
