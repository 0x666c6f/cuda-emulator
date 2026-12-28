# Unsigned atomic maximum

Define `CUDA_EMU_ATOMIC_MAX_U32` before including `cuda_builtins.h`.
The operation returns the old word, including for a tie or a smaller input.
Global pointers must refer to live writable words. As with the other atomics,
the emulator cannot validate arbitrary host allocations or model device ordering.

Build target `atomic_max_u32` with testing enabled. The focused CTest filter
`^(reject_)?atomic_max_` covers global and shared old/store pairs, guard words,
unsigned comparisons and six access refusals.
