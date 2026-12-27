# Warp scratch diagnostics

Use `emu::scratch_store` for every aligned 32-bit store to a warp-private region and
`emu::scratch_load` for every unsigned byte, halfword or word read. A store must
initialize each word. A block owns fresh tracking state. A word belongs to one warp
for the whole block. Access through other pointers without these checks is invisible.
Do not mix raw and checked accesses to the same data.

A full `__syncwarp()` orders participating lanes. A completed block barrier orders
the whole block. A shuffle, ballot, ordinary load or matrix instruction may bring
lanes together in the CPU scheduler but does not publish scratch or permit reuse.
The checker records the writer and readers since the last barrier and refuses
unordered peer conflicts even if the CPU visits the writer first. It adds no waits.
It is an internal diagnostic, with the existing whole-warp participation and
instruction matching limits. It does not check partial masks, dynamic convergence
at different call sites, atomics, asynchronous copies or general device races.

In Sparkplug at daa208b9, k03_linear.cu lines 291 and 296 can replace words
still needed at 308 and 312. The MMA at 306 is not a scratch fence. For K04 the
INT4 stores at 713 and 718 and MXFP8 store at 769 precede peer reads without
an explicit barrier. A probe rendezvous at a prefetch can mask that problem and
is absent on a final group. A diagnostic ordered variant must publish after
stores and protect old readers before reusing a line. No such ordering is
inferred for unchanged source.

The raw controls count exactly one stale read and one premature overwrite per
lane pair across multiple schedules. The checked cases test both explicit
barriers and reject exchanges that merely happen to schedule all lanes together.
See the CUDA C++ Programming Guide 12.6, sections 7.6 and 7.22.
