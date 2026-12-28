# Byte-level global race controls

This opt-in CPU diagnostic extends the existing dynamic shared-memory checker. There is no CUDA runtime or GPU.
Callers link `cuda_emulator::races`, include `shared_races.h`, and explicitly designate live device buffers:

```cpp
emu::clear_global_memory();
emu::register_global_memory(device_input, input_bytes);
emu::register_global_memory(device_output, output_bytes);
emu::run_grid(grid, block, dynamic_smem, kernel);
// Read and report both shared_accesses_checked() and global_accesses_checked().
emu::clear_global_memory();
```

Registration is local to the launching host thread and persists until cleared. Histories reset at every serial `run_grid`, not
at each CTA within a launch. The checker rejects null, zero, overflowing or overlapping registrations, registration/clearing
from a running lane, intersection with the shared region, and accesses crossing a registered range boundary. Unregistered
addresses are deliberately **not** considered device memory: this excludes host control structures, private fiber stacks and
unregistered pointers. A caller seeking full coverage must register every device global allocation including all writable/read
aliases (register the underlying allocation once); `global_accesses_checked()` only counts intercepted nonempty accesses to
those ranges. This is not a GPU-global bounds checker.

The byte shadow is sparse for global ranges (256-byte pages allocated only when accessed); metadata is shared across the bytes
of an instrumented access. It retains a last plain write and causal read/atomic witnesses. Same-lane program order, completed block
barriers and actual participants of warp barriers order accesses. Whole-block/whole-warp phases use compact epochs; partial-mask
barriers expand to vector clocks to preserve transitive publication across overlapping masks, then a completed block barrier
collapses the state again. Two different CTAs' accesses are never made ordered by the emulator's serial block traversal. The
supported, naturally aligned relaxed atomic operations on the same object are mutually compatible; atomics do **not** establish
memory ordering for other locations. Overlapping incompatible atomics with a write, atomic/plain conflicts and unsupported
nonrelaxed atomics in checked device memory refuse rather than claim parity. Both previous and current CTA/lane are identified in
a race diagnostic, with the first overlapping byte offset and registration index for global memory.

`check.cpp` uses three block traversal modes and three seeds. It covers distinct and overlapping bytes, RAW/WAR/WAW across
lanes, warps and CTAs, read-read and disjoint controls, native block/warp barriers, relaxed atomics vs plain traffic, an atomic flag
that is not a fence, registered boundary/overlap refusals, launch reset, and unregistered memory exclusion. Its synthetic mask
clock tests call the verified-rendezvous hook directly; additional tests exercise the real `__syncwarp(mask)` scheduler, overlapping
masks, nonparticipants, independent readers, and full→partial→full and partial→block→partial transitions. Every expected refusal
runs in a child process and must terminate with `SIGABRT` and its diagnostic. All positive controls must exit zero with no diagnostic.

A write by any lane of the block to the source of a `cp.async` stops before it happens, from the issue until a wait completes the
copy. No barrier in between makes it legal. The message has the first byte, the overlap, the copy's group and the writer, and the
copy's thread if that is another one. A write that runs before the issue, with no barrier between the two, is a data race with the
copy. It is found at the next barrier or wait of the copying lane, after the write. `tests/async_barriers` has both, and
`async_barriers_unissued_O*` links the same objects without the look before a barrier: it misses only writes that ran first.
Not looked for: a source that is not registered or is in shared memory, and copies of a launch from another host thread.

The instrumentation only sees accesses reported by the host compiler and explicitly instrumented operations. Unsupported library
calls, uninstrumented translation units, host-optimized-away accesses, paths not exercised, device-only instructions, static shared
arrays outside the dynamic region, real CUDA async execution and cross-kernel/stream concurrency are not fully modeled. Passing
these CPU controls is not physical race freedom, device parity, or a hardware performance claim. The ordinary emulator target
remains unchanged unless linked with the opt-in checker; the checker itself can increase CPU time and shadow memory considerably.
