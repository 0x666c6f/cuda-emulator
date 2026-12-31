# GB10 shared-memory query registers and SM ID range

On GB10, `%nsmid` reports the SM ID range of 48. It is independent of
grid shape and shared allocation. The two shared-memory query registers
use the compiled kernel's static byte allocation plus the launch's
dynamic bytes. Total rounds that sum up to 128 bytes. Aggregate adds
1,024 reserved bytes to the unrounded sum.

A host harness passes actual GB10 compiler metadata with
`emu::ptx::run_grid_with_static_shared`. A launch without metadata
fails closed if it executes either shared-memory query. The helper is
scoped to the calling thread and a single launch. Concurrent workers
with absent metadata fail closed, and no new architecture profile is
introduced. The layout is verified for GB10 only. CUDA 13.5.1 rejects
the aggregate query on sm_80 and accepts it on sm_90.

The corpus covers 3,072 launches across three kernels, both mov
spellings, both native assembler settings, and mutations of the SM
range, total rounding, and aggregate rounding. It checks the occupied
byte count and launch request before checking the register values.
