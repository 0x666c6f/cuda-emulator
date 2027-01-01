# Sizes of copies and sets

Spark A GB10 gate 1802 captured two identical 12,748-byte traces under CUDA 13.5.79. `cases.inc` has 91 cases of sets in one, two and three
dimensions and copies of the Driver and the Runtime, each at once, async, and on a stream that records a graph.

- With nothing to copy or set, a call succeeds and records no node, whatever its kind, types, pointers and pitches are.
- The pitch of a single row to set does not count. A single row to copy can have pitch 0, but no other short pitch.
- `cudaMemcpy2D` looks at short pitches (12) before the kind (21), and `cudaMemcpy3D` at the kind, and then at the pointer and pitch of each side.
- Unknown types of memory return INVALID_VALUE (1). The base took them for device memory.
- A box that ends past the allocation where it starts is refused. The base looked at each row alone, so a row that starts after the end of the
  allocation was written.
- A recorded set with a null address or an end past the allocation becomes a node, and `cuGraphInstantiate` returns 1.
- The bytes of a single row count modulo 2^64, and layers that wrap around to the same rows are copied. The base crashed on the first.

GB10 faults on some sizes that wrap around, and leaves out others without an error. They are refused here before anything moves, which the
replay checks on the CPU only.

Not here: copies with CUDA arrays, and the offset in the default pitch of Driver copies, which has its own test.
