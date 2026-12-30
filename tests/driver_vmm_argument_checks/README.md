# Arguments of the virtual memory calls

Spark A GB10 gate 1883 captured two identical 6,496-byte traces under CUDA 13.5.79. No memory is read or written.

- `cuMemMap` looks at null, size 0, flags and the handle first (1), then refuses all but the whole allocation (801), and only then looks at
  the address (1).
- `cuMemSetAccess` checks the whole list first: an unknown location, another device or wrong flags return 1. Then the entries apply in order,
  up to the first one that gives the host access, which returns 801. The entries before it stay applied. "No access" for the host does nothing.
  Each mapping of a range gets the whole list before the next one, so that 801 leaves the later ones as they were.
- `cuMemGetAccess` gives the host the access of the device, and a NUMA node none. Without a mapping it returns 1 and sets the flags to 0.
- `cuMemAddressReserve` takes every power of two as alignment, with 2 MiB as the least. From 2^47 on there is no such address (2), and
  from 2^58 on the alignment is refused (1).
- `cuMemCreate` returns 1 for an unknown location and 101 for a device that is not there. Windows and fabric handles are refused, and
  2^50 bytes are too much.
- `cuMemGetAllocationGranularity` looks at the option only.

Not here: allocations in host memory, and a mapping that crosses the end of its reservation, which the emulator refuses.
