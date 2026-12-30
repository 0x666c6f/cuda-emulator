# Access of memory that is not virtual memory

Spark A GB10 gate 1880 captured two identical 3,347-byte traces under CUDA 13.5.79. Only addresses are asked for. No memory is read or written.

- `cuMemGetAccess` succeeds for all memory of CUDA with flags 0: device, pitched, managed, pinned, async, pool and registered memory, at the
  first, second and last byte. The base returned INVALID_VALUE (1).
- Memory that CUDA does not know returns 1, also after it is unregistered, and the flags become 0. The base left them alone.
- The device, HOST and HOST_NUMA with any id may ask. Other locations return 101, and the flags stay as they are.

Not here: addresses after the end of an allocation, freed memory, and addresses in a reservation.
