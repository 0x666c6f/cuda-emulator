# What the APIs say about a pointer into a VMM reservation

Spark A GB10 gate 1517 captured two identical 2,861-byte traces under CUDA 13.5.79. They have an address in five states: before and after
the mappings, in a mapping without access, one to read only, and one to read and write. For each there are twenty attributes, asked one
at a time and as a list, `cuMemGetAddressRange`, `cudaPointerGetAttributes`, and an attempt to set `SYNC_MEMOPS`.

- A mapped address is device memory of device 0. Its range is the whole reservation. Its mapping size and base are those of the mapping.
- Without access there is no address range (NOT_FOUND, 500) and no device pointer, and the type is still device memory.
- Without a mapping each single query returns INVALID_VALUE (1) and leaves the output alone. A list query gives defaults.
- The buffer id belongs to the mapping, the block id to the allocation. The test compares ids for equality, not their numbers.

The base said that mapped memory is not mapped, belongs to device -1 and has no memory type.

Not here: peer-to-peer tokens, and `LOCALITY_DOMAIN_ORDINAL`, which the driver of the GB10 refuses. The attributes from 14 on are still
not supported for memory of `cuMemAlloc` and the like.
