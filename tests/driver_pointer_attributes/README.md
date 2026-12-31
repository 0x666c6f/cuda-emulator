# Pointer attributes of ordinary memory

Spark A GB10 gate 1546 captured two identical 7,681-byte traces under CUDA 13.5.79: twenty attributes, asked one at a time and as a list,
for thirteen addresses in memory of `cuMemAlloc`, managed, pinned, registered and pool memory, in memory CUDA does not know, and for null.

- `MAPPING_BASE_ADDR`, `MAPPING_SIZE` and `MEMORY_BLOCK_ID` are about the piece of memory behind an address: whole pages of 2 MiB for an
  allocation, whole host pages for registered memory, pieces of 32 MiB for a pool. A large pool allocation has more than one piece.
- Only memory of `cuMemAlloc` can be shared by the old IPC functions or used by hardware decompression.
- Pool memory names its pool and handle types, also after `cuMemPoolDestroy`, and has no context. Managed memory has `SYNC_MEMOPS` set.
- For unknown memory a single query returns INVALID_VALUE (1) and leaves the output alone. A list gives the pointer itself, device -1, and
  leaves the outputs for the range alone.

The base returned NOT_SUPPORTED for eight of these attributes, and answered single queries for unknown memory.

GB10 puts small allocations together in one piece. Here each has its own, so the test takes the first of each kind. Not here: peer-to-peer
tokens, `LOCALITY_DOMAIN_ORDINAL`, and pools whose access was changed.
