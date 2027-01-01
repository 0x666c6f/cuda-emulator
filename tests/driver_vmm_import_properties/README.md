# An allocation after export and import

Spark A GB10 gate 1942 captured two identical 512-byte traces under CUDA 13.5.79. The properties, codes and handles were the same in twelve more runs.

- An import says pinned memory of HOST_NUMA node 0 without handle types, also when the allocation was made on the device, and cannot be
  exported again. The base repeated the properties of the original.
- The file descriptor alone keeps the memory. An import works after the first handle and all others are released. The base returned
  UNKNOWN (999).
- Windows types return NOT_SUPPORTED (801) before the descriptor is looked at. Fabric handles are not tried: they are not descriptors.

The bytes are checked on the CPU only (`probe bytes`). On a GB10 an import is a cached view of the host: right after the device wrote
4 MiB of device memory, 9 of 12 runs read the old bytes through the import.
