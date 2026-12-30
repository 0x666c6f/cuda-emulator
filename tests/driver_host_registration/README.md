# Registering host memory, and its device pointers

Spark A GB10 gate 1574 captured two identical 1,742-byte traces under CUDA 13.5.79 for eleven kinds of address, with the Driver and the
Runtime API.

- Memory of CUDA cannot be registered: device, pool, managed, pinned and VMM addresses return INVALID_VALUE (1).
- Unregister returns 1 for an address inside a registration or in memory of CUDA, and HOST_MEMORY_NOT_REGISTERED (713) for other memory.
- Each address of the host is its own device pointer, registered or not. Managed memory returns 1 with a null output.
- Registered memory always has the DEVICEMAP flag and keeps PORTABLE. Managed and mapped VMM memory have flags too.

The base registered memory of CUDA a second time, and had no device pointer for memory of the host that was not registered.

Not here: IOMEMORY and READ_ONLY registrations. The driver of the GB10 refuses READ_ONLY with 801.
