# Limits, flags and the cache setting of a context

Spark A GB10 gate 2131 captured two identical 83,733-byte traces under CUDA 13.5.79. Nothing is launched, and sizes stay below 8 MB.

- The printf buffer is rounded up to 256 bytes and has 384 KB at least, the malloc heap 64 KB and 4 MB, the persisting L2 cache 1.5 MB.
  Pending launches stay between 32 and 599,186. An L2 fetch granularity above 128 is INVALID_VALUE.
- The stack is rounded up to 16 bytes. A query gives the rounded size only if the call changed it: after 1000 it gives 1008, and after a
  second 1000 it gives 1000.
- The shared memory limit (101,376) and the CIG limit (0) can be read, and to set them is NOT_PERMITTED. The synchronize depth and the CIG
  fallback are UNSUPPORTED_LIMIT.
- Flags with two ways to schedule are INVALID_VALUE. A context keeps or lacks MAP_HOST as it was made. The primary context always has it,
  cuDevicePrimaryCtxGetState never shows it, and cuDevicePrimaryCtxSetFlags refuses it.
- cuDevicePrimaryCtxSetFlags also works while the context is active. cudaSetDeviceFlags does too, and is INCOMPATIBLE_DRIVER_CONTEXT while a
  context of cuCtxCreate is current. cudaInitDevice looks at its flags only with cudaInitDeviceFlagsAreValid, and makes
  the primary context active, not current.
- cuCtxSetFlags on the primary context leaves the flags of the device alone, but SYNC_MEMOPS shows there until it is taken back.

1,381 rows, of them 300 pseudo-random limits and 400 pseudo-random flags.

Not here: COREDUMP flags, a stack above 64 KB, and what the limits do to a kernel.
