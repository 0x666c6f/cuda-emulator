# Which context is current, and how long the primary context lives

Spark A GB10 gate 2155 captured two identical 23,182-byte traces under CUDA 13.5.79. Allocations are 64 bytes, and no memory is read or
written. Two contexts of cuCtxCreate live from start to end.

- cudaSetDevice puts the primary context in the place of the current one, also of one from cuCtxCreate. cudaGetDevice makes no context
  active. cudaSetValidDevices takes the current context off the stack. All other runtime calls here use the current context, and take the
  primary one only if there is none.
- The primary context lives until the last reference goes. A release without a reference is INVALID_CONTEXT. A reset keeps the references.
- The runtime holds one reference. After a program gave it back, the runtime takes one again only if none is left.
- After the last release or a reset the primary context stays current where it was. Driver calls then return CONTEXT_IS_DESTROYED, but
  cuCtxGetDevice and cuCtxGetFlags work, and the next runtime call makes the context active again, with the same handle and a new number.
- cudaDeviceReset does nothing unless the primary context is current and active.
- Streams, events and memory of other contexts outlive a reset of the primary context.
- An event can be recorded only in streams of its own context, also while a stream records, and times need two events of one context.
  Waits work across contexts.
- cuCtxPushCurrent of null is INVALID_VALUE, and cuCtxPopCurrent without a context leaves its output alone.

647 rows, of them 300 steps of a pseudo-random program.

Not here: contexts after cuCtxDestroy, graphs, pools and recordings of other contexts across a reset, green contexts, more than one thread.
