# What an allocation gives back

Spark A GB10 gate 1803 captured two identical 3,013-byte traces under CUDA 13.5.79: twelve ways to allocate, each with four sizes, wrong flags,
no context, no `cuInit`, and 22 pitched and 3D sizes. Memory is only allocated and freed.

- A call that fails sets its output to null, also without `cuInit` or a context. The base left the old address there, which a program that does
  not look at the result then uses or frees again.
- `cuMemAllocHost`, `cuMemHostAlloc`, `cuMemAllocAsync` and `cuMemAllocFromPoolAsync` of size 0 succeed with null. `cuMemAlloc` and
  `cuMemAllocManaged` do not. The Runtime does not look at the flags of size 0.
- Pitched sizes count modulo 2^64. What is left can be 0, which returns INVALID_VALUE (1), or fit, which succeeds with less memory than the
  numbers say. Too large is MEMORY_ALLOCATION (2).
- The pitch comes back also after a failure for the size. `cudaMalloc3D` then leaves xsize and ysize alone.

Not here: `cuMemAllocAsync` and `cuMemAllocFromPoolAsync` without a context, and allocations on a stream that records.
