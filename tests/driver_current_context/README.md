# Synchronize a context destroyed by another thread

The worker makes a context current and waits until the main thread destroys
it. On GB10, `cuCtxSynchronize` then returns `CUDA_ERROR_CONTEXT_IS_DESTROYED`
(709). The unmodified base returns 201. The empty-stack control also returns
201, so changing both errors to 709 would fail. In the same trace, the worker
observes and pops the destroyed handle and successfully synchronizes the
restored context. The main thread's surviving context remains usable.

Spark A gpuq gate 1361 captured two identical 242-byte traces with
CUDA 13.5.79. The installed CTest checks a separate expected transcript and
compares unchanged probe stdout with the frozen capture.
