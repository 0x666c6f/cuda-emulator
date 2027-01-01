# Allocations, frees and waits while a stream records

Spark A GB10 gate 2078 captured two identical 6,029-byte traces under CUDA 13.5.79. Allocations are 64 bytes to a few rows, and no memory is
read or written.

- Allocations, frees, `cuGraphInstantiate`, and waits for a stream or queries of it return STREAM_CAPTURE_UNSUPPORTED (900) and end the
  recording: in global mode from any thread, in thread-local mode from the thread that records, in relaxed mode never. It does not matter
  whether the recording stream is CU_STREAM_NON_BLOCKING.
- `cuCtxSynchronize` and `cudaDeviceSynchronize` do so in each mode and from any thread.
- One call ends all recordings that it must not run beside. They stay errors until cuStreamEndCapture, and the calls return 900 until then.
- A refused allocation gives null back. A refused free leaves the memory allocated, and it can be freed later.
- `cudaMalloc`, `cudaMallocHost` and `cudaMallocManaged` of size 0 are not refused. `cudaMallocAsync` of size 0 and frees of null are.

The base knew this for waits in global mode only, and forgot it after the first call.

Not here: allocations on the stream that records, which become nodes, registration of host memory, pools, arrays and modules.

Rechecked on main 01a03b07 (31 Dec): merged there together with #1254, #1289, #1300, #1313 and #1324, this folder's tests and all of this pull request's named tests passed in Release, with 270 of the 275 driver_, runtime_, cu_, inline_ptx_, ptx_, kernel-name, libcu++ and CCCL tests (the 5 others are heavy PTX tests that hit their time limit at machine load 140 and are rerun on their own). The earlier hosted jobs were cancelled at the 30 minute limit of that time; this head reruns both checks on the repaired main.
