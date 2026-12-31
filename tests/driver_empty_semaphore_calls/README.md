# External semaphore calls without semaphores

Spark A GB10 gate 1939 captured two identical 4,505-byte traces under CUDA 13.5.79, with the Driver and the Runtime. No semaphore is made: a GB10
takes them from other devices only.

- `cuSignalExternalSemaphoresAsync` and `cuWaitExternalSemaphoresAsync` on the default stream, while a stream records that it waits for,
  return STREAM_CAPTURE_IMPLICIT (906) and end the recording of all such streams, until `cuStreamEndCapture`. Streams made with
  CU_STREAM_NON_BLOCKING go on. The base returned INVALID_VALUE and left the recordings alone.
- This and an invalid capture of the stream itself (901) come before the arguments.
- A signal or wait node may have no semaphore. Its arrays may then be null, it launches and does nothing, and its parameters come back with
  arrays that are not null.
- An unknown type of semaphore returns 1, also a timeline without a descriptor.

Not here: a count above zero with a null array makes a GB10 crash when a node is added. The emulator returns 1.
