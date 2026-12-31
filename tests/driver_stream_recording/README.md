# Calls on a stream that records a graph

Spark A GB10 gate 1547 captured two identical 3,649-byte traces under CUDA 13.5.79 for 56 calls. Each is made on a stream in capture, with
a set after it. Then the graph runs. The source has another value by then, which shows when a copy ran.

- 2D copies and sets, 3D sets, values to write or to wait for, and allocations from a pool become nodes. Nothing runs before the launch.
  A 3D set with a gap between its layers is one node for each layer.
- Peer copies, prefetches and discards return STREAM_CAPTURE_UNSUPPORTED (900) and end the capture: later calls return 901. This comes
  before a look at the other arguments, except for flags and the device numbers of the Runtime peer copies.
- Wrong arguments return INVALID_VALUE (1) and the capture goes on. Copies and sets of size 0 make no node.

The base ran these calls at once and left them out of the graph, so a launch did not repeat them, and nothing said so.

Batch copies have their own test. Not here: external semaphores, kernel launches, and copies with CUDA arrays.
