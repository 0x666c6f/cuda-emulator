# Copies with a pitch or height of 0

Spark A GB10 gate 1761 captured two identical 3,868-byte traces under CUDA 13.5.79. `cases.inc` has 22 boxes, each through `cuMemcpy3D`,
`cuMemcpy2D`, `cuMemcpy2DUnaligned`, the async calls, and a stream that records a graph.

- A pitch of 0 means the x offset plus the width, and a height of 0 the y offset plus the rows. The base left the offset out, so a copy with
  both an offset and more than one row read or wrote the wrong bytes and returned success.
- A row that ends past a given pitch, or rows past a given height, return INVALID_VALUE (1) and move nothing. This holds for one row too.
  The base copied them. While a stream records, the call makes no node and the capture goes on.

Not here: copies with CUDA arrays, and the 2D and 3D copies of the Runtime, which have no such defaults.
