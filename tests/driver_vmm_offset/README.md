# VMM mappings of a physical allocation on GB10

Spark A GB10 gate 1413 captured two identical 57-byte traces under CUDA
13.5.79. A two-page physical allocation cannot be mapped as a one-page
prefix or by starting at a nonzero, granularity-aligned physical offset.
Both requests return NOT_SUPPORTED (801). Mapping the complete allocation
at offset zero succeeds and exposes distinct payload bytes 43 and 199.

The base accepted both partial requests and exposed the shifted byte as a
real alias. The installed CTest checks the independent expected transcript
and the raw GB10 capture using a relocated package.
