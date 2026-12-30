# One cuMemUnmap for several mappings

Spark A GB10 gate 1479 captured two identical 348-byte traces under CUDA 13.5.79. `cuMemUnmap` removes every mapping in the
range. The range may hold several mappings, holes, or no mapping at all. A range that cuts through a mapping returns
INVALID_VALUE (1) and removes nothing, also when it has other mappings that are whole. Null, zero, wrapping, unaligned and
unreserved ranges return 1.

The base accepted one exact mapping only: it refused the other ranges and left the memory mapped.

`check.py` states the rules as a model of six pages, compares the capture with it, and replays the capture on a relocated
package. Each trace row has the return code and which pages are still mapped. A range that continues past the end of its
reservation is not part of the capture.
