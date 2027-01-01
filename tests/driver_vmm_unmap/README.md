# One cuMemUnmap for several mappings

Spark A GB10 gate 1479 captured two identical 348-byte traces under CUDA 13.5.79. `cuMemUnmap` removes every mapping in the
range. The range may hold several mappings, holes, or no mapping at all. A range that cuts through a mapping returns
INVALID_VALUE (1) and removes nothing, also when it has other mappings that are whole. Null, zero, wrapping, unaligned and
unreserved ranges return 1.

The base accepted one exact mapping only: it refused the other ranges and left the memory mapped.

`check.py` states the rules as a model of six pages, compares the capture with it, and replays the capture on a relocated
package. Each trace row has the return code and which pages are still mapped. A range that continues past the end of its
reservation is not part of the capture.

Rechecked on main 01a03b07 (31 Dec): merged there together with #1254, #1289, #1300, #1313 and #1324, this folder's tests and all of this pull request's named tests passed in Release, with 270 of the 275 driver_, runtime_, cu_, inline_ptx_, ptx_, kernel-name, libcu++ and CCCL tests (the 5 others are heavy PTX tests that hit their time limit at machine load 140 and are rerun on their own). The earlier hosted jobs were cancelled at the 30 minute limit of that time; this head reruns both checks on the repaired main.
