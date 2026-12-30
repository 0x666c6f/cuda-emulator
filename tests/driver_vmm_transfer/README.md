# Copies and sets across VMM mappings

Spark A GB10 gate 1481 captured two identical 11,855-byte traces under CUDA 13.5.79: 19 operations of the Driver and Runtime
APIs, twelve combinations of access for two adjacent pages (none, read, read-write, second page not mapped), each inside the
first page and across the boundary. A transfer may cross adjacent mappings. Every page it touches has to allow it: read access
for a source, read-write for a destination. Otherwise the call returns INVALID_VALUE (1) and moves nothing, also for a copy or
set with rows whose first rows would be allowed.

The base refused each transfer across two mappings and crashed on a page without access.

`check.py` states the rule, compares the capture with it, and replays the capture on a relocated package. Three wrong rules
(writes to read-only pages, reads without access, a check of the first mapping alone) do not match the capture. A transfer that
starts at a reserved address without a mapping is not part of the capture. The emulator refuses it with 1. GB10 returned
ILLEGAL_ADDRESS (700) for `cuMemsetD8` there and stopped the process for two host copies; that is not modelled.
