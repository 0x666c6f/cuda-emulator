# VMM access changes require whole mappings

Spark A GB10 gate 1415 captured two identical 144-byte traces under CUDA
13.5.79. A permission change covering either half of a two-page mapping
returns INVALID_VALUE and leaves both queries unchanged. A range extending
into a reservation hole also fails. Changing the whole mapping to read-only
and back to read-write succeeds, preserving distinct payload bytes 61 and
173. The initial rejected write grant leaves both pages at no access.

The base returned success for the three partial requests. It changed host
protection on just part of the range while reporting the new permission for
the entire mapping. The installed CTest checks the independent expected
transcript and replays the raw GB10 trace using a relocated package.
