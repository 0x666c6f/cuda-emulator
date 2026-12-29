# Sparse unsigned coalesced-group scan wraparound

Spark A GB10 gate job 729 compiled the CUDA 13.5 probe for sm_121a.
Four blocks cover interleaved active lanes, a two-lane group and a
singleton. Each physical lane records compact rank, group size,
inclusive prefix and exclusive prefix. Inactive records keep all four
guard fields. The independently calculated oracle and raw capture are
both 3,072 bytes. Their SHA-256 is
`ba32036fdb1e18e2942988691ecb9f9e0b32f56d0ed2105972792bf4f38e1a30`.

Configure this directory with CMake and set CMAKE_PREFIX_PATH to an
installed cuda-emulator prefix. Build, then run CTest. The replay compares
all bytes under ascending, descending and seeded:17 scheduling and
rejects an unsigned prefix that incorrectly retains the carry at case 0,
physical lane 11 (compact rank 2).

The CPU fixture calculates prefixes from public coalesced-group metadata
and shuffle operations. It tests the captured contract without adding or
claiming coverage for a simulator scan overload.
