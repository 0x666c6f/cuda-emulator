# Wide XOR reduction in a four-thread tile

Spark A GB10 job 1106 captured the CUDA 13.5 public `reduce` overload
with `cooperative_groups::bit_xor<unsigned long long>`. The upper
and lower words cancel independently. The four results are
0x4000002000000000, 0x20, 0x800000000000000a and 0.

Each active tile member writes the full 64-bit result. The remaining
112 lanes keep their sentinel values, and all 256 guard words match.
The low-word-only control changes eight results across two tiles.
Both GB10 captures contain 2,048 little-endian bytes.

Configure this directory with CMAKE_PREFIX_PATH pointing to an installed
cuda-emulator prefix, build, and run CTest. The installed replay uses
ascending, descending and seeded:17.

SHA-256 digests:

- `gb10.bin` → `9b9a8ea9c0bfd2ee11d631bcdc22bf918f82b057517bff8a897e139fa2f38669`
- `gb10-control.bin` → `747e562b764bbe7140bf267d51dee253f30b81bb01f2f27ecececac21ac7dfd4`
