# Indexed shuffle

CPU fixture, which CTest runs too, for the core's opt-in `__shfl_sync` with a source lane per receiver, in four
maps. [indexed_core](../indexed_core/README.md) has one map, and the refusals.

One block of 64 threads (two warps) runs with three scheduler seeds. Each warp
has its own sources in each map, and a block barrier follows each shuffle.

| Map | Warp 0, lane i reads | Warp 1, lane i reads |
| --- | --- | --- |
| 0, broadcast | 5 | 26 |
| 1, permutation | 31 - i | (13i + 7) mod 32 |
| 2, arbitrary | table with repeats | another table with repeats |
| 3, ends of the warp | 0 if i is even, 31 if odd | 31 if i is even, 0 if odd |

Each of the 256 sent bytes occurs once, so a received byte names its thread and
its place in the word. A word from the other warp cannot match. All 1024 received
bytes must equal the frozen words in `check.cpp`. Words are little-endian: byte 0
is the lowest, so 0xdf9f5f1f is the bytes 1f 5f 9f df.

The fault makes the whole warp use the source that lane 0 names. It must give
lane 0's word to every lane. The first wrong byte is 260 (0x1e to 0x1f), and 0,
248, 232 and 128 bytes are wrong in the four maps. Broadcast alone does not find it.

The limits are those of [indexed_core](../indexed_core/README.md). The fixture runs on no GPU. It says
nothing about device parity, memory order or timing.

Run from the repository root on Linux with GNU C++17.

```sh
out=$(mktemp -d) &&
g++ -std=c++17 -O2 -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init \
    -ffp-contract=off -Iemu -Iemu/include emu/api.cpp emu/cuda_emu.cpp \
    tests/indexed_shuffle/check.cpp -o "$out/check" &&
"$out/check"
```
