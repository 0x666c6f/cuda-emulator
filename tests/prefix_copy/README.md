# Prefix and suffix of a 40-token sequence

A small kernel copies the first tokens of a made-up sequence to one buffer and the rest to another, on
the CPU emulator. The checker compares every byte. The splits are 1, 17 and 39.

## Run

Linux, GNU C++17 and Python 3.8 or later, from the root of this repository:

```sh
out=$(mktemp -d) &&
nice -n 15 g++ -std=c++17 -O2 -ffp-contract=off -fno-strict-aliasing \
  -U_FORTIFY_SOURCE -fno-extern-tls-init -Iemu -Iemu/include \
  emu/api.cpp emu/cuda_emu.cpp tests/prefix_copy/launch.cpp -o "$out/prefix_copy" &&
nice -n 15 python3 -B tests/prefix_copy/check.py "$out/prefix_copy"
```

It is a manual check. CMake and CTest do not know it.

## What is compared

The sequence is the bytes 0 to 159, four to a token. The tokens are opaque 32-bit words, not IDs of a
vocabulary. One grid has 2 blocks of 32 threads, so position 32 is the first one of the second block.

All launches use one arena of 736 bytes. Everything outside the sequence is 0xEE before the launch.

| Bytes | Content |
| --- | --- |
| 0–63, 224–287, 448–511, 672–735 | guards |
| 64–223 | sequence |
| 288–447 | prefix slot |
| 512–671 | suffix slot |

Afterwards the sequence, the guards and the unused end of each slot must be as they were. End offsets
below are exclusive.

| Split | Prefix, 288 to | Suffix, 512 to | First suffix byte | With the fault | Wrong bytes |
| --- | --- | --- | --- | --- | --- |
| 1 | 292 | 668 | 0x04 | 0x00 | 156 |
| 17 | 356 | 604 | 0x44 | 0x40 | 92 |
| 39 | 444 | 516 | 0x9c | 0x98 | 4 |

The fault, `early`, reads the suffix from one token too early, at `split - 1`. Its length stays right, and
so do the prefix, the sequence and the guards. The checker holds the faulty arena to its predicted bytes too.
The expected ranges are literals in [check.py](check.py); the launcher does not have them.

No fault damages a guard, so a pass does not show that the guard comparison would catch one.
