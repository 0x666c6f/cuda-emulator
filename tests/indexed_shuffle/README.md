# Indexed shuffle

Manual CPU fixture for `__shfl_sync` with a source lane per receiver. It is
synthetic and maps to no consumer test.

The emulator does not support `__shfl_sync`, and this fixture does not change
that. It tests the local shim of [head_zero_ties](../head_zero_ties), which is
built on the internal `emu::warp_op`. The commands below cut the shim unchanged
from that file and check its SHA-256. If the shim changes, review it and freeze
the new hash.

One block of 64 threads (two warps) runs with three scheduler seeds. Each warp
has its own sources in each map, and a block barrier follows each shuffle.

| Map | Warp 0, lane i reads | Warp 1, lane i reads |
| --- | --- | --- |
| 0, broadcast | 5 | 26 |
| 1, permutation | 31 - i | (13i + 7) mod 32 |
| 2, arbitrary | table with repeats | another table with repeats |

Each of the 256 sent bytes occurs once, so a received byte names its thread and
its place in the word. A word from the other warp cannot match. All 768 received
bytes must equal the frozen little-endian words in `check.cpp`.

The fault makes the whole warp use the source that lane 0 names. It must give
lane 0's word to every lane. The first wrong byte is 260 (0x1e to 0x1f), and 0,
248 and 232 bytes are wrong in the three maps. Broadcast alone does not find it.

## Limits

- **Mask:** only `0xffffffff`, with all 32 lanes at the shuffle. The shim stops on
  another mask. CUDA also allows part of a warp.
- **Source:** only 0 to 31. The shim stops on a larger one. CUDA wraps it.
- **Width:** 32-bit values, tested as `uint32_t`. The shim does not compile for
  other sizes. It has no `width` argument, so there are no subgroups of a warp.

These refusals are read from the shim, not tested here. The fixture runs no
consumer kernel or GPU. It says nothing about device parity, memory order or
timing.

Run from the repository root on Linux with GNU C++17 and GNU sed.

```sh
out=$(mktemp -d) &&
sed '/^namespace {$/,$!d;/^  return r;$/{n;q}' \
    tests/head_zero_ties/head_zero_ties.cpp > "$out/shim.inc" &&
echo "8511325113159b4d46e6f01cc58db448be22917f1ec6b9280f54ef052457c61b  $out/shim.inc" |
    sha256sum --check --strict &&
g++ -std=c++17 -O2 -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init \
    -ffp-contract=off -Iemu -Iemu/include -I"$out" emu/api.cpp emu/cuda_emu.cpp \
    tests/indexed_shuffle/check.cpp -o "$out/check" &&
"$out/check"
```
