# Async copy groups

[depths](depths/README.md) has the same question for waits of every depth in the spellings of CUDA and PTX, with the words of a GB10.

CPU fixture (CTest `async_groups`) for `emu::copy_async`, `emu::copies_commit` and
`emu::copies_wait`. It is synthetic.

One block of 64 lanes (two warps) runs with three scheduler seeds. Each lane
owns a 96-byte slot of shared memory and issues six aligned copies, A to F, of
16, 8, 4, 4, 8 and 16 bytes. Lane `i` follows schedule `i % 3`. `|` commits,
`.` is a block barrier and a digit N calls `copies_wait<N>`.

| Schedule | Steps | Ready at each wait |
| --- | --- | --- |
| 0 | `A\|BC\|\|DEF\|2.10` | ABC, ABC, all |
| 1 | `AB\|\|CD\|1.EF0\|0` | AB, ABCD, all |
| 2 | `\|ABCDE\|F\|2.10` | none, ABCDE, all |

The schedules commit four, four and three groups, one of them empty. Copies are
in flight across the barrier. In schedule 1, E and F are not committed at the
second wait.

After each wait a lane records its whole slot. The host compares all 18,432
recorded bytes with a table written by hand:

- 15,016 settled bytes: finished copies, copies not yet issued, and the 40 bytes
  of each slot that no copy may touch (0xc7).
- 3,416 pending bytes, which must hold the emulator's 0xa5 pattern. This is a
  contract of the emulator only. A device may show old, new or mixed bytes.

The last slot of lane 36 must also equal 96 frozen bytes, and the source must
not change.

Three faults, each in lane 36 only, must give the declared first wrong byte, the
declared number of wrong settled bytes and the whole predicted record:

| Fault | First wrong byte, first wait | Wrong settled bytes |
| --- | --- | --- |
| `copies_wait<3>` for `<2>` | 32, 0x84 to 0xa5 | 12 |
| Empty commit dropped | 32, 0x84 to 0xa5 | 12 |
| D written 4 bytes late | 52, 0xc7 to 0xa5 | 16 |

The faults are in the caller, not in the emulator. The fixture says nothing
about when a device makes copies visible, memory order, races or timing. It runs
on no GPU and establishes no device parity.

Run from the repository root on Linux with GNU C++17.

```sh
out=$(mktemp -d) &&
g++ -std=c++17 -O2 -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init \
    -ffp-contract=off -Iemu -Iemu/include emu/api.cpp emu/cuda_emu.cpp \
    tests/async_groups/check.cpp -o "$out/check" &&
"$out/check"
```
