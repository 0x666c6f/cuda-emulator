# DSA window vs. single-row score scratch CPU fixture

[dsa_window.py](dsa_window.py) compiles and runs [dsa_window.cpp](dsa_window.cpp) against the
standalone emulator core (`emu/api.cpp` and `emu/cuda_emu.cpp`, public API 1 surface only) to
check multi-row window score staging against independent single-row launches at a `26000`-word
row stride with `0x7FC01234` untouched tails and `512`-byte buffer guards.

This is a narrow manual fixture: the rows of a window that is scored in one launch must have the
scores that they have alone. `CMakeLists.txt` and CTest do not know it. It is separate from the
[paged-table hole fixture](../paged_hole/paged_hole.md).

## Run

Requires little-endian Linux, GNU C++ with C++17 and Python 3.8 or later. From the repository root:

```sh
python3 -B tests/dsa_window/dsa_window.py --falsify
```

## What is compared

Up to four window rows share one staged `256`-position key span in shared memory across a
`24`-block × `256`-thread grid (`2` warps per window row). Every `scores` buffer uses
`scores_stride = 26000` `float` words (`104,000` bytes/row) initialized to `0x7FC01234` and is
framed by `512`-byte pre/post guards filled with `0xEE` (Run A) and `0x11` (Run B). Read-only
`keys`, `q_idx`, `head_w` and `ctl` allocations carry `512`-byte `0xA5` pre/post guards verified
after every launch, and `keys` is registered with `emu::weights` for `__ldg` bounds checks.

| Launch | `(first, rows, position)` | Payload bytes | Valid words/row | `0x7FC01234` tail words/row | Frozen SHA-256 |
| --- | --- | ---: | --- | --- | --- |
| `win_2_3000` | `(0, 2, 3000)` (`12 < 24` blocks) | `208000` | `[3001, 3002]` | `[22999, 22998]` | `a19eaef842e0051d80ba54e9ae4239b03051114aae8c2b617f44cbb5cdbef781` |
| `alone_2_3000_r0` | `(0, 1, 3000)` | `104000` | `[3001]` | `[22999]` | `9c793738809aa8ea8584814479ed45b7e2a1718f76c30599eb0af92f867f4c2a` |
| `alone_2_3000_r1` | `(1, 1, 3001)` | `104000` | `[3002]` | `[22998]` | `d26da040867e20daaa0f6ca98b7bfa5a5b296cd90849b40c7b64a1cff6e44b06` |
| `win_3_25990` | `(0, 3, 25990)` (`102 > 24` blocks, near-end) | `312000` | `[25991, 25992, 25993]` | `[9, 8, 7]` | `336df41fc4a7fe9a430af891989aef5b898422193aec3a703022b324e0bfb88f` |
| `alone_3_25990_r0` | `(0, 1, 25990)` | `104000` | `[25991]` | `[9]` | `2fc1ae03e75f799209927fce56a517662ee9a333e2fae452574bc7bab364ebe7` |
| `alone_3_25990_r1` | `(1, 1, 25991)` | `104000` | `[25992]` | `[8]` | `cff3bdaa750e2a743cd6bf3f455d0b0d92e4d5b15000c4b23255fe224bd1701c` |
| `alone_3_25990_r2` | `(2, 1, 25992)` | `104000` | `[25993]` | `[7]` | `572caf89cee5f0698618e69c184dec477f1f47a9fb3e41affdb4a5f7dd000f09` |

Pinned input blob (`520320` bytes): `561301b256df7cb9a346075844637c7dd8093c97c568c04b51253125e7cde9ec`.

## Predeclared fault byte offsets (`--falsify`)

Offsets are payload-relative bytes per launch `[win_2_3000, alone_2_3000_r0, alone_2_3000_r1, win_3_25990, alone_3_25990_r0, alone_3_25990_r1, alone_3_25990_r2]` (`< 0` in the `512`-byte pre-guard, `>= payload_bytes` in the `512`-byte post-guard):

| Fault | What changes | Predicted first differing bytes |
| --- | --- | --- |
| `wrong_stride_minus_one` | `row_stride = scores_stride - 1` (`25999` words; row 1 clobbers word `25999` of row 0's tail) | `[103996, None, None, 103996, None, None, None]` |
| `wrong_stride_plus_one` | `row_stride = scores_stride + 1` (`26001` words; word `26000` stays `0x7FC01234`) | `[104000, None, None, 104000, None, None, None]` |
| `window_row_bleed_one_past_valid` | Drops `c0 + s < vis0 + k` in shared span; row 0 writes one past valid (`3001`, `25991`) in windows only | `[12004, None, None, 103964, None, None, None]` |
| `one_past_valid_write_all_rows` | `vis0 = base_pos + 2`; every row writes one past valid into its `0x7FC01234` tail | `[12004, 12004, 12008, 103964, 103964, 103968, 103972]` |
| `one_short_valid_write` | `c0 + s + 1 < vis0 + k`; drops each row's final valid position (`3000..3001`, `25990..25992`) | `[12000, 12000, 12004, 103960, 103960, 103964, 103968]` |
| `window_reuses_row0_query` | Window rows `k > 0` read row `0`'s staged query `q_sm` | `[104000, None, None, 104000, None, None, None]` |
| `pre_guard_underflow` | `a.scores - 1` writes one word into the `512`-byte pre-guard | `[-4, -4, -4, -4, -4, -4, -4]` |
| `post_guard_overrun` | Scratch init `i <= total_words` writes `0x7FC01234` at byte `0` of the `512`-byte post-guard | `[208000, 104000, 104000, 312000, 104000, 104000, 104000]` |

## Limits

- Synthetic distinguishable dyadic FP32 scores only (`4` heads × `4` dims + power-of-two scale), and
  two `(rows, position)` pairs. Proves nothing about FP8 or BF16 conversions, a selection of the best
  rows, physical GPU behavior or timing.
