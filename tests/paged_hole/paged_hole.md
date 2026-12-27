# 256-entry paged-table unmapped-hole synthetic CPU fixture

[paged_hole.py](paged_hole.py) compiles and runs [paged_hole.cpp](paged_hole.cpp) against the
standalone emulator core (`emu/api.cpp` and `emu/cuda_emu.cpp`) and compares its captured outputs
with independently computed bytes whose SHA-256 digests are literals in the script. It is a manual
standalone check: `CMakeLists.txt`, `CTest`, `emu/` and `adapters/` are untouched, and no external
repository checkout is needed.

## Run

Requires Linux, GNU C++ with C++17 and Python 3.8 or later. From the repository root:

```sh
python3 -B tests/paged_hole/paged_hole.py --falsify
```

Without `--falsify` it runs only the unmodified fixture across two pre-launch scratch fills (`0xEE`
and `0x11`) and two warp-scheduler RNG seeds. With `--falsify` it also builds 11 mutated copies of
the C++ source in a temporary folder and verifies that every fault produces `MISMATCH` at its
predicted first wrong byte in both runs.

## What is compared

All four cases use a 256-entry `uint32_t` page table (`kTableEntries = 256`, `kPageTokens = 256`
positions per page, `0xFFFFFFFF` unmapped sentinel) across two layers, with `512`-byte `0xA5`
guards around state and table allocations and `512`-byte fill guards around output captures:

| Case | Payload bytes | Frozen SHA-256 | What it checks |
| --- | ---: | --- | --- |
| `inorder_hole` | `115200` | `a1d65ed392a8d6b2462e889d12a63b2ab430ac2adae95fa46eed109fee8612b1` | 1024-row prefill across pages `0..3`, unmap page `1` (`[256, 512)` -> `0xFFFFFFFF`), post-unmap read suppression on prefill selection, positive mapped step at `1024`, suppressed hole write/scan/attend at `[261, 262]`, past-capacity step at `[1536, 1537]`, intact stale physical page `1`, `0xA5` logical tail `[1025, 1536)` and non-state scratch writes |
| `shuffled_spare_guards` | `107328` | `02b976579da833b78b0a7d68eb3e3331e4aa089a5259b6ea58a8c262ca1f513e` | SplitMix64-shuffled 6-page slot in a 9-page pool with three unreferenced `0xA5` spare pages (`[0, 1, 8]`), `0xA5` logical tail `[1025, 1536)`, bit-identical output when physical hole page `3` is filled with quiet `NaN` (`0x7FC00001`), zero hole read/write counts and non-zero mapped page `4` read/write counts |
| `boundary_crossing` | `66592` | `c2fc67f2d9f91270b325db20389964008f7987dfbcee1d7d9ecf0ab8060869da` | Two 4-row windows `[254..258)` and `[510..514)` crossing into and out of `0x5A`-filled hole page `1`: mapped edges `254, 255, 512, 513` written and read, hole edges `256, 257, 510, 511` suppressed, `0x5A` physical hole page and `0xA5` spare pages intact |
| `table_256_high_entry` | `33312` | `9b09a76653f4619d21d7da912abca3362927115503db54b2297128cfd2d36ac1` | Full 256-entry table with entry `0 -> phys 2`, entries `1..254 -> 0xFFFFFFFF`, entry `255 -> phys 1`, spare pages `0` and `3` at `0xA5`, positive mapped writes/reads at `0`, `65534` and `65535`, and suppression at `65536` |

Pinned input blob (`133696` bytes): `4f625ce7666f108e8d1cf46c292c88f9c754e382551512bf3c5d8b00e8370a98`.

## Fault predictions (`--falsify`)

| Fault | Predicted first wrong byte `[inorder, shuffled, boundary, high256]` |
| --- | --- |
| Remap `0xFFFFFFFF` hole to physical page `0` | `[162, 160, 17152, 33166]` |
| Mask page entry to low bits dropping `0xFFFFFFFF` | `[2, 0, 32, 33166]` |
| Stale physical page read and written on unmapped hole | `[98466, 8192, 25344, 33166]` |
| Unmapped append clobbers `0xA5` spare pool page at record `5` | `[41120, 16544, 33536, 8576]` |
| Past-capacity append clobbers `0xA5` spare pool page at record `0` | `[40960, 16384, None, None]` |
| Off-by-one step window clobbers `0xA5` logical tail at `1025` | `[32800, 73728, 352, 32]` |
| Suppress positive mapped writes too | `[0, 106432, 32, 0]` |
| Skip non-state scratch output on unmapped hole step | `[115056, 106800, 66368, 33216]` |
| `uint8` page-index wrap on 256-entry table at `65536` | `[None, None, None, 2]` |
| Scan scores unmapped hole finite instead of `-INFINITY` | `[114688, 106432, None, None]` |
| Attend drops high-bit hole mask and reads page `0` | `[114945, 106702, 66318, 33166]` |

## What a pass does not show

- Not that `paged::a_page_that_is_not_mapped_is_neither_written_nor_read` passes on Sparkplug's
  `k11_dsa.cu` K11/K12 tensor-core kernels, adapter, engine or a physical GPU.
- Nothing about BF16 `m16n8k16` tensor-core MMA, FP8 `e4m3x2` conversions, 16-byte global sector
  gathers, device memory ordering, occupancy or speed.
