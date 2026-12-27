# Invalid final exponent

Manual CPU fixture for `columns::a_tensor_with_an_exponent_of_0_or_255_is_left_alone`.
The input follows `records(|_| 2)` in Sparkplug's `crates/sparkplug-cuda/tests/columns.rs`
at `eff3b1e192c37b7dc3b488ab34ab483c58a8927a`. The test uses only this repository.
It runs a test-local classifier on the emulator. Its trace describes that classifier alone.
It does not execute the consumer's kernel, runtime, or a GPU.

From the repository root, on little-endian Linux with GNU C++17 and Python 3.8 or newer, run

```sh
python3 -IB tests/columns_exponent/check.py
```

The script compiles into a fresh temporary directory. Exit 0 requires a match and two
rejected compiled variants for each exponent. Every variant runs in a separate process.

## Expected observations

Python builds 12 records and sets byte 40,108,031 to 0 or 255. Before the change the
byte is 118. The seed picks 177 far rows. The last row becomes both far and invalid.
Python predicts all 9,216 row flags from the seed and this change. C++ instead scans
the 128 scale bytes per row and tests the exponent span and extrema. The fullest tile
has 10 far rows, below the limit of 24. Neither case exercises a crowded tile.

- Zero 12 probe bytes, launch once with grid (36,1,1), block (256,1,1), zero shared
  bytes, matrix offset 1,671,168 and stride 3,342,336, then read 12 probe bytes.
  Any other event fails the trace check.
- Expect status 0, all 16 little-endian stats bytes for (12,178,0,0) in field order
  (experts, far rows, crowded tiles, aux), and probe words (178,0,1).
- Preserve all 40,108,032 record bytes and 5,013,504 scratch bytes filled with 0x5a.
  Both mappings include 128-byte guards on each side and are read-only during dispatch.
  The checker compares the entire capture, including guards, and rejects length changes.

The no-launch stub reports success but skips the grid. Removing the invalid-row return
instead reaches a forbidden phase marker and status 2. Neither variant performs a
write launch or copy-back. A crash or an unrelated difference cannot pass as a
predicted rejection. Separate checker controls change private capture bytes, including
0xf7 to 0xa7 at record offset 1,671,168 and the final exponent to 116, and inject
unexpected trace events. Those changes are synthetic. The fixture cannot establish
the behavior of a production write path or of a device.
