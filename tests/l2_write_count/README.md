# Synthetic L2 output write counts

Run from the root of the Sparkplug CUDA Functional Emulator on little-endian
Linux with GNU C++17 and Python 3.

```sh
python3 -IB tests/l2_write_count/verify.py
```

This opt-in CPU test models only stores. It uses a 72 × 4 grid of 512 threads,
800 words per row and one entry routed from row 0 to row 71. It supplies
fixed bits for columns 767, 768 and 799. It does no weight math or reduction.
It neither loads nor runs a production kernel. It gives no device, timing,
memory-order, kernel parity or production coverage evidence.

Each simulated store goes through a checked byte offset. The probe emits
57,600 little-endian 32-bit words followed by a count for each address.
Every count must be one. The verifier checks both complete arrays separately.
This cannot detect stores outside the instrumented path.

The normal layout visits logical row 0 before 71. The flipped layout reverses
row labels within each tile, leaving emulator scheduling unchanged. Seeds 17
and 103 vary fiber scheduling. No block-order patch or family adapter is needed.

| Fault | Count failure | Final output |
| --- | --- | --- |
| Warp vote in place of block OR | Two writes at columns 32–255, 288–511 and 544–767 of row 71 | Normal loses column 767. Flipped matches. |
| Repeat the last store | Two at word 57,599 | Matches |
| Skip the last store | Zero at word 57,599 | Last word remains zero |
| Repeat a zero and omit the next zero | Two then zero starting at column 786 for seed 17 or 785 for seed 103 | Matches with the correct total write count |

The probe exits 0 for single writes and 1 for count failures. Invalid arguments,
unaligned or out-of-range offsets and counter overflow must exit 2 with the
expected diagnostic and no array output. A damaged guard or I/O error fails
verification. The verifier succeeds only when the controls, exact fault maps
and refusals all match.
