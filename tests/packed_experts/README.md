# Packed expert scale bytes and sparse outputs

This manual CPU fixture isolates the scale reads in
`packed_scales::packed_experts_give_the_bits_of_the_plain_ones`. No model data is needed.

## Run

Use little-endian Linux, glibc, Python 3.8 or newer and GNU C++17. From the emulator root,
point `SPARKPLUG_ROOT` at a read-only Sparkplug checkout of
`eff3b1e192c37b7dc3b488ab34ab483c58a8927a`.

```sh
timeout 180s nice -n 15 python3 -B tests/packed_experts/check.py "$SPARKPLUG_ROOT"
```

The driver checks the commit and seven source digests, then copies only the verified
`k08_s2.cuh` into a temporary build directory. It uses the standalone emulator and
one child process. Provide 1 GiB of free temporary space. No CMake registration is needed.
A successful check exits zero with four layout matches and one predicted rejection.
An unexpected byte, missing or extra data, timeout or child error fails the check.

## Checks

- Sparkplug's `crates/sparkplug-cuda/tests/packed_scales.rs` lines 19–81, 129–170 and 185–248
  define the scale generator, routes and comparisons. All 12 experts have W1 of 4096 × 768
  and W2 of 768 × 4096, with one scale per 32 columns. Far-row rates cycle through 0%, 5%
  and 33%. The fixture uses the same slot assignments and weights in token order directly.
- The Python oracle constructs the expected planes by scalar bit placement. It compares
  both far totals, the maximum W1 count, complete side and installed images and the
  poisoned format 22 planes including 3328 bytes of zero padding. The live W1 far word
  contains its overflow rank. A stored far word contains only bit 56. W2 delta byte
  `l` contains groups `l + 32i` in bits `2i` and `2i + 1`.
- C++ calls the pinned pack and unpack helpers in emulator grids. It uses a serial
  prefix over W1 flags. It checks both the line and wide unpacking formulas against
  each other. Python compares all 2,359,296 decoded exponent bytes per layout with
  the original rows. Installing replaces only the W1 plane. Scratch is overwritten
  with `0xa5`, and format 22 near rows have their old scales poisoned with `0x5a`.
- For each of 1, 2, 3, 4, 5, 8, 9, 16, 24 and 120 tokens, Python predicts the complete
  FP16 `h`, FP32 `y` and BF16 `out` from the plain rows before launching the child.
  Plain, beside, installed and stored layouts must independently match every byte,
  including zero inactive slots and 128-byte guards on each end. The oracle computes
  RMS reduction with scalar half-warp folds and the launch uses XOR shuffles.
- The stale-read mutant takes expert 0's W1 row 0 group 0 from its poisoned old scale.
  Decoded byte 0 must change from 117 to 90 and no other exponent may change. In the
  120-token window, for each flattened route slot `s` assigned expert 0, the FP16 value
  at byte `8192*s` changes from a power of two to zero. Only its high byte changes,
  from `12 + 8*((s // 10) % 3)` to 0. The checker predicts the first such offset
  before launch and compares the entire mutated guarded `h` against that prediction.

## Limits

The sparse stimulus uses a single E2M1 +1 in column `(37*row + 13*expert) % width`
per weight row, with all other codes zero. Input column `j` is `32 * 2^((token+j) % 3)`.
The sparse gather avoids a dense tensor-core dot product. The two sides use host
`tanhf` and `sqrtf`. This checks representation and sparse arithmetic only.
It does not run the Rust test, dense K08 kernels, runtime packing API, byte-level
Groups adapter, chunk-room refusal or a GPU. It establishes no production parity.

Source anchors in `crates/sparkplug-cuda/kernels/` are `k08_s2.cuh` lines 13–28 and
72–121, `k08_s2.cu` lines 175–225, 258–265, 281–297 and 421–479, and
`k06_experts.cu` lines 919–954. See also `crates/sparkplug-mxfp4s2/src/record.rs`
lines 1–15 and the repository NOTICE for the MXFP4-S2 layout attribution.
