# K12 input operations on the CPU

Include `tensor_inputs.h` explicitly. The names below are in
`emu::tensor_inputs`. The source mapping uses Sparkplug
`daa208b9142bcdd594e85aae89a371ba24d63e94`, under
`crates/sparkplug-cuda/kernels`.

| Consumer | CPU operation |
|---|---|
| `k11_dsa.cu:440–444` and the intermediate at 1383 | `e4m3x2_to_f16x2(codes)` |
| `k11_dsa.cu:1381–1388`, called at 1552 and 1627–1628 | `e4m3x2_to_bf16x2(codes)` |
| `spk_l2hint.cuh:84–90` via `k11_dsa.cu:1415` | `gather16(allocation, bytes, ptr)` |

The [PTX conversion rules](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
put the low source byte in the low result half. The source register is the
low 16 bits of `codes`. Signed zeros retain their sign. The smallest nonzero
magnitude is 2^-9 and the largest is 448. Every finite value fits exactly in
both target formats. Integer normalization therefore gives the same BF16
bits as the kernel's FP16 to FP32 to BF16 path for these inputs. Codes 0x7f
and 0xff abort in either position. No NaN payload or general FP32 conversion
rule is inferred.

Pass the actual readable allocation and its byte extent to the load. A
16-byte piece may straddle a logical row. The complete piece must be aligned
and in bounds, including any padding. The load copies four words in order
on each call. The caller must supply valid storage and synchronize any
writers. The CPU test uses a marker for the cache hint and checks its
delivery. It models neither policy creation nor GPU cache or memory ordering.

## Checks

The default CTest suite checks all 65,536 pair classifications, both widths
for 64,516 finite pairs with and without ignored high bits, and exact loads
before and after writes. Eleven subprocess tests require an abort with the
specific diagnostic for a NaN, invalid address or invalid extent.

For the optional source check, run this from the emulator root with the
pinned kernel file. Add `--debug` for -O0 or `--package PREFIX` to use an
installed emulator. No consumer build is needed.

```sh
nice -n 15 python3 -IB tests/tensor_inputs/check_sector.py "$SPARKPLUG_ROOT/crates/sparkplug-cuda/kernels/k11_dsa.cu"
```

The runner checks the entire file digest and extracts lines 1406–1427
unchanged. The fixture binds the load to a padded synthetic allocation.
It runs that sector function alone with eight warps, all tensor head sizes
32 through 256 in steps of 32, and all 32 word offsets in a 128-byte line.
It compares the rows against direct copies and checks each piece's read
count, the input and both output guards. Selections cover reversed rows,
duplicates with holes and all holes. The last is a helper stress test.
The full kernel skips empty chunks.

The scalar line path, launch and dispatch, attention, tensor accumulation
order, hardware rounding and production coverage are outside this test.
K12 uses BF16 matrix operations here. Integer matrix instructions are separate.
