# Original PTX inside production device code

Five [pinned kernel definitions](https://github.com/0x666c6f/sparkplug/tree/36832d679773cdb85e6f9bcddbc2922b0dd5898e/crates/sparkplug-cuda/kernels)
and a sweep of the original device helpers produce 11,715,200 result words on an NVIDIA
GB10 with CUDA 13.5. The CPU test requires the same input and output bytes. It compares all
11,758,244 output words including the unmodified state, counters and guards. No GPU or
runtime data file is required for replay.

| Kernel | Inputs and path | Checks |
| --- | --- | --- |
| `k_linear_u4_batch` | 1,536 columns and 96 outputs. Six specializations, each with a full and an incomplete last pair. INT4 codes, nonzero scales and signed BF16 activations. | All 12 split sums per output, including the signed 8-bit MMA and asynchronous staging. |
| `k_linear_parts` | Same grid planner and intermediate buffers as the batch test, FP32 epilogue. | Final outputs and common rows across all twelve launches. |
| `k_w2_columns` | Four routes, once by line and once by tile, using the crowded variant. Ordinary deltas, far rows and a crowded scale plane. | Every FP32 output, both queue counters per launch and alignment guards. |
| `k_w2_columns_gemm` | Same 768 by 4,096 expert with 64 routes. Direct launch of one route group. | All 49,152 outputs, both counters and 3,072 words in common with the tiled path. |
| `k_gdp_prep_scan` | One head, 49 tokens at offset 51, 128 key and 64 value components, two blocks of 256 threads. | Final ring, checkpoint at token 64 and per-token readout. 19,520 result words and all inactive slots and guards. |
| [Device helpers](../tests/ptx_kernels/helpers.cu) | 65,536 lanes. Paired codes, scales, zero fill, asynchronous copies, exceptional tensor inputs, bit casts, and all 65,536 BF16 patterns crossed with ten activation scales. | 8,781,824 helper outputs and 2,621,440 activation words, including both signs of signaling NaNs. |

`batch` has 190 rows across the twelve shapes. The 237,120 numerical words include 18,240
final outputs and 218,880 partial sums. `columns` has 55,296 outputs. On the batch and column paths every
measured word was finite and nonzero. The [fixture loader](../tests/ptx_kernels/fixture.py)
verifies 17 files and combines byte ranges of the original source without substitutions.
Both compilers use the same generated includes. These definitions are launched directly.
The external application's host dispatcher, including its larger route threshold for GEMM,
is outside this test.

The scan uses `one_block_barrier(true)` only for that grid. Different warps reach the
same block barrier through different static call sites. The scan and helper paths use
`device_math.h` for the C++ device functions. Substituting the Arm C library in earlier
tests changed 10,847 of the scan result words and 1,260 `clamp_tanh` outputs. The second
difference came from all 126 signed signaling BF16 NaNs at each of ten scales. The
committed comparison includes these values. The test supplies no captured intermediates.

The [helper fixture](../tests/ptx_kernels/fixture.py) selects 55 physical asm statements
from ten source files. It contains 39 distinct PTX opcodes. Expanding one asm statement
can produce several PTX operations. These are counts of source sites and instructions,
independent of how many times the test executes them. The separate router test in
[the production replay](INLINE_PTX.md) covers the other spelling, `ld.global.u32`.
Cache hints and serialized grid dependency operations have no timing model.

As a negative control the runner swaps the two B registers in one signed MMA instruction
in a separate preprocessed copy. All twelve shapes still agree with one another. All 237,120
numerical output words differ from GB10, with unchanged input and guards. Checking only
agreement across shapes would miss this error. A second mutation replaces the approximate
reciprocal square root with a reciprocal. It changes 655,356 of 655,360 square root results.
Each executable must write fresh files. The runner also requires unchanged inputs,\nintact guards and every other output to match.

## CPU replay

Use the [same pinned crate](INLINE_PTX.md) for all production tests. The device definitions
are external and the test never downloads code. Set `crate` to the directory containing
`kernels`, `include` and `shim`. Run from the emulator root.

```sh
set -e
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_EMULATOR_PTX_FIXTURE="$crate"
cmake --build build --target cuda_emulator_sim
ctest --test-dir build -R '^inline_ptx_kernels$' --no-tests=error --output-on-failure
```

## Recording the hardware reference

Compile the harnesses from the same directory. Run the four executables on a GB10 under
the site's GPU scheduler. Keep all input and output digests. The replay
compares them to [gb10.json](../tests/ptx_kernels/gb10.json), along with the capture sources.

```sh
set -e
work=$(mktemp -d)
src=tests/ptx_kernels
python3 -IB "$src/fixture.py" "$crate" "$work"
for name in batch columns gdp helpers; do
    nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -lineinfo \
        -I"$crate/kernels" -I"$crate/include" -I"$work" -I"$src" \
        "$src/$name.cu" -o "$work/$name"
done
```

In the allocated job, run the following in the generated directory.

```sh
set -e
./batch
./columns
./gdp
./helpers
sha256sum *.in *.out
```

## Limits observed separately

The two to four row window kernels use a different shared-memory handoff.
A separate replay disagreed on 576 words and the emulator detected an unordered warp
read. Adding a warp barrier in a diagnostic copy removed the differences. NVIDIA
Racecheck reported no hazards for the tested device binaries. These observations do
not establish which behavior a different compiler or schedule will exhibit. The window kernels
do not contribute to any of the passing counts above.
