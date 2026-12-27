# Two p1_mxf8 conversion probes on the CPU

From the emulator root, with a local Sparkplug Git repository containing
`daa208b9142bcdd594e85aae89a371ba24d63e94`, run on little-endian Linux with GCC:

    python3 -IB tests/p1_mxf8/check.py /path/to/sparkplug --freeze
    python3 -IB tests/p1_mxf8/check.py /path/to/sparkplug

The first command stages and hashes the source slices and prints the scalar
predictions without compiling. The second compares the original input generators
against those inputs byte for byte before launching either emulated kernel.
A host math library difference in the normal generator fails that gate.

These are the two operations at prototypes/bench/mxf8.cuh lines 327 and 328.
The test stages k_probe_cvt, k_mxf8_quant and its launcher without changing
their text. It selects the architecture-specific branch and binds only the
pinned plain asm statement at p1_mxf8/mxf8.cuh line 281 to the existing test
encoder. It checks the conversion count, launch dimensions, input stability
and output guards. There is no call to the consumer's software encoder.
PDL entry is the adapter's no-op in this standalone launch.

The scalar reference searches the midpoints of the E4M3 codebook, including
signed zero, even ties and saturation. It finds the smallest allowed row
scale by searching powers of two, then gathers columns in groups of eight.
The pair probe checks 50,769 words. Quantization checks 94 × 448 codes
and all 96 × 16 tail bytes, including the zero row and both scale-255 rows.
The two private faults round ties away and exchange neighboring 32-bit
output words. Each must produce its own predicted bytes and fail the clean gate.

[PTX cvt](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt)
requires a NaN result for an E4M3 satfinite conversion of NaN. The
[format](https://docs.nvidia.com/cuda/parallel-thread-execution/#alternate-floating-point-data-formats)
allows 0x7f and 0xff. The benchmark excludes all 896 code bytes of rows 5
and 9. Strict execution stops on the first ambiguous sign in each order.
For the masked comparison only, enumerate both signs independently at the
two known sites (infinity times zero and quiet NaN times zero). Require
only those sign bits to vary and the compared bytes to match in all four
runs. Any other such site stops. This supplies no exact sign rule.

No device execution, full benchmark, matrix multiply, stream or timing
semantics, multi-row block reuse, or production coverage is established.
