# Dual-scale S2F6 quantization

Four inline PTX forms lower nearest-even `cvt` to a pair of signed
fixed-point bytes, either from two FP32 operands or a packed BF16 operand,
with or without ReLU. The extra 16-bit scale register contains two UE8M0
exponents. Match its high byte to the high output lane. The low bytes
pair the same way. Divide each input by its scale before rounding in
units of 1/64 and clamping to [-128, 127] in those units. An input or scale
NaN maps to 127, including with ReLU. Negative finite and infinite
inputs map to zero with ReLU.

The fixed corpus covers all 65,536 scale pairs, every BF16 word in each
lane, FP32 rounding boundaries and adjacent values, plus signed zeros,
subnormals, infinities, NaNs, and deterministic pseudo-random FP32
words. The independent Python oracle evaluates the exact scaled dyadic
in binary64 before rounding. NVCC 13.5 compilation targeted
`-gencode arch=compute_121a,code=sm_121a`. Native default optimization and
`-Xptxas=-O0` produced identical instruction columns and panel.
Seeded valid mutations swap scale bytes on the FP32 form and remove
ReLU from the BF16 form. The strict translator and native assembler
reject directed-down rounding in this instruction and a missing
required saturation modifier. The lowering implements `rn` only.

Run `ctest -R '^inline_ptx_s2f6_dual_scale$' --output-on-failure` after
building the emulator. See [PTX ISA cvt](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt).
