# ptxas accepts invalid directed-rounding BF16 `fma` without a diagnostic and emits wrong code (sm_121a)

A standalone synthetic reproducer. It does not use the emulator in this repository.

## Defect

[PTX ISA §9.7.4.4, half-precision `fma`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#half-precision-floating-point-instructions-fma)
defines `fma.rnd{.relu}.bf16` and `fma.rnd{.relu}.bf16x2` with `.rnd = { .rn }` only. The same holds for
`.f16` and `.f16x2`. The directed modes `.rz`, `.rm` and `.rp` are therefore **invalid PTX** for all four types.

| Spellings | ptxas result |
|---|---|
| `fma.{rz,rm,rp}.f16`, `fma.{rz,rm,rp}.f16x2` | Rejected: `error : Illegal rounding modifier for instruction 'fma'`, exit status 255 |
| `fma.{rz,rm,rp}[.relu].bf16`, `fma.{rz,rm,rp}[.relu].bf16x2` (12 spellings) | **Accepted**: exit status 0, no warning |

The code ptxas emits for the 12 accepted BF16 spellings implements no consistent operation:

- **Scalar `.bf16`:**
  - each BF16 operand is converted **as if it were FP16** (`HADD2.F32 … .H0_H0`);
  - `FFMA.RZ|RM|RP` runs in FP32;
  - the result is packed to **FP16** (`F2FP.F16.F32.PACK_AB`, round to nearest);
  - `.relu` is dropped.
- **Packed `.bf16x2`:** `HFMA2.BF16_V2[.RELU]` with no rounding mode, which is the `.rn` result.

The valid controls `fma.rn.bf16`, `fma.rn.relu.bf16`, `fma.rn.bf16x2` and `fma.rn.relu.bf16x2` compile to
`HFMA2.BF16_V2[.RELU]` and give correct results.

This is a **missing diagnostic for invalid PTX**, not a miscompile of valid PTX. The expected behaviour is the
error that ptxas already gives for the FP16 equivalents.

## Toolchains

| | |
|---|---|
| ptxas, CUDA 13.0 | `Build cuda_13.0.r13.0/compiler.36424714_0` |
| ptxas, CUDA 13.5 | `Build cuda_13.5.r13.5/compiler.39514324_0` |
| GPU (optional step) | NVIDIA GB10, compute capability 12.1, driver 580.196.07 |

Both ptxas builds behave identically, and so does the driver JIT. The lowering is the same at `-O0`, except that
the pack is `F2F.F16.F32`.

## 1. Compile-only diagnostic (no GPU needed)

```sh
./diagnose.sh /usr/local/cuda-13.0 /usr/local/cuda-13.5     # or no argument: every /usr/local/cuda-*
```

For each spelling, the script writes a one-kernel PTX file for `.target sm_121a` and runs `ptxas -arch=sm_121a`.
It prints the exit status and the first diagnostic line, and lists the key SASS instructions when `cuobjdump`
is present. Observed output with CUDA 13.5 (13.0 is identical; SASS columns omitted):

```
VALID          fma.rn.f16             exit=0 (no diagnostic)
VALID          fma.rn.bf16            exit=0 (no diagnostic)
VALID          fma.rn.bf16x2          exit=0 (no diagnostic)
INVALID_F16    fma.rz.f16             exit=255 error   : Illegal rounding modifier for instruction 'fma'
INVALID_F16    fma.rz.f16x2           exit=255 error   : Illegal rounding modifier for instruction 'fma'
INVALID_BF16   fma.rz.bf16            exit=0 (no diagnostic)
INVALID_BF16   fma.rz.relu.bf16       exit=0 (no diagnostic)
INVALID_BF16   fma.rz.bf16x2          exit=0 (no diagnostic)
...            (all 6 FP16 directed spellings exit 255, all 12 BF16 directed spellings exit 0)
RESULT: defect present: directed-rounding BF16 fma (invalid PTX) is accepted without a diagnostic, while the FP16 equivalents are rejected.
```

## 2. SASS (CUDA 13.0 and 13.5, `cuobjdump -sass` of `min.ptx`)

```
fma.rz.bf16, fma.rz.relu.bf16 (identical code):
  HADD2.F32 R10, -RZ, R2.H0_H0          ; FP16 -> FP32 conversion applied to BF16 bits
  HADD2.F32 R13, -RZ, R4.H0_H0
  HADD2.F32 R0,  -RZ, R6.H0_H0
  FFMA.RZ   R0, R13, R10, R0
  F2FP.F16.F32.PACK_AB R0, RZ, R0       ; FP16 pack, round to nearest; no ReLU
fma.rz.bf16x2:  HFMA2.BF16_V2 R11, R2, R5, R6                     ; no rounding mode
fma.rn.bf16:    HFMA2.BF16_V2 R5, R2.H0_H0, R5.H0_H0, R6.H0_H0    ; valid control
fma.rn.bf16x2:  HFMA2.BF16_V2 R11, R2, R5, R6                     ; valid control
```

For comparison, `cvt.f32.bf16` compiles to `IMAD.U32 Rx, Ry, 0x10000, RZ`, a shift by 16. That is the
correct BF16 widening, and it is not what the scalar spellings use.

## 3. Optional GPU reproducer (sm_121a)

`min.ptx` has five kernels:

| Kernel | Spelling | Status |
|---|---|---|
| `k0` | `fma.rz.bf16` | invalid |
| `k1` | `fma.rz.relu.bf16` | invalid |
| `k2` | `fma.rz.bf16x2` | invalid |
| `k3` | `fma.rn.bf16` | valid control |
| `k4` | `fma.rn.bf16x2` | valid control |

Each kernel runs `d = fma(a, b, c)` on 1,024 threads.

```sh
./run_gpu.sh /usr/local/cuda-13.5
```

The script:

1. assembles `min.ptx` and prints the key SASS;
2. builds `runner.cu`, a driver-API loader that runs each kernel 3 times and requires identical results;
3. generates the synthetic inputs with `gen_inputs.py` (xorshift32, seed `0x2b16fa11`);
4. compares the outputs with `check.py`.

`check.py` reports, per kernel, how many of the 1,024 words differ from:

- **the named operation:** `d = a·b + c` computed exactly and rounded once to BF16 in the named mode, in
  `reference.py`. Only `.rn` is defined by PTX; for the directed spellings this is what the name says.
- **the model of the emitted SASS** described above.

Observed on a GB10, identical for ptxas 13.0, ptxas 13.5 and the driver JIT:

```
fma.rz.bf16        differ from named operation:  906   differ from SASS model: 0
fma.rz.relu.bf16   differ from named operation:  961   differ from SASS model: 0
fma.rz.bf16x2      differ from named operation:  810   differ from SASS model: 0
fma.rn.bf16        differ from named operation:    0   differ from SASS model: 0
fma.rn.bf16x2      differ from named operation:    0   differ from SASS model: 0
sha256(in1.bin) = f58b750bd1107b739f2fdb57d909b5d5c9e3966874cdeab026a23f79cec5c76d
sha256(out.bin) = ebb658b54358f1991c622eeee3667d183d1a5735ca6d599a2638ad9a896f3913
```

### Sample words (row 0)

| Kernel | a | b | c | Named operation | Observed |
|---|---|---|---|---|---|
| `fma.rz.bf16` | `0xa75b` | `0xbb8e` | `0xc41c` | `0xc41b` (−620) | `0xc415` |
| `fma.rz.relu.bf16` | same | same | same | `0x0000` | `0xc415` |
| `fma.rn.bf16` | same | same | same | `0xc41c` | `0xc41c` |
| `fma.rz.bf16x2` | `0x7ec0a75b` | `0x2f55bb8e` | `0x9ca2c41c` | `0x6e9fc41b` | `0x6ea0c41c` (the `.rn` result) |
| `fma.rn.bf16x2` | same | same | same | `0x6ea0c41c` | `0x6ea0c41c` |

How to read the first row:

- As BF16, the inputs are −3.04e−15, −0.00433 and −624.
- Read as FP16 instead, they are −0.0291, −0.944 and −4.109.
- The observed `0xc415` is the FP16 word for −4.082, which is (−0.0291)·(−0.944) + (−4.109).
- Read as BF16, `0xc415` would be −596.
- For `.relu`, the result is negative but not clamped.

## Notes on the rounding mode of the scalar code

The FFMA does use the named mode, but the result is then packed to FP16 with round to nearest. With
FP16-interpreted operands, the FP32 result is almost always exact, so the mode shows only near an FP16
rounding tie. In our random data it changed no output word. Inputs constructed near ties show each directed
FFMA mode.

## Files

| File | Content |
|---|---|
| `diagnose.sh` | Compile-only diagnostic, 6 valid controls and 18 invalid spellings |
| `min.ptx` | The five kernels above |
| `runner.cu` | Driver-API loader; writes only the outputs |
| `gen_inputs.py` | Synthetic input generator |
| `check.py`, `reference.py` | Comparison with the named operation (exact rational arithmetic) and the SASS model |
| `run_gpu.sh` | Optional GPU run |

All data is synthetic. No binaries are included.
