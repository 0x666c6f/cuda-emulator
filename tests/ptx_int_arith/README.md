# PTX ISA 9.5 Integer Arithmetic (`sm_121a`)

Bit-exact GB10 vs CPU emulator replay for all **90** `sm_121a` executable forms in PTX ISA 9.5 Section 9.7.1:

- `add`, `sub` (`.u16/.s16/.u32/.s32/.u64/.s64` + `.sat.s32`)
- `mul.lo`, `mul.hi` (`.u16/.s16/.u32/.s32/.u64/.s64`), `mul.wide` (`.u16/.s16/.u32/.s32`)
- `mad.lo`, `mad.hi` (`.u16/.s16/.u32/.s32/.u64/.s64` + `mad.hi.sat.s32`), `mad.wide` (`.u16/.s16/.u32/.s32`)
- `mul24.{lo,hi}.{u32,s32}`, `mad24.{lo,hi}.{u32,s32}`, `mad24.hi.sat.s32`
- `div`, `rem` (`.u16/.s16/.u32/.s32/.u64/.s64`, including `INT_MIN / -1` and fail-closed division by zero)
- `abs`, `neg` (`.s16/.s32/.s64`, including `INT_MIN` wrap-around)
- `min`, `max` (`.u16/.s16/.u32/.s32/.u64/.s64` + `.relu.s32`)
- `sad` (`.u32/.s32`)

## Reproducing the GB10 digest

Captured on NVIDIA GB10 (`sm_121a`, CUDA 13.5, `gpuq` gate 929, two consecutive identical runs, 229,376 bytes, SHA-256 `7a14c198c149c51ffa3ec408a194369b5d0632d977c7fdba029972684ae92801`):

```sh
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a replay.cu -o replay
./replay out.bin
sha256sum out.bin
```

## `add.sat.u32`

This fixture once listed `add.sat.u32` among the forms the translator must
refuse. That was wrong for `sm_121a`: CUDA 13.5.79 ptxas assembles it there to
`VIADD.32.ISAT` (it is an `sm_120f`-family feature; libcu++ guards it with
`NV_IF_TARGET(NV_HAS_FEATURE_SM_120f, ...)`), and main lowers it since #1166
and #1245, whose GB10 bytes were captured again on 31 Dec with
`-gencode arch=compute_121a,code=sm_121a` and matched. ptxas refuses it only
for generic `sm_121` ("Feature 'add.sat' not supported on .target 'sm_121'");
note that `nvcc -arch=sm_121a` also runs a generic `compute_121` pass, which
fails on an unguarded statement.

The compiler control keeps that refusal: `python3 -IB check.py --ptxas
/usr/local/cuda-13.5/bin/ptxas` assembles the same statement for `sm_121a`
(must pass) and for `sm_121` (must fail with that message). It needs the CUDA
toolkit and is not part of the CPU CTest run.
