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

CUDA 13.5 ptxas rejects `add.sat.u32` for `sm_121a` ("Feature 'add.sat' not
supported on .target 'sm_121'"), and CUDA 13.0 ptxas with "Modifier '.sat'
does not apply to '.u32' type". This fixture listed it among the forms the
translator must refuse. Main lowers it since #1166 and #1245, so the form is
no longer in that list; the disagreement is recorded for their owners.
