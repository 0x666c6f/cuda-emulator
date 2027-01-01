# SIMD video minimum, maximum and average (`sm_121a`)

The third batch of PTX video instructions (PTX ISA 9.5 Section 9.7.17), 12 forms that `ptxas sm_121a` accepts and `tools/inline_ptx.py` refused before this change: `vmin2`, `vmax2`, `vavrg2`, `vmin4`, `vmax4` and `vavrg4`, each on `.u32.u32.u32` and `.s32.s32.s32`. All take `d, a, b, c` with no lane selectors and the default mask.

GB10 GPU job 2749 (two fresh processes, byte-identical) gives:

- each 16-bit (`2`) or 8-bit (`4`) lane of `a` and `b` is read as signed or unsigned by the type;
- `vmin` and `vmax` give the smaller and the larger lane;
- `vavrg` gives half the exact sum with a tie rounded away from zero: `(a + b + 1) >> 1` for unsigned lanes, but `-1` for signed `-1 + 0`, not `0`;
- every lane of `d` is written, so `c` does not change `d`.

## Inputs

65,536 rows of `a, b, c`: byte 0 of `a` and `b` takes every pair of 8-bit values, the high halves of rows below 4,096 take every pair of 64 boundary 16-bit values, and the other bits and `c` are seeded random words.

## Checks

`check.py` regenerates `video_simd_minmax.cu`, checks its SHA-256 against the source run on the GB10, then:

1. translates it with `--strict` (all 12 lowered, none refused), runs it on the emulator and matches the GB10 output digest;
2. matches the GB10 words against `oracle.py`, exact lane rules;
3. checks that three wrong rules differ on the exact number of words: signed lanes read unsigned (341,743), the average truncated (183,337), the average rounded half up (74,053);
4. checks that two wrong sources change the exact number of words (`gb10.json`);
5. checks that two spellings `ptxas` rejects (`vmin2.u16.u16.u16`, `vavrg4` with `.clamp`) stay refused.

Still refused until their own GB10 capture: these six with `.sat`, the scalar `vadd`/`vsub`/`vabsdiff`/`vmin`/`vmax`/`vshl`/`vshr`/`vmad`/`vset`, `vset2`/`vset4`, mixed operand types, lane selectors, masks and secondary operations.

## Reproducing the GB10 digest

```sh
python3 generate.py video_simd_minmax.cu template.cu
nvcc -std=c++17 -O3 -arch=sm_121a --fmad=false video_simd_minmax.cu -o video
./video out.bin
sha256sum out.bin
```
