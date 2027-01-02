# SIMD video instructions with mixed operand types

`check.py` replays `vadd2`, `vsub2`, `vavrg2`, `vabsdiff2`, `vmin2`, `vmax2` and their four-lane forms, with and without
`.sat`, for the six u32/s32 type triples whose types are not all the same, 144 forms with the default lane selectors
and mask, through `tools/inline_ptx.py` and `emu/ptx_video_simd_mixed.h`. It compares the emulator with the words of
two GB10 runs of the same source (`gb10.json`) and with an exact integer rule (`oracle.py`).

Rule (PTX ISA 9.5 Section 9.7.17.7): each 16-bit or 8-bit lane of a and b is read by the type of its operand and
combined exactly. `vavrg` halves the exact sum and rounds a tie away from zero, as `tests/ptx_video_simd_minmax` found.
`.sat` clamps the lane result to the destination type in that lane width; otherwise its low bits are kept. Every lane of
d is written. The rule gives every word of all 144 forms.

Evidence: GB10 jobs 3630 and 3631 ran this exact source (sha256 in `gb10.json`) in two fresh processes, with
byte-identical output.

Inputs: 16,384 rows of (a, b, c):

- rows below 4,096: every pair of 64 boundary words for a and b;
- rows 4,096 to 8,191: the same pairs with random c;
- rows 8,192 to 10,239: b equal to a;
- rows 10,240 to 12,287: each byte of b one more, one less or equal to that of a;
- the other rows: random words.

Controls, all of which must be rejected:

- five wrong rules: `.sat` ignored, `.sat` by the other signedness, lanes of a read unsigned, lanes of b read unsigned,
  `vavrg` ties rounded up;
- ten wrong sources, each a single changed form: two `.sat`, two destination-signedness, two operand-signedness, two
  lane-width and two operation controls.

`vadd2.s32.u32.u32.sat.add`, `vmin4.u16.s16.u16` and `vsub2.u32.u32.s32.min`, which ptxas rejects, must fail translation.

Not covered here: lane selectors and masks other than the defaults. The same-type forms are in
`tests/ptx_video_simd`, `tests/ptx_video_simd_absdiff`, `tests/ptx_video_simd_minmax` and
`tests/ptx_video_simd_minmax_sat`.
