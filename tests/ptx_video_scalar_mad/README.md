# Scalar vmad

`check.py` replays scalar `vmad.dtype.atype.btype`, with and without `.sat`, with no shift, `.shr7` or `.shr15`, through
`tools/inline_ptx.py` and `emu/ptx_video_scalar_mad.h`. The plain `vmad.u32.u32.u32` is lowered with
`tests/ptx_video_scalar_misc` and is not repeated here. It compares the emulator with the words of two GB10 runs of the
same source (`gb10.json`) and with an exact integer rule (`oracle.py`).

Lowered rule (PTX ISA 9.5 Section 9.7.17.5): a and b are read by their types and multiplied exactly; c is signed if a or
b is signed, and is added exactly; `.shr7` and `.shr15` shift the sum right arithmetically; `.sat` then clamps to the
destination type; otherwise the low 32 bits are kept.

The 14 lowered forms:

- the seven plain forms with mixed types;
- `vmad.u32.s32.s32` and `vmad.s32.s32.s32` with `.shr7` and `.shr15`;
- `vmad.s32.s32.s32.sat` with no shift, `.shr7` and `.shr15`.

Evidence:

- GB10 jobs 3766 and 3767, all 47 forms (`generate.py --all`): two fresh processes, byte-identical. The rule gives
  every word of the 14 lowered forms.
- GB10 jobs 3769 and 3770, the exact 14-form test source: byte-identical, the same words. The emulator reproduces the
  digest.

The 33 forms in `refused.json` stay refused: no rule of the family tried gives their GB10 words by the PTX ISA. Tried:
how c is read, the width of the sum, the range of `.sat`, and whether the shift comes before or after `.sat`. For
example, a GB10 reads c as signed when a and b are unsigned, and clamps `vmad.u32.s32.s32.sat` to the s32 range.

Inputs: 16,384 rows of (a, b, c). Rows below 8,192 pair 64 boundary words for a and b; c comes from the boundary list in
rows below 4,096 and is random in rows 4,096 to 8,191. The other rows are random words.

Controls, all of which must be rejected:

- four wrong rules: c read unsigned, c read by the destination type, `.sat` before the shift, a shift toward zero;
- six wrong sources, each a single changed form: two `.sat`, three shift and one combined control.

Without `.sat` or a shift, the types of d, a and b do not change the low 32 bits, so a source control cannot tell those
forms apart; the GB10 words and the wrong rules check them. Each refused form is refused on its own statement and under
`--strict`, and `vmad.s32.s32.s32.shr3`, which ptxas rejects, must fail translation.
