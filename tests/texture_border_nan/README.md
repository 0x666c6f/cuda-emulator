# Filtered reads with a border at NaN and at infinities

The [texture test](../texture/README.md) has a digest from a GB10 (`sm_121a`, CUDA 13.5) for each of its cases. In 48 of them there is a filter between texels, `cudaAddressModeBorder` on an axis that is
read, and no mipmap: 384 reads each, `tex1D`, `tex2D`, `tex3D` and their layered forms, one, two and four channels, floating-point and normalized. 187 of the reads have NaN (59) or an infinity (128) on an axis with a border.

**The rule**: NaN counts as 0, so that on this axis the filter takes half of the first texel and half of the border. An infinity is outside, and all 128 reads give the border color alone.

There is no new capture. An installed and moved emulator had none of this with CUDA's own functions: [texture_border_point](../texture_border_point/README.md) has no filter, `texture_filter_installed` reads through
resource views, and `texture_modes_installed` calls `emu::read_texture`. [words.txt](words.txt) has the words of the 187 reads, with their case, number and coordinates. They are from the emulator; the GB10 has the
same digest for all words of each case.

[check.py](check.py) wants the digests, these words, and that wrong places show in as many reads as they must:

| Wrong | Of 59 at NaN | Of 128 at an infinity | Of 6,170 inside |
|---|---|---|---|
| Clamp for border | 59 | 128 | 0 |
| Another border color | 59 | 128 | 0 |
| NaN as 0, which is right | 0 | 0 | 0 |
| NaN as minus infinity | 49 | 0 | 0 |
| The place 0.5 for both | 49 | 112 | 0 |
| Infinities as 0 | 0 | 112 | 0 |

Inside is where all coordinates are finite, and at least half a texel from each side with a border. `tex1D` reads at y = 0 of a plane: with a border in y it has half of the color in each read, and none is inside.
The 10 reads at NaN and 16 at infinities that stay the same with another place are outside on another axis.
