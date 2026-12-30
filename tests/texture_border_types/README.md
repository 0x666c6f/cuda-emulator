# The border, read into every type

`tex2D<T>` can give 29 types, from `char` to `float4`. Outside a texture with `cudaAddressModeBorder` it gives `borderColor`. [border.cu](border.cu) reads planes of all twelve kinds of texels with
one, two and four channels, with two colors that have no part of 0, into all 29 types: 48 reads outside, over each side and corner, and 16 inside at the edge. [gb10.txt](gb10.txt) has the
bytes that a GB10 (`sm_121a`, CUDA 13.5) gives outside, in full, and a digest of all reads. Two runs gave the same.

What the GB10 does, and the emulator too:

- The color is first made a texel of the texture's own kind. For fractions it is cut to the range from 0 or -1 to 1, for 16-bit floats it is rounded, and for whole numbers the low bits of the float
  are taken as they are: 0.7 is 0x3f333333, and in a texture of bytes 0x33.
- An element of 8 or 16 bits is then the low bits of its word, as for any other texel.

No other installed test reads the border into a type of 8 or 16 bits. `../texture_border_point` has it with words of 32 bits.

[check.py](check.py) wants all 72 lines, and these faults to be noticed:

| Fault | Lines that change | Types that show it |
|---|---|---|
| `zero`: a color of 0 | 70. In the other two the color is under 0, which is 0 in a texture of fractions without a sign | all 29 |
| `nearest`: outside, 8 and 16 bits have the nearest number | 64 | all 17 of 8 and 16 bits |
| `high`: outside, 8 and 16 bits have the high bits | 70 | all 17 of 8 and 16 bits |

[installed.py](installed.py) does the same with an emulator that is installed and moved.

```
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture_border_types/border.cu -o border && ./border > gb10.txt
```
