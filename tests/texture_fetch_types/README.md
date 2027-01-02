# tex1Dfetch into every type of its result

`tex1Dfetch<T>` can give 29 types, like `tex2D<T>`: `char`, `signed char`, `short`, `int`, `float`, the unsigned ones, and vectors of one, two and four of them. Before this test, installed tests on
main called it with `int4`, `uint4` and `float4` alone. [fetch_types.cu](fetch_types.cu) reads linear memory of 36 formats into all 29: whole numbers of 8, 16 and 32 bits, signed and unsigned,
FP16 and FP32, and those of 8 and 16 bits as normalized floats, each with one, two and four channels. Each has 64 texels, the first ones NaN with a payload, signed zeros, subnormals, infinities and
the ends of whole numbers, and is read at those and at 6 places outside: -1, the width, one more, `INT_MIN`, `INT_MAX` and 2^27.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, `nvcc -O2 -std=c++17 -arch=sm_121a fetch_types.cu`): a line for each format, with the digest of the bytes of all 29 types at the
70 places, then the digests of four ways to make each type from the four words of a `uint4` read at the same places, and last that of the words.

On the GB10 each type is the low bits of its words, as `tex2D<T>` in [texture_result_types](../texture_result_types/README.md): the first way gives the digest of the reads in all 36 lines, and the nearest
number the type has, the high bits and the next word give it in none. A place outside gives zeros.

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)) and asks for the 36 lines of the GB10, bit for bit. Controls that must be noticed:

| Fault | Lines that change, of 36 |
|---|---|
| A place outside reads the nearest texel, not zeros (`replay clamp`) | 36 |
| A type is the nearest number it has, the high bits, or the next word (in the capture itself) | 36 each |
| `emu::take_texel` gives elements of 16 bits the high half of their word (put into the source by hand) | 36 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
