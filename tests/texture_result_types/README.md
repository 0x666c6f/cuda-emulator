# The type of a result, from an installed emulator

`tex2D<T>` can give 29 types: `char`, `signed char`, `short`, `int`, `float`, the unsigned ones, and vectors of one, two and four of them. The unit always gives four words of 32 bits.
On a GB10 (`sm_121a`, CUDA 13.5) an element of 8 or 16 bits is the low bits of its word, whatever the texel is: a whole number that is too large is not cut to the nearest one, and of a
floating-point number the last bits of its mantissa are left.

The [texture test](../texture/README.md) has 24 cases with a digest of a GB10 in which each of 64 texels is read into all 29 types, for all twelve kinds of texels with two and four channels.
There is no new capture. They ran only in the tree: all installed tests read words of 32 bits. Faults that were put into `emu::take_texel`, which makes the type, and what noticed them:

| Fault | Installed tests before | Here, of 24 cases |
|---|---|---|
| 8 and 16 bits: the nearest number, not the low bits | no | 24 |
| 8 and 16 bits: the high bits | no | 24 |
| 8 bits only: the nearest number | no | 24 |
| 16 bits only: the high bits | no | 24 |
| A vector of one has the second word | no | 24 |
| A vector of two has the first and the third word | `texture_limit_installed` | 24 |

Here the installed emulator gives the digests of all 24. [check.py](check.py) also makes each type from the four words of the same texel. The low bits must be equal to what the read gave, and these must not be, by the
exact number of cases for each type:

| Wrong | Types that show it |
|---|---|
| The nearest number that the type has | all 17 of 8 and 16 bits |
| The high bits | all 17 of 8 and 16 bits |
| The next word | all 29 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
