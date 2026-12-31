# logf and log10f beside 2/3 of a power of two

`logf(x)` takes x apart into m * 2^e with m near 1, and `log10f(x)` is that logarithm times a constant. The next binade begins at 2/3 of a power of two, the word 3F2AAAAB: from there on m is below 1 and e one
larger. Both ways give nearly the same answer there, so that a start at another number changes last bits alone.

`numbers.txt` has 326 inputs with a GB10's answers: the word of x, `logf` with subnormals kept and with `-ftz=true`, and the same two of `log10f`. They are

- the 40 numbers on each side of 2/3, and 7 more on each side up to 4,096 away,
- the 5 numbers around 2/3 of 28 other powers of two, from 2^-125 to 2^128,
- the 3 around 2/3 of each subnormal power of two from 4 * 2^-149 on, and
- numbers beside 1 and 2^-126, zeros, negative numbers, infinities and NaNs.

| x | `logf` | `log10f` | |
|---|---|---|---|
| 3F2AAAA9 | BECF9925 | BE345149 | |
| 3F2AAAAA | BECF9922 | BE345147 | the last number of its binade |
| 3F2AAAAB | BECF991E | BE345143 | 2/3 rounded up: the next one begins |
| 3F2AAAAC | BECF991C | BE345142 | |

The answers are a GB10's: `tests/fast_math/golden.txt` has digests of its `logf` and `log10f` for all 2^32 inputs in both modes. The emulator gives all of them, and this table is out of these. The digests are of
CUDA 13.0 (V13.0.88); 13.5 (V13.5.79) gave the same answers for all inputs. The regular test compares 2^20 inputs and one by name, and passes with a binade that begins up to 4,096 numbers late: 5,527 answers
of `logf` and 4,916 of `log10f` are then wrong among the 6,000 numbers on each side of 2/3 in every binade.

```sh
python3 -IB tests/log_split/check.py            # this tree
python3 -IB tests/log_split/check.py PREFIX     # the include directory of an installed package
bash tests/log_split/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `logf`, `log`, `std::log`, `log10f`, `log10` and `std::log10`. The controls are the expected words with the last bit
turned, and copies of the header whose next binade begins one number later or earlier or 4,096 later, whose exponent is one too large for subnormal numbers, or whose answer for 2/3 alone has another last bit.
The last two have to be refused for exactly the inputs that they change.
