# FP32 functions

`fast_math.h` (`fast`), `device_math.h` with one operand (`accurate`) and with several operands or results (`several`), and `approx_unit.h` under all of them, against the
answers of a GB10, by CUDA's own functions. `golden.txt` has two digests for each function, both with subnormals kept (`keep`, nvcc's default) and with `-ftz=true` (`ftz`):

| Digest | Inputs | Checked by |
|---|---|---|
| sample | 2^20: the 9 words around each power of two, then every 4,097th word. For `__powf` 64 edges against each other, then random pairs. For `several` the first of those below | CTest, `fast_math_keep`, `accurate_math_keep`, `several_math_keep` and the same with `_ftz` |
| all | all 2^32 words. For `__powf` the 2^32 pairs of 65,536 words each, one for every upper half. For `several` 2^32 sets of operands: random words, edges, near each other, near 1, whole numbers, up to 24 exponents apart | `--every`, below |

CTest also compares 0, -0, 1, -1 and the infinities with values that follow from the definitions, and requires that the C library's `sinf`, `expf` and the others,
put in their place, miss every digest. Left out of that are those with one right answer, such as `sqrtf` and `floorf`.
For `fmaxf` and `fminf` the program checks pairs with signaling NaNs and with both zeros by name.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --target fast_math_keep fast_math_ftz accurate_math_keep accurate_math_ftz several_math_keep several_math_ftz
ctest --test-dir build -R '^(fast|accurate|several)_math_' --output-on-failure --no-tests=error
python3 -IB tests/fast_math/check.py build/fast_math_keep fast keep --every
python3 -IB tests/fast_math/check.py build/accurate_math_keep accurate keep --every
```

The last two take minutes, and for `accurate` and `several` more than ten, on 20 cores. With a CUDA toolkit and a GB10, the same program asks the GPU. Nothing of the emulator is in it:

```sh
nvcc -std=c++17 -O3 -arch=sm_121a -DWITH_DEVICE tests/fast_math/device.cu tests/fast_math/check.cpp -o gpu
python3 -IB tests/fast_math/check.py ./gpu fast keep --freeze 6
```

For the lines of `ftz`, add `-ftz=true` to the first command and write `ftz` in the second. For those of `accurate` and `several`, add `-DACCURATE` or `-DSEVERAL` and write that
name for `fast`.

## Where the coefficients come from

The sequences and constants of the accurate functions are those in the PTX that nvcc of CUDA 13.0 (V13.0.88) makes of a call.

The unit's answers over one period of each function were fitted, segment by segment, with a parabola in integers. With the plain square, 1 to 4 answers in 100 miss
by one place. With the square whose low columns are left out, integers exist that give all of them, and least squares finds them. Then every input was compared on the GPU.

The digests are of one GPU and one toolkit, CUDA 13.0 (V13.0.88), and say nothing about speed.

## Other toolkits

The answers of the accurate functions belong to a toolkit, since its library has the sequences. The same comparison on the GPU with CUDA 13.5 (V13.5.79), over the
same inputs, gave the answers of 13.0 for all of `fast` and for all others but two:

| Function | Inputs of 2^32 with another answer in 13.5 |
|---|---:|
| `expm1f` | 22,758,778 |
| `erff` | 353,987,744, and 352,939,182 with `-ftz=true` |

The emulator has these two as 13.0 does. Versions between the two were not compared.
