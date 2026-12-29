# Fast FP32 functions

`fast_math.h` and `approx_unit.h` against the answers of a GB10, by CUDA's own functions. `golden.txt` has two digests for each function, both with subnormals
kept (`keep`, nvcc's default) and with `-ftz=true` (`ftz`):

| Digest | Inputs | Checked by |
|---|---|---|
| sample | 2^20: the 9 words around each power of two, then every 4,097th word. For `__powf` 64 edges against each other, then random pairs | CTest, `fast_math_keep` and `fast_math_ftz` |
| all | all 2^32 words. For `__powf` the 2^32 pairs of 65,536 words each, one for every upper half | `--every`, below |

CTest also compares 0, -0, 1, -1 and the infinities with values that follow from the definitions, and requires that the C library's `sinf`, `expf` and the others,
put in the place of the fast ones, miss every digest.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --target fast_math_keep fast_math_ftz
ctest --test-dir build -R '^fast_math_' --output-on-failure --no-tests=error
python3 -IB tests/fast_math/check.py build/fast_math_keep keep --every
python3 -IB tests/fast_math/check.py build/fast_math_ftz ftz --every
```

Each of the last two takes about two minutes on 20 cores. With a CUDA toolkit and a GB10, the same program asks the GPU. Nothing of the emulator is in it:

```sh
nvcc -std=c++17 -O3 -arch=sm_121a -DWITH_DEVICE tests/fast_math/device.cu tests/fast_math/check.cpp -o gpu
python3 -IB tests/fast_math/check.py ./gpu keep --freeze 6
```

For the lines of `ftz`, add `-ftz=true` to the first command and write `ftz` in the second.

## Where the coefficients come from

The unit's answers over one period of each function were fitted, segment by segment, with a parabola in integers. With the plain square, 1 to 4 answers in 100 miss
by one place. With the square whose low columns are left out, integers exist that give all of them, and least squares finds them. Then every input was compared on the GPU.

The digests are of one GPU and one toolkit, CUDA 13.5, and say nothing about speed.
