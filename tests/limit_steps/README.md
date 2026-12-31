# Where an answer first is, or no more is, 1 or another limit

`atanf` of a large number is pi / 2, `normcdff` of a large one 1, and near 0 `expf`, `exp10f`, `coshf` and `cospif` are 1 and `acosf` pi / 2. `points.txt` has a GB10's answers for 104 inputs, the four on each side of each of 13 places
where that begins or ends.

| Function | Input | Its answer | The next input | Its answer |
|---|---|---|---|---|
| `atanf` | 4C700508 (62919712) | 3FC90FDA | 4C700509 | 3FC90FDB: pi / 2 from here on |
| `normcdff` | 40AD7080 (5.419983) | 3F7FFFFF | 40AD7081 | 3F800000: 1 from here on |
| `expf` | 33B17217 (8.262958e-8) | 3F800000 | 33B17218 | 3F800001 |
| `expf` | B3B17217 (-8.262958e-8) | 3F800000 | B3B17218 | 3F7FFFFE |
| `exp10f` | 331A209A (3.588557e-8) | 3F800000 | 331A209B | 3F800001 |
| `exp10f` | B31A209A (-3.588557e-8) | 3F800000 | B31A209B | 3F7FFFFE |
| `coshf` | 39D7EA53 (0.0004118258) | 3F800000 | 39D7EA54 | 3F800001 |
| `cospif` | 38A2F983 (7.771237e-5) | 3F800000 | 38A2F984 | 3F7FFFFF |
| `acosf` | 328885AB (1.589327e-8) | 3FC90FDB | 328885AC | 3FC90FDA |
| `acosf` | B3DDDE94 (-1.03316e-7) | 3FC90FDB | B3DDDE95 | 3FC90FDC |

`atanf`, `coshf` and `cospif` have the same place for negative x, there `atanf` with the other sign. These are what the GPU computes: e^x rounded once is 1 up to 5.96e-8 and not up to 8.26e-8.

Each line has the function, the word of x, the answer, and `last` at the last input before such a place. The words were captured on a GB10 with CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) for `sm_121a`, with subnormals kept and with
`-ftz=true`; all four are the same. The regular test compares 2^20 inputs, mostly each 4,097th word, and has none next to these places, so it passes with each of them one input early or late.

```sh
python3 -IB tests/limit_steps/check.py            # this tree
python3 -IB tests/limit_steps/check.py PREFIX     # the include directory of an installed package
bash tests/limit_steps/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks each function by its name, without the f, and by that of `std` where there is one. The controls are the expected words with the last bit
turned, and copies of the header in which each step comes one input early or one input late. Each has to be refused for exactly the inputs that it changes: 34 of the 272 answers.
