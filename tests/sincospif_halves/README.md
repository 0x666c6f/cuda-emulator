# sincospif at whole and half numbers

`sincospif(x, &s, &c)` gives sin(pi x) and cos(pi x), which are exactly 0, 1 or -1 at whole and half numbers. A zero of the sine has the sign of x there, a zero of the cosine has none.

| x | Sine | Cosine | |
|---|---|---|---|
| 80000000 | 80000000 | 3F800000 | -0 |
| 3FC00000 | BF800000 | 00000000 | 1.5 |
| 40200000 | 3F800000 | 00000000 | 2.5 |
| C0200000 | BF800000 | 00000000 | -2.5 |
| 40400000 | 00000000 | BF800000 | 3 |
| C0400000 | 80000000 | BF800000 | -3 |
| 3F400000 | 3F3504F3 | BF3504F3 | 0.75, a tie between the two nearest half numbers |
| 4B7FFFFF | 00000000 | BF800000 | 2^24 - 1, the last odd number |

`points.txt` has a GB10's answers for 154 inputs: the word of x, the sine and the cosine with subnormals kept, and both with `-ftz=true`. The inputs are both signs of every quarter up to 9, neighbors of 0.5 to 3, some whole
and half numbers up to 2^127, and subnormal numbers, infinities and NaNs. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) for `sm_121a` give the same, and so do `sinpif` and `cospif`.

The regular test compares 2^20 inputs, mostly each 4,097th word. From 1.5 to 499.5 there is no half number among them, so it passes with the two results swapped at these.

```sh
python3 -IB tests/sincospif_halves/check.py            # this tree
python3 -IB tests/sincospif_halves/check.py PREFIX     # the include directory of an installed package
bash tests/sincospif_halves/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `sincospif`, `sinpif` and `cospif`, each also without the f. The controls are the expected words with the last bit turned, and copies of
the header whose `sincospi` swaps the two results, everywhere or at half numbers alone, or gives a zero or the sine another sign. Each has to be refused for exactly the answers that it changes.
