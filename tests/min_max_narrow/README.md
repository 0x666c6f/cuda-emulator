# min and max of two numbers narrower than an int

CUDA declares `min` and `max` for `int` and wider types. Two numbers of `bool`, `char`, `signed char`, `unsigned char`, `short` or `unsigned short` become `int`, and so does the answer. A template for two of a type gives the same number, but
in the narrow type, and then the next step can be another one:

```c++
unsigned char a = 175, b = 136;
auto m = max(a, b);  // 175
m += 100;            // 275 on a GPU; as an unsigned char it was 19
```

`narrow.h` has the twelve calls and the pairs: all 65,536 of the types of 8 bits and `bool`, and 256 numbers of 16 bits with each other, the limits among them. For each pair it takes the answer, that with 100 added, and the size
and sign of its type. `golden.txt` has the digest of a GB10's words for each call. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) for `sm_121a` gave the same. `capture.cu` made them.

```sh
python3 -IB tests/min_max_narrow/check.py            # this tree
python3 -IB tests/min_max_narrow/check.py PREFIX     # the include directory of an installed package
bash tests/min_max_narrow/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
nvcc -std=c++17 -arch=sm_121a tests/min_max_narrow/capture.cu -o capture && ./capture > answers.bin  # on a GPU: 786,432 bytes for each call
```

The check needs g++ and the headers alone. It builds as Debug and as Release, with `cuda_emu.h` alone and with `device_math.h` behind it and before it. `char` has no sign there (`-funsigned-char`), as on the GB10's host. The controls
are copies of the headers whose answer keeps the type, or is `unsigned`, or whose `max` compares as `unsigned`. Each has to be refused for exactly the calls that it changes.
