# K03 batch signed-byte operand fingerprint

Run from the standalone repository with GNU C++17, GNU binutils and Python 3.10+ on little-endian Linux.

```sh
python3 -IB tests/k03_batch_fingerprint/check.py --predict
python3 -IB tests/k03_batch_fingerprint/check.py SPARKPLUG_GIT_REPOSITORY
```

The first command computes the inputs and expected digests without a compiler.
The second checks the prediction digest before compiling. It reuses the
[source checks and binding](../k03_batch_prefetch/check.py) for Sparkplug
`daa208b9` in a temporary directory. No source checkout is written.

One private INT4 batch decode, four BF16 rows, N=64, K=6144, F32 output,
plain loads, fixed lane seed 0x9e3779b97f4a7c15. All weight scales are one.
The integer codes, zero points and signed activations vary across groups.
The scalar calculation uses logical columns, activation digit pairs in
[-136,119], and the known split and reduction order. The 16-group subtotals
are exact integers times powers of two. It rounds the pair sums and then
the ordered split additions to binary32.

The observer reads the emulator's actual A, B and expanded C exchange words
and the returned D words immediately after the instruction. It adds no
barrier. The check compares all 73,728 lane records, 3,072 partial sums,
256 outputs, preserved inputs, unused capacity and guards. Four private
binding faults must each reproduce their own prediction and differ from clean.
Swapping the two K halves of A or B alone changes D. Swapping both leaves
every D, partial and output identical, but changes 390,714 input words.
Swapping C's row halves tests the zero-point-adjusted row sum correction.

With the opt-in shared race checker the same clean input must abort on
the unordered scale write at line 197 versus the read at 209. Only completed
records are compared there. Partial sums and outputs must remain untouched.
The ordinary return is a result for this private CPU schedule only. Uniform
scales can conceal scratch reuse. This does not resolve the race or establish
other shapes, arbitrary scales, device ordering, device parity or production coverage.
