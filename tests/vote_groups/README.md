# Groups of a warp at different votes at the same time

`__all_sync`, `__any_sync`, `__uni_sync` and `__ballot_sync` in unchanged source with `-include nvcc.h`. In 320 warps two to six scattered groups vote, with at least two kinds of vote in each warp and one to three votes in a group. Some lanes do not vote. Others first vote by themselves and so come late, and their group waits while others are done.

In [partial_votes](../partial_votes/README.md), which has many more masks, all groups are at the same kind of vote.

| File | What it has |
|---|---|
| `kernel.cu`, `main.cpp` | one source for nvcc and g++ |
| `cases.py` | the cases, and what must come out, counted lane by lane from the text of PTX: 17,107 answers of groups, a sum for each lane, and words that nobody writes |
| `gb10.xz`, `gb10-wrong-mask.xz` | what a GB10 gave (`sm_121`, 30 December 2026), the same in two runs, and the control there: lane 5 leaves its group |
| `check.py` | the emulator from an installed and moved package, the control, and two faults in the scheduler |

**On the CPU alone:** the race check library, the five orders of the lanes and the faults. A GPU has none of them.

```sh
ctest --test-dir build -R '^vote_groups_' --output-on-failure --no-tests=error
cd tests/vote_groups && nvcc -x cu -std=c++17 -O3 -arch=sm_121 main.cpp -o votes && python3 -IB cases.py cases.bin && ./votes cases.bin | cmp - <(xz -dc gb10.xz)
```
