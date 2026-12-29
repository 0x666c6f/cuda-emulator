# Kernels that a GB10 ran, again in the emulator

Each folder has one `kernel.cu` that nvcc and g++ both compile. `device.cu` runs it on a GPU and `check.cpp` in the emulator, and both write the same file of answers. A GB10 ran each one twice, with nvcc 13.5 and `-arch=sm_121`, and gave the same bytes both times.

| Test | What it covers | What the answers are held to |
|---|---|---|
| `gb10_replay_source` | One call for each of the 1,001 declarations in [declarations.txt](../nvcc_names/declarations.txt), with 2,048 threads. 997 have a result. The four fences have none and are called | The digests of a GB10 in [golden.txt](source/golden.txt) |
| `gb10_replay_ldg` | The 34 overloads of `__ldg` | The bytes that were in memory |
| `gb10_replay_cvta` | `__cvta_generic_to_shared` on five kinds of `__shared__` variables and the memory of the launch | Offsets inside an object, and its alignment. Not where an object starts, which differs between machines |
| `gb10_replay_warp_reduce` | `__reduce_{and,or,min,max}_sync`, six declarations, 827 masks | The lanes of each mask one by one, in Python's integers |
| `gb10_replay_warp_match` | `__match_any_sync` and `__match_all_sync` on their eight types, 526 masks | The bits of the lanes pair by pair, in Python's integers |

For the last four `capture.json` has the digests of the answers and of the sources. They were worked out before the GB10 ran, and its answers have them all. The test stops if a source changes, as a GB10 did not run that one.

Every test runs at `-O0` and `-O3` and in other orders of blocks and warps. It also builds or writes faults and must find them: a wrong lane, operand, mask, sign or predicate, and a record that is missing, there twice or cut.
In `source` the compiler says which declaration each call reaches, so a call of another overload is found too.

To run one again on a GB10, with the nvcc of CUDA 13.5 in the path. An older one lacks some of the declarations:

```sh
python3 -IB tests/gb10_replay/replay.py warp_match nvcc out && cd out && ./device input.bin > answers.bin && python3 -IB capture.py verify answers.bin
```

`source`, `ldg` and `cvta` have no `input.bin`. For `source`, `replay.py source golden out answers.bin` writes golden.txt.

Not covered in `source`: masks of part of a warp, shuffles by other distances, atomics in shared memory, and `__fns` with a base above 31. CUDA leaves undefined a mask without its caller, and lanes of a group with different masks.
