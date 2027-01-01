# Masked warp instructions

The translator accepts the 26 forms below in an explicit inline PTX block.
All 11,272,192 words in the two [capture programs](../tests/ptx_warp/) match
the GB10 digests and an independent scalar [oracle](../tests/ptx_warp/oracle.cpp).
The reference uses arrays of input words and no emulator scheduler.
One binary compiled from CUDA C++ calls also reproduced the entire 44-word
row for each lane of the group test. Names of CUDA C++ functions have a
separate coverage count.

## Instruction table

| Instruction | Implementation | Evidence |
|---|---|---|
| `mov.u32` from `%%laneid`, `%%lanemask_{eq,lt,le,gt,ge}`, `%%{tid,ntid,ctaid,nctaid}.{x,y,z}` | Scheduled lane or launch dimensions | All lane positions in all four warps of each block, grid 16 by 8 by 4 |
| `activemask.b32` | Source-site rendezvous, accept only the full warp | At entry, before divergence. A split active set aborts |
| `setp.ne.u32`, `selp.u32` | Local predicate registers, compare and select a word | Data with signed high bit set, vote and shuffle predicates |
| `vote.sync.ballot.b32` | OR of participating true lanes' bits, with optional predicate inversion | Positive and inverted ballots |
| `vote.sync.{all,any,uni}.pred` | Compare the ballot with zero and with the member mask | 22,849 uniformly false results plus true and mixed groups |
| `match.{all,any}.sync.{b32,b64}` | Scheduler's masked match, `all` can also return its predicate | 21,015 different 32-bit and 64-bit sets. Includes signed zeros, infinities, distinct NaNs and repeated keys |
| `redux.sync.{add,min,max}.{u32,s32}`, `redux.sync.{and,or,xor}.b32` | Scheduled integer reductions on masked lanes | Signed and unsigned extrema, overflowing sums and bit patterns |
| `shfl.sync.{idx,up,down,bfly}.b32` with or without `\|p` | Index exchange for a full warp, masked broadcasts for a partial warp | All control combinations, both word and predicate, plus masked transfers |
| `bar.warp.sync` | Existing masked warp barrier with a unique source site | Cross-lane store, barrier, read, independently checked with synccheck and racecheck |

The [shuffle definition](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-shfl-sync)
uses the low five bits of the selector and of the bound, and bits 8 to 12 of
the bound as a segment mask. Select the corresponding lane bits where the
mask is one to form the limit. The limit is a **lower** bound for up and an
upper bound otherwise. Perform subtraction before checking it. Out-of-range
results keep the executing lane's word with a false predicate.

The [shuffle sweep](../tests/ptx_warp/shuffle.cu) enumerates 32 lanes times
32 selectors times 32 bound fields times 32 segment masks, including masks
with holes. Randomize all unused high bits. A rejected substitution of just
the segment base for the up limit changes 162,368 predicates. A second pair
of controls recompiles PTX with `uni` replaced by `any` and `xor` by `or`.
It changes 44,935 votes and 53,520 reductions, with identical inputs.

## Scattered lanes with a segment and a bound

[Another sweep](../tests/ptx_warp/scattered/check.py) has the four shuffles over scattered
groups of a warp, 384 cases each, with a segment mask and a bound: masks with and without
holes, bounds at the end and inside of a segment, idle lanes that are still there, and noise
in all bits that do not count. All 39,894 lanes have the word and the predicate of a GB10,
and the 9,258 idle ones write nothing. A wrong segment, with which every lane still reads
one that takes part, gives the same 16,823 wrong lanes on both. Of four planted faults one,
a predicate that is always true on a partial mask, passes the two programs above.

The race check, the orders of the lanes and the faults are of the CPU alone. To ask a GPU:

```sh
cd tests/ptx_warp/scattered && nvcc -x cu -std=c++17 -O3 -arch=sm_121 kernel.cu -o shuffles
python3 -IB cases.py cases.bin && ./shuffles cases.bin > out.bin && python3 -IB check.py --judge out.bin
```

## Supported execution

In [the group test](../tests/ptx_warp/groups.cu) 61,440 of 65,536 lanes use
a partial mask. These include random partitions and their complements,
singleton groups, strided subgroups and short runs. Each mask names live
participants at the same static instruction. A masked comparison of the
static site addresses precedes each synchronized data exchange. No data
exchange inserts a memory barrier. On a partial shuffle, the group computes
the union of requested sources, then broadcasts one word per distinct
source in ascending lane order. This models values only. It can cost more
CPU work than a single warp instruction.

The last warp of a block can have fewer than 32 lanes. No caller
can be omitted from its own mask. Named lanes that have already exited, or
that a short last warp never had, are left out, [as on a GB10](../tests/ptx_modules/README.md).
The scheduler diagnoses a missing participant or conflicting masks. A selected shuffle source outside the group, two sites
substituted for each other, unknown opcodes, invalid register widths,
uninitialized predicates and a split active mask all stop. Convergence is
a precondition for a reproducible `activemask`. Hardware rescheduling,
volatile SM indices and clock registers are outside this model.

The [floating-point redux forms](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-redux-sync)
are restricted to the sm_100 family. CUDA 13.5 ptxas rejects all eight
min/max combinations with optional `.abs` and `.NaN` for `sm_121a`.
They remain in scope and stop by instruction name.

## Reproduction

From the repository root, build three binaries with CUDA 13.5. Run them in
a fresh capture directory on GB10 under the local hardware queue.

```sh
tests="$PWD/tests/ptx_warp"
mkdir warp-results
cd warp-results
for v in groups shuffle native; do
  src=$v
  flags=
  if [ "$v" = native ]; then src=groups; flags=-DNATIVE; fi
  nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -lineinfo \
    $flags "$tests/$src.cu" -o "$v"
done
g++ -std=c++17 -O2 "$tests/oracle.cpp" -o oracle
```

```sh
./groups && ./native && ./shuffle
cmp groups.in native.in && cmp groups.out native.out
sha256sum *.in *.out
./oracle
mkdir sanitizer
cd sanitizer
for mode in synccheck racecheck; do
  compute-sanitizer --tool "$mode" --error-exitcode 21 ../groups
  cmp groups.in ../groups.in && cmp groups.out ../groups.out
done
```

Compare to [the source and capture digests](../tests/ptx_warp/gb10.json).
The CPU replay runs with `ctest -R '^inline_ptx_warp$' --output-on-failure`
from a configured build directory. It checks the source hashes, all six
direct and native input and output digests, every
equation above and fourteen negative cases.
