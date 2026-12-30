# Block barriers and non-bulk asynchronous copies

The [translator](INLINE_PTX.md) handles full-block barriers and asynchronous
copies in the PTX syntax emitted for the corresponding CUDA 13.5 intrinsics.
The tests compare original inline assembly, a separate build using CUDA
intrinsics on the same GB10, translated host C++ and an independent scalar
[reference](../tests/ptx_control/oracle.cpp). All four agree on the inputs
and the 110,559,232 output bytes. The reference derives expected results
from scratch, including unused bytes.

## Instruction coverage

| Instruction | Stand-in | Test evidence |
|---|---|---|
| `bar{.cta}.sync`, `barrier{.cta}.sync{.aligned}` | One per-site state and the scheduler's strict block rendezvous | Read another thread's write across a full block, with and without explicit thread count |
| `bar{.cta}.red.popc.u32`, `barrier{.cta}.red.popc{.aligned}.u32` | Sum 0 or 1 for each arriving lane, publish at last arrival | Every lane receives the same count including complemented input predicates |
| `bar{.cta}.red.{and,or}.pred`, `barrier{.cta}.red.{and,or}{.aligned}.pred` | Compare the total to block size or zero | All, none, one, all but one, alternating, sign bit and pseudorandom votes |
| `cp.async.{ca,cg}.shared{::cta}.global{.L2::cache_hint}{.L2::S}` | Existing per-lane queue, zero fill from a length or an ignore predicate | All 32 spellings for S absent, 64B, 128B, 256B. All 64 legal spelling and copy-width pairs, each issued three ways |
| `cp.async.commit_group`, `cp.async.wait_group 1` and `cp.async.wait_all` | Commit, wait for the first group, then commit the last and wait for zero pending groups | Independent full copy, byte-count tail and predicated copy in each row |
| `ld.global.L2::cache_hint.b32` | Validate the captured eviction policy and load one word | Same word as the dereferenced result of `__nv_associate_access_property` for both measured policies |

The [barrier kernel](../tests/ptx_control/barriers.cu) exercises all 24
barrier spellings, both with and without the count operand. For each of six
sizes (32, 64, 96, 256, 512 and 1,024 threads), seven blocks execute 16
generations. Each instruction visits every logical ID from 0 to 15. The
10,665,984 observations each contain a result and a neighboring thread's
word. The second binary uses `__barrier_sync`, `__barrier_sync_count`,
`syncthreads_count`, `syncthreads_and` and `syncthreads_or`. The CUDA votes
use barrier zero. Both programs finish each exchange before the next one.

The [copy kernel](../tests/ptx_control/copies.cu) uses four and eight bytes
for `.ca` and 16 bytes for both `.ca` and `.cg`. Source words have no zero
bytes, so truncation and fill are visible. All lengths from zero through
the requested width occur. There are 5,766,816 copied bytes, 2,883,936
zero bytes and 16,515,072 untouched bytes, plus 16,384 policy and access
words. CUDA 13.5 compiles all three `__nv_memcpy_async_shared_global_*`
calls to `.ca`. It associates the access hint with the load. The pointer
comparison is an observation about the device intrinsic, with the original
source pointer used for the inline comparison. No CUDA C++ API is added.

The translated copy uses the same `copy_async_filled` operation as the
CUDA pipeline implementation. Source bytes and the zero tail stay in one
group. An ignored source contributes neither an alignment check nor a read.

## Counts that follow each other

In the kernel above a `__syncthreads()` follows each count. [Another one](../tests/ptx_control/repeated/kernel.cu)
takes 40 population counts in a row at one place with nothing between them, in blocks of 32 to 1,024
threads, with other scattered voters each time. All 353,280 counts are those of a GB10, and a word
beside each stays as it was. The control stores the count of the turn before, and has the same
352,640 wrong ones on both. Of three planted faults one, a count that each arrival publishes, passes
the kernel above.

[A second one](../tests/ptx_control/repeated/votes/kernel.cu) has `bar.red.and` and `bar.red.or` in the
same way. The answer at one place changes at least 12 times in each block of 40 turns, mostly between
all true and one false, or nobody and one. All 588,800 answers are those of a GB10. With the other
operator the same 314,304 are wrong on both.

The race check, the orders of the warps and the faults are of the CPU alone. To ask a GPU:

```sh
cd tests/ptx_control/repeated && nvcc -x cu -std=c++17 -O3 -arch=sm_121 kernel.cu -o counts
python3 -IB cases.py cases.bin && ./counts cases.bin | cmp - <(xz -dc gb10.xz)   # and the same in votes/
```

## Limits

* Each translated [CTA barrier](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-bar)
  requires the full live block at one static instruction, matching barrier
  IDs and a count equal to the block size if supplied. Strict sites stay
  distinct even in the optional single-barrier scheduling mode. Subsets,
  mixed sites, split arrival, and early exits are outside this model.
* [Asynchronous copies](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async)
  require valid, aligned, non-overlapping destinations and live source
  storage. Read only after waiting for the relevant group. A cache hint
  has no residency or timing simulation. The last wait completes its own
  lane's copies. It does not impose a block-wide memory fence.
* CTest checks 14 refusals including a missing wait, a bad transfer length,
  an invalid policy, disagreement about the barrier ID and incomplete
  participation. Two separate wrong PTX programs lose the negation on
  population counts or always use the source. They must change 1,141,632
  words and 1,441,792 bytes respectively.

## Reproduction

Build with CUDA 13.5 from the repository root. Compile the reference without
CUDA headers. Generated copies use the same file for device and host.

```sh
tests="$PWD/tests/ptx_control"
mkdir control-results
cd control-results
python3 -IB "$tests/generate.py" .
for v in barriers copies; do
  nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -lineinfo \
    -I. "$tests/$v.cu" -o "$v"
  nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -lineinfo \
    -I. -DNATIVE "$tests/$v.cu" -o "native-$v"
done
g++ -std=c++17 -O3 "$tests/oracle.cpp" -o oracle
```

Run the four device binaries in a scheduled GB10 job, then check the
[digests](../tests/ptx_control/gb10.json) and the equations.

```sh
set -e
./barriers
./native-barriers
./copies
./native-copies
for v in barrier copy; do
  cmp "$v.in" "native-$v.in"
  cmp "$v.out" "native-$v.out"
done
sha256sum *.in *.out
./oracle
```

CPU replay from a configured build directory uses
`ctest -R '^inline_ptx_control$' --output-on-failure`.
