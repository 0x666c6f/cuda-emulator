# CTA barriers in inline PTX

A GB10 arrival token is **opaque**. This page is about statements that keep
it in a register of their own: they see the documented count and wait results
and never its bits. A statement that gives the token to C++, as CUDA's own
functions do, and the other scopes and transactions are in
[bulk copies](PTX_BULK.md#the-word-of-an-mbarrier).
The existing scheduler owns the live eight-byte object and the arrival,
wait and asynchronous-copy bookkeeping.

## Supported forms and evidence

[The fixture](../tests/ptx_mbarrier/arrivals.cu) and
[its variants](../tests/ptx_mbarrier/variants.py) use identical sources
for CUDA and emulation. In this table, S means no suffix for a generic
64-bit pointer into the current CTA's shared memory, `.shared` or
`.shared::cta` for a 32-bit shared address. R means the implicit order
or `.release.cta`. A means the implicit order or `.acquire.cta`.
The only layout is the implicit v0 layout.

| PTX spelling | Scheduler operation | GB10 observations |
| --- | --- | --- |
| `mbarrier.init` S `.b64` and `mbarrier.inval` S `.b64` | Set up and retire the word | Each positive initial count through 1,048,575. Each word belongs to one CTA. |
| `mbarrier.arrive` R S `.b64` and `mbarrier.arrive_drop` R S `.b64` | One counted scheduler update, retaining the pre-arrival state | Completion predicate, single and counted arrivals, expected counts across three phases |
| `mbarrier.arrive.noComplete` R S `.b64` and `mbarrier.arrive_drop.noComplete` R S `.b64` | Check a counted arrival cannot finish the current phase | Both choices on all counts greater than one across the two input orders, then counted drops |
| `mbarrier.pending_count.b64` | Read the prior count of a private noComplete state | The initial count and the count after dropping part of the next generation |
| `mbarrier.test_wait` A S `.b64` and `mbarrier.try_wait` A S `.b64` | Check the phase with the private state and its owning pointer | Current and previous phase, with and without a try-wait hint |
| `mbarrier.test_wait.parity` A S `.b64` and `mbarrier.try_wait.parity` A S `.b64` | Check a parity bit, allowing other lanes to progress | Both parity values and wraparound, completion of tracked copies |
| `cp.async.mbarrier.arrive` S `.b64` | Tie prior copies to an extra arrival | Four warps, three generations, each lane reads data from another warp |
| `cp.async.mbarrier.arrive.b64` with a 32-bit shared address | CUDA's `cuda::ptx::cp_async_mbarrier_arrive` writes the generic spelling with `__as_ptr_smem`. ptxas widens the word and emits the machine code of the `.shared` spelling (`SYNCS.ARRIVE.TRANS64.RED`, `ARRIVES.LDGSTSBAR.64.TRANSCNT`), so it is translated as that one | GB10 gate 2266: the kernel of the other rows with only this statement changed wrote the same 254,803,968 bytes in both input orders, twice |
| `selp.b32` | Select a word with an initialized local predicate | Distinct non-Boolean sentinels and the escaped `%%p` spelling used in CUDA headers |

The 58 barrier spellings cover three address choices and two ordering
choices where defined. A counted arrival acts as one instruction. The scheduler
can track outstanding transactions at the same time. A validated
snapshot before the update distinguishes zero outstanding arrivals
from a completed phase. An extra arrival names the instruction even
if the last valid arrival left pending bytes. The code
inspects the scheduler's v0 count encoding after a validated drop
to reject a zero expected count. Initialization and invalidation still
require an aligned address and the normal object lifetime rules.

Each of the six builds ran both input orders. Each order has 1,048,576
rows, including a duplicate count of one. Of those rows, 65,536 also
exercise three phases, with a starting count from 3 to 65, a nonzero
counted drop and then one unit drop. The copy test checks 98,304 words
per order. The modes share input data and yielded identical digests.
The complete comparison covers 764,411,904 bytes including the input
echoes. It is not that many independent trials.

[CTest](../tests/ptx_mbarrier/check.py) pins each generated source
and the [GB10 digests](../tests/ptx_mbarrier/gb10.json). It exercises 26
translation failures in both modes, the six positive cases for visible
states and other scopes, and 22 execution failures in child
processes. The six builds are two programs in the emulator, but for the
instruction names in their messages, so it compiles all six and runs each of the two once,
in both input orders. Reversing the predicate arms changes 65,536 rows. Reading
the wrong completed lane changes 98,304 copied words. Each control
leaves the other outputs and inputs unchanged.

## Every spelling, and the barrier of another block

[A second fixture](../tests/ptx_mbarrier/spellings/spellings.cu) runs all 176
spellings of `arrive`, `arrive_drop`, `expect_tx`, `complete_tx`, `test_wait` and
`try_wait` that `ptxas` 13.5 takes for an `sm_121a`: `.relaxed` and `.release` or
`.acquire` for `.cta` and `.cluster`, `.expect_tx`, `.noComplete`, `.parity` and the four
address choices. [A script](../tests/ptx_mbarrier/spellings/cases.py) writes them, 32 blocks for each.

- **The story is the same for each:** two phases with a drawn count, drawn bytes
  and either parity. An instruction for `.shared::cluster` goes to the barrier of the other
  block of a cluster, which then counts what is missing.
- **On a GB10** all 67,584 words are those that the script counts, in two runs. The control
  is a program in which nobody drops out and every wait looks at the other phase.
  It changes 32,824 words, the same on the GB10 and here.
- **Not shown:** what an order such as `.relaxed` allows other memory to do. The blocks meet
  at a cluster barrier between the steps.
- **`.noComplete`** takes no `.relaxed`, `.cluster` or `.shared::cluster`. `ptxas` refuses these
  28 spellings, and so does the translator.

```sh
d=build/spellings && mkdir -p "$d" && python3 -IB tests/ptx_mbarrier/spellings/cases.py "$d"
nvcc -x cu -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -Itests/ptx_bulk -I"$d" tests/ptx_mbarrier/spellings/spellings.cu -o "$d/spellings"
"$d/spellings" "$d/cases.bin" "$d/out" && xz -dc tests/ptx_mbarrier/spellings/gb10.xz | cmp - "$d/out"
```

## Why opaque states stay local

In a [separate device probe](../tests/ptx_mbarrier/uncertainty.cu),
change one input from 1 to `0x68479ba7`. It is used only as a Boolean.
The same arrival instructions run with the same counts and conditions.
In the captured binary, 524,287 of 1,048,576 second arrival results
differed in their low 32 bits. Those bits matched the earlier input
register. The upper halves, first arrival states, pending counts and
wait predicates stayed identical. Repeating the original input gave
the original bytes. This is a counterexample to zero-filling unspecified
bits, not a portable mapping of the token format. The experiment does
not read a live barrier word as an ordinary integer.

The private path allows a sink `_` or a fresh `.reg .b64` inside one
asm template. Ordinary reads, output bindings and overwrites of this
token are rejected. Only the matching object may consume it in a wait.
Any explicit barrier update in the template conservatively retires
the token, even if a different object was intended. A pending-count
query requires `.noComplete`. Parity waits accept only 0 and 1.
A time hint is advisory. No elapsed time, unsuccessful poll count or
specific progress order is promised. No support here for explicit
layouts, relaxed or cluster operations, transaction counting, `.noinc`,
token passing across asm statements or arbitrary predication.

### A thread that waits late

[This fixture](../tests/ptx_mbarrier/late/late.cu) has a thread that asks by the state of its
arrival only when the others have already arrived in the next phase. Its own phase has
ended, and the next has not, for each of the 30 spellings of `test_wait` and `try_wait` with a
state. All 46,080 words are those of a GB10. The control asks for the new phase with the old state
and changes 5,760. A state from before the preceding phase is undefined and not asked for.

### Interaction with bulk transactions

[Transaction barriers](PTX_BULK.md) have a separate path. A CUDA input
or output binding for an ordinary state belongs to that path, as do
extended addresses, cluster operations and transactions. For CTA
`.noComplete`, a CUDA output binding uses the bulk
address lookup with the same phase check as a private state. Keep external
states opaque too. The representation measured by the bulk fixture
cannot predict arbitrary low register bits in other compiled kernels.
Do not rely on them. A local state of the private subset cannot be
exported or reused through an external state operation. Explicit
transaction count updates retire it conservatively. A data transfer
with implicit byte completion preserves the saved state. A later
wait still checks the original barrier address.

[The transfer fixture](../tests/ptx_mbarrier/transfer.cu) tests a local
arrival state in the same statement as a bulk copy, an asynchronous store
or an asynchronous integer reduction. The issuing thread initially owes
one more arrival, so its wait must fail independently of the order in
which the bytes complete. The preceding pending count must still be
readable. After the last arrival and a successful wait, check all four
data words, including any untouched guards. Each of the three operations
has 65,536 inputs. Both hardware builds give the same 5,767,168 bytes
including the shared input. CTest requires these digests and detects a
deliberately reversed wait observation.

One build uses offset and wide shared barrier addresses. The second uses
only 32-bit barrier addresses in registers. Generate the second source
with the three address substitutions in `transfers` in
[check.py](../tests/ptx_mbarrier/check.py). Compile each with CUDA 13.5.79
and run them in separate directories on GB10. Both request an explicit
single-block cluster. They make no cross-block claim.

```sh
nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -lineinfo transfer.cu -o transfer
./transfer
sha256sum transfer.cu transfer.in transfer.out
```

[The combined replay](../tests/ptx_mbarrier/interleave.cu) has 1,048,576
rows with two phases each. It covers every positive transaction byte
count through 1,048,575 and every initial arrival count from 3 to
1,048,575. The first phase drops a subset of arrivals and then takes
all remaining arrivals with `.noComplete`. With bytes still outstanding
the phase stays open. Completing those bytes ends it. The next phase
has the reduced arrival count. Each of the six observed words per row
is checked independently, then the input and output digests must match
the GB10. A control reverses the observation just after the bytes land.
An immediate count of zero in an arrival is rejected by `ptxas` 13.5.
The private path requires a positive count.

To regenerate the two mixed files from a CUDA 13.5 checkout, run on GB10

```sh
nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -lineinfo -Xptxas=-v tests/ptx_mbarrier/interleave.cu -o mix
./mix
sha256sum tests/ptx_mbarrier/interleave.cu interleave.in interleave.out
```

[The external-state check](../tests/ptx_mbarrier/external.cu) takes a
counted drop at a wide shared address with an offset. It then uses a
64-bit CUDA output for the last arrival, with 16 bytes outstanding.
All 65,536 cases still report a pending phase after 15 bytes. The last
byte completes it, and the next phase needs the reduced number of
arrivals. One build uses `-Xptxas=-O3` and one `-Xptxas=-O0` with
the same other flags as the mixed case above. Both give identical
2,097,152-byte `external.out` files. The test only reads the public
pending count and predicates. A 32-bit output, a missing count and
attempts to move a private state into an output remain errors.

These limits follow the
[PTX mbarrier object and instruction rules](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier).
See also the [pending-count input contract](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-pending-count).

## A barrier set up again beside others

[This fixture](../tests/ptx_mbarrier/neighbor/neighbor.cu) makes a barrier invalid and sets it
up again with another count, six times, in the eight bytes between two barriers that are in
use, with arrivals, drops and bytes of their own. Another one lies between words of data. The
neighbors keep what they have and the data stays. All 73,728 words are those of a GB10. The
control sets a neighbor up again too, which then misses 1,418 counts.

## Bytes for eight barriers side by side

[This fixture](../tests/ptx_mbarrier/beside/beside.cu) has eight barriers in a row that all wait
for bytes at once. The bytes come in a drawn order, by `complete_tx` from any thread and by bulk
copies, and at half of the barriers an arrival comes between or after them. After each step a
thread asks all eight. All 17,408 words are those of a GB10. The control does everything at the
barrier next to the one that is meant, and 9,841 of 16,384 observations change.

## Replay

From the repository root, with the simulator already built, run

```sh
ctest --test-dir build -R '^inline_ptx_mbarrier$' --output-on-failure
```

To regenerate the reference builds with CUDA 13.5, use a fresh directory.

```sh
set -eu
t=tests/ptx_mbarrier
d=build/barrier-capture
python3 -IB "$t/variants.py" "$d"
for mode in shared cta generic ordered_shared ordered_cta ordered_generic
do
  nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a \
    "$d/$mode.cu" -o "$d/$mode"
done
nvcc -std=c++17 -O3 -lineinfo -gencode arch=compute_121a,code=sm_121a \
  "$t/uncertainty.cu" -o "$d/uncertainty"
```

Run the following only in an authorized GB10 correctness job.
The optional opaque-bit observation can change with compiler allocation.

```sh
set -eu
t=tests/ptx_mbarrier
d=build/barrier-capture
for mode in shared cta generic ordered_shared ordered_cta ordered_generic
do
  mkdir "$d/$mode-first" "$d/$mode-second"
  (cd "$d/$mode-first" && "../$mode" && sha256sum arrivals.* tiles.*)
  (cd "$d/$mode-second" && "../$mode" --permute && sha256sum arrivals.* tiles.*)
done
mkdir "$d/before" "$d/change" "$d/repeat"
(cd "$d/before" && ../uncertainty --permute)
(cd "$d/change" && ../uncertainty --permute --different)
(cd "$d/repeat" && ../uncertainty --permute)
python3 -IB "$t/diagnose.py" "$d/before" "$d/change" "$d/repeat"
```

### When the return state is discarded

[The boundary probe](../tests/ptx_mbarrier/boundary.cu) visits all 1,048,575 positive counts. With a fresh barrier and no transfers, a discarded-token `mbarrier.arrive.shared::cta.b64` of the exact count closes the phase. In the next phase the same count is legal but does not close it until the expected bytes arrive. An odd multiplier permutes all 20-bit words for the transaction count. Zero is replaced by one. The harness tests the parity before and after the first arrival and on both sides of the byte completion. It checks every answer and both file digests.

On GB10, CUDA 13.5.79 with `-std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a` and either `-Xptxas=-O0` or `-Xptxas=-O3` produced the same 8,388,608 input and 16,777,216 output bytes. The two immediate excess counts for a barrier initialized to one are tested only on the emulator, alongside a count of one that must succeed. Separate controls exercise the maximum count, one more, a nearly drained counter and the same counter with bytes outstanding. All five excess cases must stop with the original operation name and diagnostic.
