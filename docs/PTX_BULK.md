# Bulk copies and transactions of an mbarrier

A bulk copy moves many bytes with one instruction of one lane, while the block does something else. An `mbarrier` with transactions counts the bytes that have come. A GB10 (`sm_121a`) has both, and
[the translator for inline PTX](INLINE_PTX.md) takes them as `ptxas` 13.5 does. All results below are [those of a GB10](../tests/ptx_bulk/README.md).

| Instruction | What there is |
|---|---|
| `cp.async.bulk` | Global memory to `shared::cta`, with or without `.ignore_oob`, and to `shared::cluster`, with or without `.multicast::cluster`. `shared::cta` to `shared::cluster`. `shared::cta` to global memory by `.bulk_group`, with or without `.cp_mask`. A cache policy as `.L2::cache_hint` where PTX has it |
| `cp.async.bulk.commit_group`, `wait_group`, `.read`, `.sync_restrict::proxy::async`, `prefetch.L2.global` | All |
| `cp.reduce.async.bulk` | 28 operations and types into global memory, 12 into `shared::cluster` |
| `st.async.weak.shared::cluster` | One, two or four words of 32 bits, one or two of 64 |
| `red.async.relaxed.cluster.shared::cluster` | The 12 of bulk reductions, and `.add.s64` |
| `mbarrier` | `init`, `inval`, `arrive` and `arrive_drop` with a count and `.expect_tx`, `expect_tx`, `complete_tx`, `test_wait`, `try_wait`, with `.parity`, `pending_count`. Every order and scope that `ptxas` takes, and arrivals at another block of the cluster |
| `fence.proxy.alias`, `fence.proxy.async`, `fence.mbarrier_init` | Accepted |

## The word of an mbarrier

| Bits | What |
|---|---|
| 63 | The parity of the phase |
| 43 to 62 | 2²⁰ less the arrivals that are missing |
| 21 to 41 | 2²¹ less the bytes that are missing. They can be less than 0: more have come than anyone has expected so far |
| 1 to 20 | 2²⁰ less the arrivals that each phase expects |

- **A phase ends when no arrival and no byte is missing,** whichever comes last. Bytes may come before anyone expects them.
- **A state** is the upper half of the word before the instruction, over 32 zeros. PTX leaves the lower half open, and [a GB10 can have other bits there](PTX_MBARRIER.md#why-opaque-states-stay-local), so only hand it to a wait or to `pending_count`. `mbarrier.pending_count` of a state without a missing arrival is 2²⁰ and not 0.
- **More than 1,048,575 bytes** too few or too many stop, and so do more arrivals than are missing. A GB10 stops too.

## What the copies do

- **They come late.** A copy into shared memory comes when a lane waits at its barrier, in one piece or in two and in a drawn order, and at the latest when the block ends. Until then the destination has the pattern 0xA5. So a kernel that reads too early, or
  expects too few bytes, shows it.
- **A copy to global memory** reads its source at `wait_group` or `wait_group.read`. It writes at `wait_group`, or when the lane ends. A lane that ends without one of the two waits stops.
- **`.ignore_oob`:** the ignored bytes are not read, and 0xA5 stays in their place. PTX leaves them open. On a GB10 they had what the source had.
- **Bytes that are no multiple of 16** stop. A GB10 leaves out the rest, and then its barrier never completes. A size of 0 does nothing. An address that is no multiple of 16 stops in both.
- **The barrier must be in the block that gets the bytes.**

## Reductions

Whole numbers wrap around. `inc` gives 0 if what is there is not less than the operand, else one more. `dec` gives the operand if what is there is 0 or more than the operand, else one less.

- **Sums of FP32, FP64, FP16 and BF16** are rounded to nearest even and keep subnormal numbers, also `add.f32` without `.noftz`.
- **A NaN** comes out as 7fffffff or 7fff. For FP64 it is the NaN that comes, else the one that is there, with every bit and not made quiet. ∞ − ∞ is fff8000000000000.
- **`min` and `max`** of FP16 and BF16 take the number if one of two is a NaN, and −0 is less than +0.

## What is not there

| Missing | What happens |
|---|---|
| `cp.async.bulk.tensor` and `cp.reduce.async.bulk.tensor`, `tensormap` instructions | Refused by the translator |
| `st.async` of `.b128`, `mbarrier.arrive.noComplete`, `mbarrier.check_layout`, 32-bit generic addresses | Refused by the translator |
| A missing `fence.proxy` | Not found. The emulator has one path to memory |
| Variables declared `__shared__` with a value of the library | The barrier and the buffers must be in the [shared memory of the launch](CUDA_SCOPE.md#what-they-do) |
| Time, and the order in which a device moves the bytes | Nothing is said about it |

**Under the race check** a copy from global memory to the block's own memory is a write that only who has seen the phase end is behind, and a read of the destination while it is on its way stops. The check does not know copies to global memory, between blocks,
`st.async` and reductions: it stops at them.
