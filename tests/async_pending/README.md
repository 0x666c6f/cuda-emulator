# Reads of a cp.async in flight

CPU test for the race check of `emu/shared_races.cpp`: CTest `async_pending` without the check, `async_pending_O0` and
`async_pending_O3` with it. It is synthetic and says nothing about device ordering, races or timing.

A lane issues a `cp.async`, a barrier follows, a lane reads the destination, a barrier follows, and the first lane waits. No two of
these accesses race. The read is still wrong: it finds neither the old bytes nor the new ones. In the emulator it finds the 0xA5
pattern, or what a plain store or an atomic update has put there since the issue.

With the check, such a launch stops before the next plain store to one of the bytes that were read. That is the store of the wait at
the latest. It can also be the next copy to the same row, or a plain store of another lane. The message names the read, the byte, the copy's
group and the lane that issued it:

```
cuda_emu: the ldmatrix by thread 37 was of the destination of a cp.async in flight, in shared memory at byte 88: 8 of its 8 bytes, group 0 of thread 5 (block 0.0.0, thread 5, warp 0, lane 5)
```

It does not stop at the read itself, so the kernel goes on with what it read until that store. In return a read costs nothing more. A
data race found by then, also by that store, is reported instead, as before.

An atomic counts as a read here, not as that store, also when it changes the word. So after a read in flight an `atomicAdd` of 1 to
the same word returns 0xA5A5A5A5, a later read finds 0xA5A5A5A6, and the launch stops only at the next plain store.

If there were several such reads, the message names one at the lowest byte of that store that was read in flight. There a later load
replaces an earlier one that the barriers put before it, and an atomic an earlier atomic to the same word. Of those left, the lowest
thread is named. So it need not be the first read. With a load of the last three bytes of a word and then an `atomicAdd` to the word,
the message names the atomic, because only the atomic read the first byte. If several copies are in flight at that byte, the message
names the one of the lowest lane, and of that lane the oldest.

`check.cpp` has 24 kernels, each in five warp orders and in a process of its own:

| Kernels | With the check |
|---|---|
| 16 with a read in flight: a whole row, half and one word of a row by `ldmatrix_x4`; loads of 4 bytes and 1 byte, `memcpy` of 12 bytes, an atomic; between warp barriers, also of three lanes only, where one lane waits too deep; by the copying lane itself; two readers, two groups, two lanes that copy; ended by the next copy or by a store of another lane; after such a store | stop with this message |
| 2 where no barrier orders a read and the wait, one of them with an ordered read of a lower byte as well | stop with the message for a race |
| 6 without: the finished one of two groups, copies of two lanes with a different number of empty groups, each waited for at its own depth, an ordered store of another lane that nobody reads before the wait, the words on both sides of a copy, a read before the issue, a row used again after its wait | run to the end |

Without the check all 24 run to the end. The test compares whole messages, except for code addresses and a note on which store of a race
is a `cp.async`'s, and the four words of the row as they were read.

The kernel with an atomic adds 0. No kernel here has an atomic that changes a word in flight.

Not reported: a plain store by another thread to a destination in flight, if barriers order it with the issue and the wait and nobody
reads the bytes in flight. The wait replaces what it wrote. It replaces an atomic update too, but that is reported, as a read. A run without
a stop is no proof that a kernel has no such read, because the check sees only the paths that the run takes.
