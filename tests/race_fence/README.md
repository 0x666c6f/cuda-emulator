# Fences in the race check

CPU test of what `__threadfence`, `__threadfence_block` and `__threadfence_system` order under [the race check](../../docs/CUDA_SCOPE.md#fences-in-the-race-check). It is synthetic. The rule is from the text of the PTX memory model, and no device was asked.

`check.cpp` runs at `-O0` and `-O3`: 75 kernels with three seeds and two pairs of launches, 227 cases. Each is a process of its own for at most 20 seconds, and must run to its end or stop with the race.

| Kernels | What |
|---|---|
| a word from one block to the next | published by two fences and an atomic, with a flag of 32 and 64 bits, read as `volatile` or by an atomic. A race without either fence, with a block fence on either side, with a fence on the wrong side of the flag or of the data, with another flag, and with nothing read between the fences |
| three blocks | a chain of atomics, an order passed on by a second flag or by a barrier in the block between, and a store behind two reads of which one is not published |
| all lanes, as a kernel has it | fence, barrier, count, and then look, barrier, fence. The same with fences left out, on one lane alone, or for the block alone. By `__syncthreads`, `__syncwarp` and a `__syncwarp` of some lanes |
| one block | block fences are enough there. A flag in shared memory ends with its block. A `cp.async` that began before the fence still races |
| the flag | a `volatile` load and an atomic do not race. Plain and `volatile` stores and plain loads do |
| an update that was seen | a lane may clear a count that it has read, as the last block of a launch does, and so may a lane behind a barrier with it. Not if it has not read it, if another update came behind, or for another word. The same after forty other words, and when it has read the count twice |
| what is not looked at | twenty lanes read a word and another one writes it, behind all of them or all but the last. Plain and `volatile` reads and an atomic, in both orders. Shared memory before and behind a barrier |
| two launches | a launch takes nothing over from the one before |

`python3 -IB tests/race_fence/falsify.py` builds the race check as it is and seventeen copies with one fault each. Sixteen must have exactly the named cases wrong, and in the last one, where no fence takes in what was seen, all published words must be races. CTest does not run it.
