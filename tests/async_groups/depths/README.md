# Waits for all but the last groups

`cp.async.wait_group N`, `__pipeline_wait_prior(N)`, and `wait_prior<N>()` and `wait(batch)` of `nvcuda::experimental::pipeline`, for each N from 0 to 8. (PTX has no 8 here: that program takes CUDA's function for it.)

- **What each lane does:** ten groups with up to two copies of 4, 8 or 16 bytes each, some without any, and behind each commit a wait of a depth of its own, or none. A third of the time the next group's first copy is issued before that wait. Every copy has 16 bytes for itself between two guards of 16. Behind each wait the lane writes down all 656 bytes of its row.
- **What is compared:** 7,862,257 settled words, the same on a GB10 in two runs (CUDA 13.5, `sm_121`), by a rule in Python and in the emulator: copies that have to be there, copies that were not issued yet, and guards.
- **What is not:** 450,575 words in flight. A device can show old, new or mixed bytes there. On the GB10 449,771 of them had come already. In the emulator they must be the pattern 0xA5.
- **From an installed and moved package,** with and without the race check, in five orders of the lanes. The race check stops at a read of bytes in flight, so that program leaves them out.
- **Control:** each wait one group deeper. In the emulator 133,378 words are then unlike. On the GB10 too the words that this still has to bring were right, and 1,403 and 1,420 of the others were not there yet in two runs.
- **Eight faults** in the package must be found: one group more or fewer from N = 3 on, a copy without a group that counts as one, an empty group that does not count, and a wrong number in one of the spellings.

On a device: `nvcc -std=c++17 -O3 -arch=sm_121 main.cu -o words && ./words > out && python3 -IB check.py judge out`.
