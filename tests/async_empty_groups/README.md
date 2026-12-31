# Runs of empty `cp.async` groups

A group without a copy counts too when a wait leaves the last N in flight. Other fixtures have one or two such groups in a row.

- **[main.cu](main.cu):** each lane issues a copy, commits it, commits 0 to 7 empty groups, does the same with a second copy, issues a third one that is in no group yet, and waits for all but the last 0 to 8 groups. All 576 cases, in PTX and with `__pipeline_commit` and `__pipeline_wait_prior`.
- **Who looks:** the lane itself, then another lane behind the block's barrier, and that one again when all is there. Each copy has a guard on both sides.
- **[check.py](check.py)** works out the 81,600 settled words. A GB10 gave them (CUDA 13.5, `sm_121`), the same in two runs. The emulator does from an installed and moved package, with and without the race check, in five orders of the lanes.
- **Not compared with the device:** 15,168 words in flight. On the GB10 99% of them had come already. In the emulator they must be the pattern 0xA5.
- **Control:** each wait one group deeper, on the GB10 too. **Six faults** must be noticed, such as a third or a seventh empty group in a row that does not count.
