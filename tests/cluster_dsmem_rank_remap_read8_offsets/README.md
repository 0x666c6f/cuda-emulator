# Two-hop byte reads at different shared-memory offsets

The first remote read uses byte offset 3. The second advances the first
peer's pointer to byte offset 10 and remaps it to the final peer. Adjacent
guard bytes encode their block and offset, and the fixture checks both
local triplets in every block.

Two wrong-hop controls check exact alternate triplets with the other hop
unchanged. The widened-load control models a little-endian 16-bit result
by including the next byte at each hop. The verifier checks the exact
widened value and then rejects it against the expected single byte. It
also verifies the guards and local data in every mode.

The fixture uses two grids of portable 2x2x2 clusters. The relocated
consumer replays the 128 block records captured on Spark A GB10 gate
1781 with CUDA 13.5 targeting sm_121a, including all three controls.
It compares 1,536 values and 128 mapping flags.
