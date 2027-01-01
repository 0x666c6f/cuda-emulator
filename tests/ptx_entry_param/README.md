# Register-addressed entry parameter loads

CUDA 13.5.79 accepted 156 register-addressed kernel entry parameter load
spellings on sm_121a. The matrix includes 39 scalar or vector shapes for each
combination of plain or explicit `.weak` and `.param` or `.param::entry`.
The address operand is a 64-bit state-space address produced by
`cvta.to.param::entry.u64` from a lane-visible `__grid_constant__` argument.
For CPU execution, the launch harness supplies that argument's explicit
`Space::parameter` binding. The load checks the entire range and its natural
alignment before reading. Device-function parameter access, named argument
slots, displacement forms, and memory ordering effects are outside this matrix.

Spark A GB10 gpuq gate 1305 built the generated matrix with
`nvcc -arch=sm_121a -O3` and captured two identical 19,968-byte outputs.
Each instruction has eight records in distinct output slots. Lanes read
different 16-byte tiles of the by-value argument. The map records the exact
slot order and source and output hashes. The Python oracle computes expected
bytes starting from the argument byte recipe, including integer sign extension.

The CTest applies the source translator and links against a relocated CPU
package in three block orders. Two wrong-address controls must match their
own predicted output and disagree with GB10. Separate runtime controls cover
misalignment, crossing the bound parameter end, a constant-space binding at
the same numerical offset, and a generic pointer used as a parameter offset.

Run the compiler-side negative controls with
`python3 -IB tests/ptx_entry_param/check.py --ptxas /path/to/ptxas`.
The cases cover an entry-space store, function-space load in a kernel, acquire
modifier in entry parameter space, and an oversized vector.
