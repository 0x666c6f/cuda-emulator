# Empty context stack pop output

On GB10, `cuCtxPopCurrent` on an empty stack returns
`CUDA_ERROR_INVALID_CONTEXT` (201) and leaves the caller's output untouched.
The old CPU implementation cleared that output. Successful null-output
pop, stack restoration, and one remaining duplicate handle after destroying
a current context are controls. Output contains symbolic context identities.

Spark A gpuq job 1330 compiled the probe with CUDA 13.5 for sm_121a, then
compared two captures byte for byte. `gb10.txt` contains the 166 raw output
bytes. The installed CTest links the unchanged probe against a relocated CPU
package and compares it to the full trace.
