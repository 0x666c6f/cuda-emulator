# Driver stream context lookup

The CUDA 13.5 Driver SDK specifies an ABI transition
for canonical `cuStreamGetCtx`: queries from CUDA 9.2 return the
two-argument function and queries from CUDA 12.5 return the
three-argument function, in both legacy and per-thread default-stream
modes. The literal linked `cuStreamGetCtx_v2` spelling is unavailable
through the tested driver lookup.

Spark A gate 3660 ran the unchanged probe twice, yielding 24 identical
rows with SHA-256
`0b19d74482e4894aa2e4a565692f6e313af0d073b0e5cbbcb94d62217acd24e6`.
The probe verifies the requested ABI, ordinary stream context ownership
across a current-context change and independent optional outputs for a
created stream. It does not create green contexts.

The relocated test rejects using the old layout for the modern
lookup and suppressing the ordinary stream's green-context output.
