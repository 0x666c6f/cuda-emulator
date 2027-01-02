# Packed E3M2 FP32 overflow beside a negative finite midpoint

The probe pairs positive `32.0`, the first power of two beyond E3M2's
finite range, with `-26.0`, exactly halfway between `-24.0` and `-28.0`.
Both lane orders run under all four CUDA rounding modes.

The overflow lane always clamps to `+28.0` (code `0x1f`). The finite
lane selects `-24.0` (code `0x3e`) under nearest-even, toward zero,
and upward, or `-28.0` (code `0x3f`) under downward rounding.

| Rounding | Overflow first | Midpoint first |
| --- | --- | --- |
| Nearest-even | 3e1f | 1f3e |
| Toward zero | 3e1f | 1f3e |
| Upward | 3e1f | 1f3e |
| Downward | 3f1f | 1f3f |

Lowering the overflow clamp by one code changes only the `32.0` lane to
`0x1e`. Compile `overflow.cu` as C++17 against CUDA 13.5.1 for the host
reference. Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to
regenerate the hardware reference in `golden.hex`.
