# Scalar FP32 narrowing to FP16 and BF16

The 16 forms combine four rounding modes, two destination formats,
and optional source flush. The ordinary forms preserve signed zero
and infinity and emit 0x7fff for NaN. On GB10, BF16 with FTZ flushes
FP32 subnormals to signed zero before rounding. FP16 with FTZ still
observes those inputs. For example, upward rounding of the smallest
positive FP32 subnormal gives 0x0001 in FP16 and 0x0000 in BF16.
The directed-down negative counterparts are 0x8001 and 0x8000.

The corpus covers FP32 signed subnormals, neighborhoods of normal,
underflow and overflow boundaries, ties, NaNs, infinities and
pseudorandom values. The binary64 lattice oracle independently
selects adjacent output values. Forcing input flush on FP16 and
removing it on BF16 are independent planted faults.
CTest target: `inline_ptx_fp32_short_ftz`.

[PTX conversion specification](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
