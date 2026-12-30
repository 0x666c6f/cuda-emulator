# FP16 source in a wider register

The low halfword supplies the binary16 encoding in a 32- or 64-bit
source register. The FP32 conversion canonicalizes NaNs. The FP64
conversion preserves the sign and payload and sets the quiet bit.
Optional unit saturation maps negative values and NaNs to positive
zero. FP16 subnormals widen to normal FP32 values with or without FTZ.

Every binary16 encoding is tested in both source register widths, with
nonconstant upper bits. The two faults remove saturation and select the
wrong halfword. The independent Python format decoder validates the
native panels before `freeze.py` records per-form digests.
