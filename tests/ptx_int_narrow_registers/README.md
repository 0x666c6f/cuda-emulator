# Wide destination registers for narrow integer conversions

The matrix covers signed and unsigned 32-bit inputs, signed and unsigned
8- and 16-bit instruction types, with and without saturation, in 32- and
64-bit destination registers. Conversion first yields the narrow value.
The destination register is then sign- or zero-extended according to
the instruction's destination type.

The 65,536 inputs include saturation boundaries, a contiguous signed
interval, and a deterministic sweep of the full 32-bit word space.
The checker covers the complete output register. Switching a signed
byte conversion to unsigned and dropping unsigned short saturation each
changes only the intended column. The Python integer oracle can
independently regenerate the capture digests with `freeze.py`.
