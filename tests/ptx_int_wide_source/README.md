# Narrow integer source types in wider registers

A 32- or 64-bit source register supplies its low byte or halfword to
the integer conversion. The instruction's source type determines how
to interpret those bits. The result is widened to a signed or unsigned
32- or 64-bit result. Applicable signed-to-unsigned saturation clamps
negative input to zero.

Every low-halfword encoding is tested in both source widths with varying
upper bits. Changing a signed byte to unsigned and dropping saturation
change their intended columns only. The independent integer oracle uses
modular arithmetic and validates the native panels before freezing them.
