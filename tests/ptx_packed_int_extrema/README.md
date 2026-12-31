# Packed byte and halfword integer min/max

Each lane independently selects the lesser or greater signed or
unsigned value. The signed ReLU forms clamp a negative selected value
to zero. CUDA 13.5.1 accepts the twelve tested forms on sm_121a.

The frozen input patterns exercise every low halfword and permute the
upper halfword. The oracle compares every output lane. Changing signed
ordering to unsigned and dropping ReLU alter only the intended columns.
NVCC and strict lowering reject the tested unsigned ReLU and saturation
modifiers.
