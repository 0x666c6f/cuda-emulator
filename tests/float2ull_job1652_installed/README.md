# FP32 negative quiet NaN to uint64 with round-down and explicit FTZ

GB10 gate 1652 captured `ffc00000` through plain and explicit flush-to-zero
round-down conversion. Both results were `8000000000000000`, matching the
retained plain GB10 reference. The installed test checks both words and
requires substituting zero for the FTZ result to produce one mismatch.

Raw capture SHA-256 is `8a5f16f43d7be9d5da1bb71656fa69fcc035482b234cfd571954d046f0ca954a`.
