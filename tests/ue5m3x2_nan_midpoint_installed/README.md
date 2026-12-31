# Packed UE5M3 NaN and midpoint

The unchanged consumer pairs 1.1875 with a positive quiet NaN and a negative signaling NaN, both with payloads. It exercises both lane orders for double, float, half, and bfloat16 under both saturation options and all four rounding modes.

`gb10.hex` records 128 packed words as raw little-endian bytes from GB10 (`sm_121a`), built with CUDA 13.5.1 (`nvcc 13.5.79`). The CUDA 13.5.1 host emits the same bytes. Capture with `nvcc -std=c++17 -arch=sm_121a probe.cu -o probe` and run the executable through the GPU queue. The SHA-256 of the raw stream is `baf360bde3f049071113b86df4a91cb011e0821e19ccd6d9335f9b3798209c6b`.

Nearest-even gives `0x7aff` and `0xff7a`, respectively. The installed test rejects a NaN mapped to finite `0xfe` and a float-only lane swap. Each control must change exactly the expected bytes.
