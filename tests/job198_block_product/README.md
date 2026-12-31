# Job 198 installed block-product acceptance candidate

The full 74-row retained GB10 trace has the same digest as the
original capture and the job 198 repeat. It contains 24 configurations
across three launch forms and two setter rows. The coverage table
classifies the retained dynamic shared-memory and cross-thread retry
installed replays. The synthetic main-tree launch_limits test checks
product limits through dispatch/abort observations rather than the
exact GB10 return and clearing sequence. The installed cluster-mode
test covers a different attribute rejection.

The selected boundary is the block thread-count product. Every
individual axis in 33×32×1 is in range, but the product is 1056.
It is paired with the accepted 8×8×16 product of 1024. The retained
rows for each form are:

| Block shape | Returned | Peek | Get | Peek after get | Synchronize |
|---|---:|---:|---:|---:|---:|
| 8×8×16 | 0 | 0 | 0 | 0 | 0 |
| 33×32×1 | 1 | 1 | 1 | 0 | 0 |

The standalone CPU fixture uses the existing private validation
model, the installed runtime error slot, and installed synchronization.
Its syntax, basic and extended labels model the three GB10 outcomes.
Accepted modeled launches increment a counter. The rejected shape
leaves that counter unchanged. The fixture does not execute GPU
kernels or exercise public launch lowering.

The wrong-order control consumes the last error before peeking.
It changes exactly the three rejection peeks from 1 to 0.
The fixture matches all six selected rows byte for byte and validates
the digest of all 74 retained rows.

## Reproduce from the tested emulator revision

Copy this directory into tests/job198_block_product. Build and install
the emulator, then let the fixture relocate that install and build
its own consumer.

    cmake -S . -B build -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
    cmake --build build --target cuda_emulator_sim cuda_emulator_races cuda_emulator_device_error_text
    bash tests/job198_block_product/installed.sh build Release
