# Hosted CPU external semaphore signal layout

Configure with CUDA_EMULATOR_FIXTURES=ON, build the package, and run CTest
with -R '^installed_driver_external_semaphore_signal_abi$'.

The registration runs the frozen C11 and C++17 probes against a relocated
install. The expected layout comes from the independently verified CUDA
13.5 result. A private header copy moves flags from 72 to 76 and reserved
from 76 to 80. The test requires both offsets to be rejected in each
language. The CPU test requires no CUDA toolkit, GPU or Driver call.
