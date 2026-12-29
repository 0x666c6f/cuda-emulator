# Installed host launch-configuration replay

CUDA 13.5-generated host code uses __cudaPushCallConfiguration to
store configuration and __cudaPopCallConfiguration to retrieve it.
This fixture checks their exact C-linkage function types and the
default arguments using the installed emulator header.

The normal executable links the installed simulator archive and
compares its output byte for byte with the 12 retained GB10 job 320
rows. It checks nesting, independent host threads, zero-grid storage,
and error 52 with untouched outputs when the stack is empty. A
separate grid-only call checks the SDK's default block, byte count
and stream. The default-frame readback is a CPU check based on the
SDK declaration.

The signed-return control compiles against a temporary copy of the
installed header with a signed push result. The type assertion must
reject it. The wrong-order executable builds a copy of the same
implementation with FIFO popping. The comparator must detect exactly
the two reordered nested pops.

Scope is configuration storage for generated host code. The helpers
do not dispatch kernels. Device-side push, allocation failure and
null pop outputs were outside the job 320 capture.

Configure with BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled.
Build cuda_emulator_sim, cuda_emulator_races and
cuda_emulator_device_error_text. Run the installed consumer with

    ctest --test-dir build -R '^call_configuration_installed$' --output-on-failure
