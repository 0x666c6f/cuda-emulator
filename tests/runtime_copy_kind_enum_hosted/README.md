# Hosted CPU Runtime copy-kind enum ABI

Configure the emulator with CUDA_EMULATOR_FIXTURES=ON, build it, then use
ctest --test-dir BUILD_DIR -R '^installed_runtime_copy_kind_enum$'.

The object-only C++17 consumer runs its original 16 compile-time assertions
against a relocated package. They cover all five values, the unsigned int
underlying type, and size and alignment of four bytes. A private header
copy swaps host-to-device and device-to-host. The registration requires
both value assertions to reject the swap. The CUDA 13.5 reference was
verified separately. This test needs no toolkit, GPU, consumer link step
or Runtime API call.
