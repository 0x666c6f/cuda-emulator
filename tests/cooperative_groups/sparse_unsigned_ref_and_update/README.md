# Sparse asynchronous unsigned atomic_ref AND update

Spark A GB10 job 1062 captured the CUDA 13.5 coalesced-group
`reduce_update_async` overload using a device-scope unsigned
`cuda::atomic_ref` and `cooperative_groups::bit_and<unsigned>`.
Nonzero high-bit seeds exercise the atomic combination with the group
reduction. One group clears its destination to zero.

Configure this directory with CMAKE_PREFIX_PATH pointing to an installed
cuda-emulator prefix, build, and run CTest. The CPU reference uses a
public group reduction followed by one relaxed atomic update per group.
It replays both 64-byte captures across ascending, descending and seeded:17.

The AND destinations are 0x80000003, 0, 0x90000005 and 0x80000008.
Substituting OR yields 0xffffffff, 0x80000017, 0x90000005 and 0xc000001e.
Exactly three destinations change. The singleton and all 12 guard words
remain intact.

SHA-256 digests:

- `gb10.bin` → `d3a26c6ac21fc8d2b4630d58375e3cadad541e1383b8631007e69b4f364b9d26`
- `gb10-control.bin` → `aef236dae0a5d3be9561b3e755d2cf94a32cd066c32fa489ef22ff92d9759191`
