# `libcudacxx_mdspan_submdspan_full_extent`

Verifies `cuda::std::submdspan` and `cuda::std::submdspan_mapping` for a 2D padded `cuda::std::layout_stride` source (`extents<3, 5>`, strides `{17, 2}`) sliced with `(cuda::std::full_extent, pair{2, 5})` against a GB10 (`sm_121a`, CUDA 13.5) hardware capture (`golden.txt`, 79 `uint32_t` words, SHA-256 `162546c9f84ad99352e03a91d2a9bb8c5b6ff8ce0356fa54526f352b4ff70ddc`).

- **Nominal replay:** `79/79` words bit-exact, including `55/55` untouched backing words, preserved static extent `3`, result extents `[3, 3]`, strides `[17, 2]`, mapping/handle offset `4`, and sliced element offsets `[4, 6, 8, 21, 23, 25, 38, 40, 42]`.
- **Wrong-start control (`-DFAULT_WRONG_START`, `[1, 4)` vs `[2, 5)`):** requires exact `17/79` word differences.
- **Compile control (`-DFAULT_WRONG_STATIC_EXTENT`):** fails closed when asserting wrong static extent `2` instead of `3`.
- **Installed consumer:** verifies relocated `find_package(cuda_emulator REQUIRED CONFIG)` with `0` source-tree header leaks (`-H`).
