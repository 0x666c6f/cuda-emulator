# `libcudacxx_mdspan_submdspan_strided_slice`

Verifies `cuda::std::submdspan` and `cuda::std::submdspan_mapping` with runtime `cuda::std::strided_slice<size_t, size_t, size_t>` on a 2D padded `cuda::std::layout_stride` source (`extents<5, 6>`, strides `{19, 2}`) against a GB10 (`sm_121a`, CUDA 13.5) hardware capture (`golden.txt`, 116 `uint32_t` words, SHA-256 `0e991d168351f31a50c6697d6a25dfe35a927853a0473d91a43a8161c6cb4cfa`).

- **Nominal replay:** `116/116` words bit-exact, including `98/98` untouched backing words, result extents `[2, 3]`, strides `[38, 4]`, mapping/handle offset `21`, and sliced element offsets `[21, 25, 29, 59, 63, 67]`.
- **Wrong-stride control (`-DFAULT_WRONG_STRIDE`, step `3` vs `2` on dim 1):** requires exact `13/116` word differences.
- **Compile control (`-DFAULT_WRONG_STATIC_EXTENT`):** fails closed when asserting static extent `2` instead of `dynamic_extent`.
- **Installed consumer:** verifies relocated `find_package(cuda_emulator REQUIRED CONFIG)` with `0` source-tree header leaks (`-H`).
