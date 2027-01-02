# `libcudacxx_mdspan_submdspan_dynamic_layout_left`

Verifies a dynamic-extents (`cuda::std::dextents<size_t, 2>(5, 8)`) `cuda::std::layout_left` source sliced on its noncontiguous axis (dim 1) with `cuda::std::strided_slice<size_t, size_t, size_t>{1, 7, 3}` while retaining its stride-1 axis (dim 0, `cuda::std::full_extent`) against a GB10 (`sm_121a`, CUDA 13.5, `gpuq` gate job `1667`) hardware capture (`golden.txt`, 62 `uint32_t` words, SHA-256 `5176640270d0a31dffec97d5dac620d41b5b4962e9317845f0d119b382426a5f`).

- **Nominal replay:** `62/62` words bit-exact, `25/40` backing words untouched; demotes `layout_left` to `layout_stride`, `rank=2`, `static_extents=[dynamic_extent, dynamic_extent]`, `extents=[5, 3]`, `strides=[1, 15]`, mapping/handle offset `5`, `size=15`, element offsets `[5..9, 20..24, 35..39]`.
- **Wrong-axis control (`-DFAULT_WRONG_AXIS`, striding dim 0 vs dim 1):** requires exact `40/62` word differences.
- **Wrong-offset control (`-DFAULT_WRONG_OFFSET`, offset `2` vs `1`):** requires exact `44/62` word differences.
- **Compile control (`-DFAULT_WRONG_LAYOUT`):** fails closed when asserting `sub` retains `layout_left` instead of demoting to `layout_stride`.
- **Installed consumer:** verifies relocated `find_package(cuda_emulator REQUIRED CONFIG)` in Release and Debug with `0` source-tree header leaks (`-H`).
