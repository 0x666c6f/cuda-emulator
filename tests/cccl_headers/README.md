# The libcu++ headers for the tests

`cccl-3.5.0.tar.xz` has headers and licenses of [NVIDIA/cccl](https://github.com/NVIDIA/cccl), unchanged. Its SHA-256, which CMake checks before it unpacks the file, is `35322b6cb6518c861782e5f71f41258c793a40e4effcf0d315f911f007a65d3f`:

- `libcudacxx/include` of tag v3.5.0, commit 28101b07413743e1dcca8ca8af1cfc63e8cff2d1, the version that CUDA 13.5 has;
- in it `cuda/ptx`, `cuda/ptxs` and `cuda/__ptx` of tag v3.6.1, commit 51ff67e003ddce4f4e54250fb18b3b4906bfc7ef. CUDA 13.5 has these newer than its version says: with those of v3.5.0
  `cuda_ptx_header` does not compile.

Without comments and spaces, CUDA's own copy differs from this in `cuda/ptx`, below `cuda/__ptx` and in `cuda/std/__cccl/ptx_isa.h` alone.

With `CUDA_EMULATOR_FIXTURES=ON` CMake unpacks it, into the build folder or, if that is inside the source tree, below `TMPDIR` or `/tmp`, and the tests of libcu++ run, so hosted CI runs them without a toolkit.
`-DCUDA_EMULATOR_LIBCUDACXX=DIR` takes another copy. The library and the installed package do not have or need it.

CUB and Thrust are not in it. `cccl_replay`, `cccl_faults` and `cccl_stops` need them and minutes of processor time each. `cuda_cxx_replay` and `cuda_cxx_faults` need them too, as `<cuda/buffer>` includes a header of CUB. Without a toolkit CMake leaves the five out and says so.

Made again, byte for byte, with GNU tar 1.35 and xz 5.4:

```sh
git clone https://github.com/NVIDIA/cccl
mkdir -p new cccl-3.5.0
git -C cccl archive v3.5.0 LICENSE libcudacxx/LICENSE.TXT libcudacxx/include | tar -x -C cccl-3.5.0
git -C cccl archive v3.6.1 libcudacxx/include/cuda | tar -x -C new
cd cccl-3.5.0 && mv libcudacxx/include . && mv libcudacxx/LICENSE.TXT LICENSE-libcudacxx.txt && rmdir libcudacxx && cd ..
rm -r cccl-3.5.0/include/cuda/__ptx && cp -r new/libcudacxx/include/cuda/{__ptx,ptx,ptxs} cccl-3.5.0/include/cuda/
chmod -R u=rwX,go=rX cccl-3.5.0
tar --sort=name --mtime='2026-01-01 00:00Z' --owner=0 --group=0 --numeric-owner --format=ustar -cf - cccl-3.5.0 | xz -9e -T1 > cccl-3.5.0.tar.xz
```
