# libcu++ with FP16 and BF16 support, behind nvcc.h

CCCL 3.5 declares `struct __half; struct __half2;` and, with its FP16 and BF16 support on, gives `cuda::std::numeric_limits`, the classification functions and `cuda::std::bit_cast` for `__half` and `__nv_bfloat16`. The emulator's types now have CUDA's names in both modes: with `CUDA_EMU_ENABLE_HALF_CLASSES` they are the classes, and without it the plain `struct __half` and `struct __half2` with `half` and `half2` as other names, as in the toolkit's header, and with the conversions to and from `__half_raw` that libcu++ uses. So libcu++ builds behind `nvcc.h` without `CCCL_DISABLE_FP16_SUPPORT` and `CCCL_DISABLE_BF16_SUPPORT`.

`check.py` builds `check.cpp` with the half classes and without them, as Debug and Release, and compares every answer with IEEE's definitions, computed in Python: the fields and the words of `numeric_limits`, and the class, `isnan`, `isinf`, `isfinite`, `isnormal` and `signbit` of all 65,536 words of each type, and each word back through `bit_cast`. These answers follow from the format alone, so no GB10 capture is needed.

Controls that must be refused: the build with `CCCL_DISABLE_FP16_SUPPORT` and `CCCL_DISABLE_BF16_SUPPORT` (libcu++ then answers for neither type), and one answer changed.

The tests that pin `CCCL_DISABLE_FP16_SUPPORT` keep it; `emu/cccl.h` for CUB and Thrust is unchanged.
