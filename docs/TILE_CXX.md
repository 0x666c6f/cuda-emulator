# CUDA Tile C++

`#include <cuda_tile.h>` takes a kernel of CUDA Tile C++ as it is: blocks work on whole tiles, not on threads. It needs `-std=c++20` and `-DCUDA_EMU_ENABLE_HALF_CLASSES`, both for the whole build, and it is outside API 1.

```cpp
#include <cuda_builtins.h>
#include <cuda_tile.h>
namespace ct = cuda::tiles;

__tile_global__ void square(const float* from, float* to) {
  auto x = ct::partition_view(ct::tensor_span(from, ct::extents<unsigned, 64>{}), ct::shape<16>{});
  auto y = ct::partition_view(ct::tensor_span(to, ct::extents<unsigned, 64>{}), ct::shape<16>{});
  auto t = x.load(ct::bid().x);
  y.store(t * t, ct::bid().x);
}

emu::run_tiles(4, [&] { square(from, to); });  // square<<<4>>>(from, to)
```

A program needs a [region of shared memory](CUDA_SCOPE.md) for its launches, as for other kernels.

## What there is

| | |
|---|---|
| Elements | Whole numbers of 8 to 64 bits, `bool`, `float`, `double`, `__half`, `__nv_bfloat16`, and pointers to them |
| Types | `tile`, `shape`, `extents`, `strides`, `offsets`, `integral_constant` with `_ic`, the concepts, and the types of results. They are those of CUDA's header |
| Arithmetic | `+ - * / %`, `add`, `sub`, `mul`, `div`, `fma` with the four roundings, and with `round_subnormals_to_zero` for `float`. `ceildiv`, `floordiv`, `mulhi`, `abs`, `max`, `min` with and without `propagate_nan` |
| Bits, comparisons | `& \| ^ ~ << >>`, all six comparisons, `&& \|\| !`, `isnan`, `isinf`, `select` |
| Conversions | `element_cast`, to a shorter `float` also toward zero and from `double` in all four roundings, `element_bitcast` |
| Shapes | Broadcasting, `reshape`, `broadcast`, `transpose`, `cat`, `extract`, `insert`, `iota`, `full`, `zeros`, `ones` |
| Reductions | `reduce_max`, `reduce_min`, `reduce_bitand`, `reduce_bitor`, `reduce_bitxor`, `sum` and `prod` of whole numbers, `all_of`, `any_of` |
| Memory | `tensor_span` with `layout_right`, `layout_left` and `layout_strided`, `partition_view` with `load`, `store`, `load_masked` with each padding, `store_masked`, and `load`, `store` and their `_masked` forms with tiles of pointers |
| The block | `bid`, `num_blocks` |

## What a GB10 does that a reader may not expect

- **A NaN** comes out as 7fffffff or 7fff, also from `-x` and `abs`. FP64 keeps one of its operands, made quiet. If both operands of a sum or product are NaNs, `tileiras` picks which one, and the emulator's pick can be the other.
- **`max` and `min`** take −0 as less than +0, and a number before a NaN.
- **With `round_subnormals_to_zero`** a result is 0 if it is below the normal numbers after it is rounded to 24 bits as if the exponent went on. So a product just below 2⁻¹²⁶ can become 0 or 2⁻¹²⁶.
- **`mulhi`** takes both operands as numbers without a sign, for types that have one too.
- **A floating point number becomes one of 8 bits** by way of 16 bits: it ends at the limits of 16 bits, and the upper half is lost. 300 is 44 as `int8_t`. The other whole numbers end at their own limits.
- **A NaN becomes** 0, or the top bit alone if one of the two types has 64 bits.

## What is not there

| Missing | What happens |
|---|---|
| Sums, products and scans of floating point numbers | They do not compile. `tileiras` picks the order of the additions |
| `matmul`, `mma`, `scaled_mma`, `sqrt`, `exp`, `sin` and the other functions, `max_element`, `min_element`, `reduce_max` and `reduce_min` of floating point numbers | They do not compile |
| Atomics, `strided_view`, `gather_scatter_view`, `repack`, `permute`, `irange`, `assume_…`, `element_cast` with `saturate_finite` or ties away from zero | They do not compile |
| `__nv_fp8_…`, `__nv_fp4_e2m1`, `__nv_tf32` as elements | They do not compile |
| Fusing | `tileiras` rounds `x * y + z` once, if nothing else uses the product. Here each operator rounds. Write `fma` where the bits matter |

These stop with a message, where CUDA leaves the result open: a tile that is not wholly in its tensor without `_masked`, a whole number divided by 0, a shift by the width or more, `extract` and `insert` of a part that is not there, and memory that is null or not aligned.

[The tests](../tests/tile_cxx/README.md) hold each of these to a GB10.
