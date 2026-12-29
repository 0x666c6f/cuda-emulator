// Every declaration of declarations.txt, called for its value. CUDA's own names and headers alone: nvcc takes this file as it is, and g++ with `-include nvcc.h`.
#include <type_traits>

#include "values.h"

#define PUT(i, k, v) output[size_t(2 * (i) + (k)) * threads + thread] = (v)
#define TYPED(R, ...)           \
  const auto r = __VA_ARGS__;   \
  static_assert(std::is_same<decltype(r), std::add_const<R>::type>::value, "another result type than declared")
#define VALUE(i, R, ...) \
  {                      \
    TYPED(R, __VA_ARGS__); \
    PUT(i, 0, word(r));  \
  }
#define FLAG(i, R, ...)                                                   \
  {                                                                       \
    int flag = 0;                                                         \
    bool first = false, second = false;                                   \
    TYPED(R, __VA_ARGS__);                                                \
    PUT(i, 0, word(r));                                                   \
    PUT(i, 1, word(flag) | word(first) << 32 | word(second) << 33);       \
  }
#define ATOMIC(i, R, T, ...)                        \
  {                                                 \
    T* const cell = reinterpret_cast<T*>(cells + thread); \
    const T before = arg<T, 0>(in);                 \
    *cell = before;                                 \
    TYPED(R, __VA_ARGS__);                          \
    PUT(i, 0, word(r));                             \
    PUT(i, 1, word(*cell));                         \
  }
// Each thread writes a word, and after the barrier reads the one of another thread among its n.
#define ORDER(i, among, n, ...)                                                        \
  {                                                                                    \
    const int here = threadIdx.x, first = here / (n) * (n);                            \
    __syncthreads();                                                                   \
    together[here] = in[0] ^ (i);                                                      \
    __VA_ARGS__;                                                                       \
    PUT(i, 0, together[first + (here - first + (n) / 2 + 1) % (n)]);                   \
    __syncthreads();                                                                   \
  }
#define NOVALUE(i, ...) __VA_ARGS__;

#define PART 0
#define KERNEL part0
#include "part.h"
#undef PART
#undef KERNEL
#define PART 1
#define KERNEL part1
#include "part.h"
#undef PART
#undef KERNEL
#define PART 2
#define KERNEL part2
#include "part.h"
#undef PART
#undef KERNEL
#define PART 3
#define KERNEL part3
#include "part.h"
#undef PART
#undef KERNEL
#define PART 4
#define KERNEL part4
#include "part.h"
#undef PART
#undef KERNEL
#define PART 5
#define KERNEL part5
#include "part.h"
#undef PART
#undef KERNEL
#define PART 6
#define KERNEL part6
#include "part.h"
#undef PART
#undef KERNEL
#define PART 7
#define KERNEL part7
#include "part.h"
#undef PART
#undef KERNEL
#include "clusters.h"
