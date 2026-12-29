// SPDX-License-Identifier: Apache-2.0
// Every overload of mma_sync and bmma_sync that CUDA has: X(m, n, k, type, layout of A, layout of B, type of D, type of C, extra). extra is -1, or satf, or 2 for XOR and 3 for AND.
#define LAYOUTS(X, M, N, K, T, D, C, E) \
  X(M, N, K, T, row_major, col_major, D, C, E) X(M, N, K, T, col_major, col_major, D, C, E) X(M, N, K, T, row_major, row_major, D, C, E) X(M, N, K, T, col_major, row_major, D, C, E)
#define SHAPES(X, M, N, K)                                                                                                \
  LAYOUTS(X, M, N, K, __half, __half, __half, -1) LAYOUTS(X, M, N, K, __half, float, __half, -1)                          \
  LAYOUTS(X, M, N, K, __half, float, float, -1) LAYOUTS(X, M, N, K, __half, __half, float, -1)                            \
  LAYOUTS(X, M, N, K, __nv_bfloat16, float, float, -1)                                                                    \
  LAYOUTS(X, M, N, K, signed char, int, int, 0) LAYOUTS(X, M, N, K, signed char, int, int, 1)                             \
  LAYOUTS(X, M, N, K, unsigned char, int, int, 0) LAYOUTS(X, M, N, K, unsigned char, int, int, 1)
#define OVERLOADS(X)                                                                                                      \
  SHAPES(X, 16, 16, 16) SHAPES(X, 32, 8, 16) SHAPES(X, 8, 32, 16)                                                         \
  LAYOUTS(X, 16, 16, 8, precision::tf32, float, float, -1) LAYOUTS(X, 8, 8, 4, double, double, double, -1)                \
  X(8, 8, 32, experimental::precision::u4, row_major, col_major, int, int, 0) X(8, 8, 32, experimental::precision::u4, row_major, col_major, int, int, 1)   \
  X(8, 8, 32, experimental::precision::s4, row_major, col_major, int, int, 0) X(8, 8, 32, experimental::precision::s4, row_major, col_major, int, int, 1)   \
  X(8, 8, 128, experimental::precision::b1, row_major, col_major, int, int, 2) X(8, 8, 128, experimental::precision::b1, row_major, col_major, int, int, 3)
