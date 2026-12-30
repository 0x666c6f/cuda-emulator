// The sizes that side_limits.cu asks for: at each limit, one over it, and two sides at once. A size takes a gigabyte at most.
#pragma once

namespace side_limits {
enum { ARRAY, MIPMAP, PITCH, LINEAR };
enum { LAYERED = 1, SURFACE = 2, CUBE = 4, GATHER = 8 }; // as in CUDA
struct Size {
  const char* name;
  int resource;
  unsigned flags;
  int channels, bits;
  size_t width, height, depth; // of linear memory the width alone
  size_t pitch;                // of pitched memory
};
constexpr size_t K16 = 16384, K32 = 32768, K64 = 65536, K128 = 131072, M256 = 268435456;
constexpr Size kSizes[] = {
    // The limit is one of texels, whatever their size.
    {"1d", ARRAY, 0, 1, 8, K128, 0, 0, 0}, {"1d", ARRAY, 0, 1, 8, K128 + 1, 0, 0, 0}, {"1d", ARRAY, 0, 4, 32, K128, 0, 0, 0}, {"1d", ARRAY, 0, 4, 32, K128 + 1, 0, 0, 0},
    {"2d", ARRAY, 0, 4, 32, K128, 1, 0, 0}, {"2d", ARRAY, 0, 4, 32, K128 + 1, 1, 0, 0}, {"2d", ARRAY, 0, 1, 8, 1, K64, 0, 0}, {"2d", ARRAY, 0, 1, 8, 1, K64 + 1, 0, 0},
    // Two long sides.
    {"2d", ARRAY, 0, 1, 8, K16 + 1, K16 + 1, 0, 0}, {"2d", ARRAY, 0, 1, 8, K32, K32, 0, 0}, {"2d", ARRAY, 0, 1, 8, K128, 8192, 0, 0}, {"2d", ARRAY, 0, 1, 8, K16, K64, 0, 0},
    {"2dgather", ARRAY, GATHER, 1, 8, K32, K32, 0, 0}, {"2dlayered", ARRAY, LAYERED, 1, 8, K32, K32, 1, 0}, {"2dmipmap", MIPMAP, 0, 1, 8, 8192, K32, 0, 0},
    {"3d", ARRAY, 0, 1, 8, K16, K16, 2, 0}, {"3d", ARRAY, 0, 1, 8, K16, 2, K16, 0}, {"3d", ARRAY, 0, 1, 8, 2, K16, K16, 0},
    {"3d", ARRAY, 0, 1, 8, 8192, 2, K16 + 1, 0}, {"3d", ARRAY, 0, 1, 8, 8193, 2, K16 + 1, 0}, {"3d", ARRAY, 0, 1, 8, 2, 8192, K16 + 1, 0}, {"3d", ARRAY, 0, 1, 8, 2, 8193, K16 + 1, 0},
    {"3d", ARRAY, 0, 1, 8, 8192, 2, K32, 0}, {"3d", ARRAY, 0, 1, 8, 2, 8192, K32, 0}, {"3d", ARRAY, 0, 1, 8, 8192, 2, K32 + 1, 0},
    // Numbers of layers.
    {"1dlayered", ARRAY, LAYERED, 1, 8, 2, 0, 2048, 0}, {"1dlayered", ARRAY, LAYERED, 1, 8, 2, 0, 2049, 0}, {"2dlayered", ARRAY, LAYERED, 1, 8, 2, 2, 2048, 0}, {"2dlayered", ARRAY, LAYERED, 1, 8, 2, 2, 2049, 0},
    {"cubelayered", ARRAY, LAYERED | CUBE, 1, 8, 2, 2, 2046, 0}, {"cubelayered", ARRAY, LAYERED | CUBE, 1, 8, 2, 2, 2052, 0},
    // Mipmaps of the other kinds.
    {"3dmipmap", MIPMAP, 0, 1, 8, K16, 2, 2, 0}, {"3dmipmap", MIPMAP, 0, 1, 8, K16 + 1, 2, 2, 0}, {"3dmipmap", MIPMAP, 0, 1, 8, 2, K16, 2, 0}, {"3dmipmap", MIPMAP, 0, 1, 8, 2, K16 + 1, 2, 0},
    {"3dmipmap", MIPMAP, 0, 1, 8, 2, 2, K32, 0}, {"3dmipmap", MIPMAP, 0, 1, 8, 2, 2, K32 + 1, 0}, {"3dmipmap", MIPMAP, 0, 1, 8, 8193, 2, K16 + 1, 0},
    {"1dlayeredmipmap", MIPMAP, LAYERED, 1, 8, K32, 0, 2, 0}, {"1dlayeredmipmap", MIPMAP, LAYERED, 1, 8, K32 + 1, 0, 2, 0}, {"1dlayeredmipmap", MIPMAP, LAYERED, 1, 8, 2, 0, 2049, 0},
    {"2dlayeredmipmap", MIPMAP, LAYERED, 1, 8, K32, 2, 2, 0}, {"2dlayeredmipmap", MIPMAP, LAYERED, 1, 8, K32 + 1, 2, 2, 0}, {"2dlayeredmipmap", MIPMAP, LAYERED, 1, 8, 2, K32 + 1, 2, 0},
    {"2dlayeredmipmap", MIPMAP, LAYERED, 1, 8, 2, 2, 2049, 0}, {"cubemipmap", MIPMAP, CUBE, 1, 8, K32 + 1, K32 + 1, 6, 0}, {"cubelayeredmipmap", MIPMAP, LAYERED | CUBE, 1, 8, 2, 2, 2052, 0},
    // Arrays that surfaces may use too.
    {"1dsurface", ARRAY, SURFACE, 1, 8, K32, 0, 0, 0}, {"1dsurface", ARRAY, SURFACE, 1, 8, K32 + 1, 0, 0, 0}, {"1dsurface", ARRAY, SURFACE, 1, 8, K128, 0, 0, 0}, {"1dsurface", ARRAY, SURFACE, 1, 8, K128 + 1, 0, 0, 0},
    {"2dsurface", ARRAY, SURFACE, 1, 8, K128, 2, 0, 0}, {"2dsurface", ARRAY, SURFACE, 1, 8, K128 + 1, 2, 0, 0}, {"2dsurface", ARRAY, SURFACE, 1, 8, 2, K64, 0, 0}, {"2dsurface", ARRAY, SURFACE, 1, 8, 2, K64 + 1, 0, 0},
    {"3dsurface", ARRAY, SURFACE, 1, 8, K16, 2, 2, 0}, {"3dsurface", ARRAY, SURFACE, 1, 8, K16 + 1, 2, 2, 0}, {"3dsurface", ARRAY, SURFACE, 1, 8, 2, K16, 2, 0}, {"3dsurface", ARRAY, SURFACE, 1, 8, 2, K16 + 1, 2, 0},
    {"3dsurface", ARRAY, SURFACE, 1, 8, 2, 2, K16, 0}, {"3dsurface", ARRAY, SURFACE, 1, 8, 2, 2, K16 + 1, 0}, {"3dsurface", ARRAY, SURFACE, 1, 8, 2, 2, K32, 0}, {"3dsurface", ARRAY, SURFACE, 1, 8, 2, 2, K32 + 1, 0},
    {"1dlayeredsurface", ARRAY, SURFACE | LAYERED, 1, 8, K32, 0, 2, 0}, {"1dlayeredsurface", ARRAY, SURFACE | LAYERED, 1, 8, K32 + 1, 0, 2, 0}, {"2dlayeredsurface", ARRAY, SURFACE | LAYERED, 1, 8, K32, 2, 2, 0},
    {"2dlayeredsurface", ARRAY, SURFACE | LAYERED, 1, 8, K32 + 1, 2, 2, 0}, {"2dlayeredsurface", ARRAY, SURFACE | LAYERED, 1, 8, 2, K32 + 1, 2, 0}, {"cubesurface", ARRAY, SURFACE | CUBE, 1, 8, K32 + 1, K32 + 1, 6, 0},
    {"2dgathersurface", ARRAY, SURFACE | GATHER, 1, 8, K32, 2, 0, 0}, {"2dgathersurface", ARRAY, SURFACE | GATHER, 1, 8, K32 + 1, 2, 0, 0},
    {"1dsurfacemipmap", MIPMAP, SURFACE, 1, 8, K32, 0, 0, 0}, {"1dsurfacemipmap", MIPMAP, SURFACE, 1, 8, K32 + 1, 0, 0, 0}, {"2dsurfacemipmap", MIPMAP, SURFACE, 1, 8, K32, 2, 0, 0}, {"2dsurfacemipmap", MIPMAP, SURFACE, 1, 8, K32 + 1, 2, 0, 0},
    {"3dsurfacemipmap", MIPMAP, SURFACE, 1, 8, 2, 2, K16, 0}, {"3dsurfacemipmap", MIPMAP, SURFACE, 1, 8, 2, 2, K16 + 1, 0},
    // Memory: the pitch has a limit in bytes, and a line one in texels.
    {"2dpitch", PITCH, 0, 1, 8, K128, 2, 0, K128}, {"2dpitch", PITCH, 0, 1, 8, K128 + 1, 2, 0, K128 + 256}, {"2dpitch", PITCH, 0, 4, 32, 131070, 2, 0, 2097120}, {"2dpitch", PITCH, 0, 4, 32, 131070, 2, 0, 2097152},
    {"2dpitch", PITCH, 0, 4, 32, K128, 2, 0, 2097152}, {"2dpitch", PITCH, 0, 1, 32, 2, 2, 0, 2097120}, {"2dpitch", PITCH, 0, 1, 32, 2, 2, 0, 2097152}, {"2dpitch", PITCH, 0, 1, 32, 2, 1, 0, 2097152},
    {"2dpitch", PITCH, 0, 1, 8, K16 + 1, K16 + 1, 0, K16 + 256}, {"2dpitch", PITCH, 0, 1, 8, 8192, 65000, 0, 8192}, {"2dpitch", PITCH, 0, 1, 8, 1, 65001, 0, 256},
    {"linear", LINEAR, 0, 1, 8, M256, 0, 0, 0}, {"linear", LINEAR, 0, 1, 8, M256 + 1, 0, 0, 0}, {"linear", LINEAR, 0, 1, 16, M256, 0, 0, 0}, {"linear", LINEAR, 0, 1, 16, M256 + 1, 0, 0, 0},
    {"linear", LINEAR, 0, 4, 32, M256 / 4, 0, 0, 0}, {"linear", LINEAR, 0, 4, 8, M256 + 1, 0, 0, 0},
};
constexpr int kSizeCount = sizeof kSizes / sizeof kSizes[0];
} // namespace side_limits
