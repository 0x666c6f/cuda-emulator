#ifndef SURFACE_ARRAY_FLAGS_CHANNELS_MATRIX_H
#define SURFACE_ARRAY_FLAGS_CHANNELS_MATRIX_H

#include <stddef.h>

namespace surf_matrix {

struct Case {
  const char* name;
  int x, y, z, w;
  int kind;  // 0=Signed, 1=Unsigned, 2=Float, 3=None
  size_t ext_w, ext_h, ext_d;
  unsigned int flags;
};

constexpr unsigned int kDefault = 0x00u;
constexpr unsigned int kLayered = 0x01u;
constexpr unsigned int kSurf = 0x02u;
constexpr unsigned int kCubemap = 0x04u;
constexpr unsigned int kTexGather = 0x08u;

constexpr Case kCases[] = {
    // Part A1: 7 scalar channel descriptors on 2D surface-capable arrays.
    {"scalar_s8_2D",    8,  0,  0,  0, 0, 8, 6, 0, kSurf},
    {"scalar_u8_2D",    8,  0,  0,  0, 1, 8, 6, 0, kSurf},
    {"scalar_s16_2D",  16,  0,  0,  0, 0, 8, 6, 0, kSurf},
    {"scalar_u16_2D",  16,  0,  0,  0, 1, 8, 6, 0, kSurf},
    {"scalar_s32_2D",  32,  0,  0,  0, 0, 8, 6, 0, kSurf},
    {"scalar_u32_2D",  32,  0,  0,  0, 1, 8, 6, 0, kSurf},
    {"scalar_f32_2D",  32,  0,  0,  0, 2, 8, 6, 0, kSurf},

    // Part A2: 7 two-component vector channel descriptors on 2D surface-capable arrays.
    {"vec2_s8x2_2D",    8,  8,  0,  0, 0, 8, 6, 0, kSurf},
    {"vec2_u8x2_2D",    8,  8,  0,  0, 1, 8, 6, 0, kSurf},
    {"vec2_s16x2_2D",  16, 16,  0,  0, 0, 8, 6, 0, kSurf},
    {"vec2_u16x2_2D",  16, 16,  0,  0, 1, 8, 6, 0, kSurf},
    {"vec2_s32x2_2D",  32, 32,  0,  0, 0, 8, 6, 0, kSurf},
    {"vec2_u32x2_2D",  32, 32,  0,  0, 1, 8, 6, 0, kSurf},
    {"vec2_f32x2_2D",  32, 32,  0,  0, 2, 8, 6, 0, kSurf},

    // Part A3: 7 four-component vector channel descriptors on 2D surface-capable arrays.
    {"vec4_s8x4_2D",    8,  8,  8,  8, 0, 8, 6, 0, kSurf},
    {"vec4_u8x4_2D",    8,  8,  8,  8, 1, 8, 6, 0, kSurf},
    {"vec4_s16x4_2D",  16, 16, 16, 16, 0, 8, 6, 0, kSurf},
    {"vec4_u16x4_2D",  16, 16, 16, 16, 1, 8, 6, 0, kSurf},
    {"vec4_s32x4_2D",  32, 32, 32, 32, 0, 8, 6, 0, kSurf},
    {"vec4_u32x4_2D",  32, 32, 32, 32, 1, 8, 6, 0, kSurf},
    {"vec4_f32x4_2D",  32, 32, 32, 32, 2, 8, 6, 0, kSurf},

    // Part A4: All 7 surface-capable layout flag combinations (u32 channel).
    {"layout_1D_surf",             32, 0, 0, 0, 1, 11, 0,  0, kSurf},
    {"layout_2D_surf",             32, 0, 0, 0, 1,  9, 7,  0, kSurf},
    {"layout_3D_surf",             32, 0, 0, 0, 1,  7, 6,  5, kSurf},
    {"layout_1DLayered_surf",      32, 0, 0, 0, 1, 13, 0,  6, kSurf | kLayered},
    {"layout_2DLayered_surf",      32, 0, 0, 0, 1,  8, 6,  5, kSurf | kLayered},
    {"layout_Cubemap_surf",        32, 0, 0, 0, 1,  6, 6,  6, kSurf | kCubemap},
    {"layout_CubemapLayered_surf", 32, 0, 0, 0, 1,  5, 5, 12, kSurf | kCubemap | kLayered},

    // Part B1: Valid array allocations WITHOUT cudaArraySurfaceLoadStore support.
    {"nosurf_1D_default",          32, 0, 0, 0, 1, 11, 0,  0, kDefault},
    {"nosurf_2D_default",          32, 0, 0, 0, 1,  9, 7,  0, kDefault},
    {"nosurf_3D_default",          32, 0, 0, 0, 1,  7, 6,  5, kDefault},
    {"nosurf_1DLayered",           32, 0, 0, 0, 1, 13, 0,  6, kLayered},
    {"nosurf_2DLayered",           32, 0, 0, 0, 1,  8, 6,  5, kLayered},
    {"nosurf_Cubemap",             32, 0, 0, 0, 1,  6, 6,  6, kCubemap},
    {"nosurf_CubemapLayered",      32, 0, 0, 0, 1,  5, 5, 12, kCubemap | kLayered},
    {"nosurf_2D_texgather",        32, 0, 0, 0, 1,  9, 7,  0, kTexGather},

    // Part B2: Combined SurfaceLoadStore + TextureGather flag probe.
    {"combo_2D_surf_texgather",    32, 0, 0, 0, 1,  9, 7,  0, kSurf | kTexGather},

    // Part B3: Invalid channel descriptors with SurfaceLoadStore.
    {"invalid_ch_3comp",           32, 32, 32,  0, 1, 8, 6, 0, kSurf},
    {"invalid_ch_odd24",           24,  0,  0,  0, 1, 8, 6, 0, kSurf},
    {"invalid_ch_mixed",           16, 32,  0,  0, 1, 8, 6, 0, kSurf},
    {"invalid_ch_zero",             0,  0,  0,  0, 1, 8, 6, 0, kSurf},
};

constexpr size_t kNumCases = sizeof(kCases) / sizeof(kCases[0]);

}  // namespace surf_matrix

#endif
