/**
 * @file        gpu/xenos/vulkan/tiled_32bpp_glsl.h
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */
#pragma once

namespace rex::gpu::vulkan {

/**
 * GLSL for scaled resolve data of 2D 32bpp textures, shared by the direct resolve writing it and the
 * direct texture load reading it. Needs SCALE_X and SCALE_Y defined.
 */
inline constexpr char kTiled32bppGLSL[] = R"(
uint TiledOffset2D32bpp(uvec2 p, uint pitch_div_32) {
  uint macro = ((p.x >> 5u) + (p.y >> 5u) * pitch_div_32) << 9u;
  uint micro = ((p.x & 7u) + ((p.y & 14u) << 2u)) << 2u;
  uint offset = macro + ((micro & ~15u) << 1u) + (micro & 15u) + ((p.y & 1u) << 4u);
  return ((offset & ~511u) << 3u) + ((p.y & 16u) << 7u) + ((offset & 448u) << 2u) +
         (((((p.y & 8u) >> 2u) + (p.x >> 3u)) & 3u) << 6u) + (offset & 63u);
}

// Index of the 16 byte vector with a group of 4x1 host pixels. Each guest group of 4x1 pixels is
// SCALE_X * SCALE_Y host groups of 4x1, column by column.
uint ScaledGroupIndex(uvec2 group, uint pitch_div_32) {
  const uvec2 scale = uvec2(SCALE_X, SCALE_Y);
  uvec2 guest_group = group / scale;
  uvec2 host_group = group - guest_group * scale;
  uint guest_offset = TiledOffset2D32bpp(uvec2(guest_group.x << 2u, guest_group.y), pitch_div_32);
  return (guest_offset >> 4u) * (scale.x * scale.y) + host_group.x * scale.y + host_group.y;
}

uvec4 EndianSwap32(uvec4 value, uint endian) {
  if (endian == 1u || endian == 2u) {
    value = ((value & 0x00FF00FFu) << 8u) | ((value & 0xFF00FF00u) >> 8u);
  }
  if (endian == 2u || endian == 3u) {
    value = (value << 16u) | (value >> 16u);
  }
  return value;
}

uint Float24To32(uint f24) {
  if (f24 == 0u) {
    return 0u;
  }
  uint mantissa = f24 & 0xFFFFFu;
  int exponent = int(f24 >> 20u);
  if (exponent == 0) {
    int msb = findMSB(mantissa);
    mantissa = (mantissa << uint(20 - msb)) & 0xFFFFFu;
    exponent = msb - 19;
  }
  return (uint(exponent + 112) << 23u) | (mantissa << 3u);
}

// Texel of the R32_UINT view of a texture. The depth format is 0 for color, 1 for unorm24, 2 for
// float24.
uint TextureTexel(uint texel, uint depth_format) {
  if (depth_format == 1u) {
    uint depth = texel >> 8u;
    return floatBitsToUint(float(depth + (depth >> 23u)) * (1.0 / 16777216.0));
  }
  return depth_format == 2u ? Float24To32(texel >> 8u) : texel;
}
)";

}  // namespace rex::gpu::vulkan
