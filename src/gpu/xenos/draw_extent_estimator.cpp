/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <algorithm>
#include <bit>
#include <cfloat>
#include <cstdint>
#include <cstring>

#include <rex/bit.h>
#include <rex/assert.h>
#include <rex/platform/perf.h>
#include <rex/xenos/ucode.h>
#include <rex/xenos/register.h>
#include "gpu/xenos/draw_extent_estimator.h"
#include "gpu/xenos/physical_memory.h"
#include <rex/xenos/fetch.h>
#include <rex/xenos/format.h>
#include <rex/xenos/state.h>
#include <rex/memory.h>
#include "gpu/xenos/host/fixed_point.h"

namespace rex::gpu {

void DrawExtentEstimator::PositionYExportSink::Export(xenos::ucode::ExportRegister export_register,
                                                      const f32* value, u32 value_mask) {
  if (export_register == xenos::ucode::ExportRegister::kVSPosition) {
    if (value_mask & 0b0001) {
      position_x_ = value[0];
    }
    if (value_mask & 0b0010) {
      position_y_ = value[1];
    }
    if (value_mask & 0b0100) {
      position_z_ = value[2];
    }
    if (value_mask & 0b1000) {
      position_w_ = value[3];
    }
  } else if (export_register == xenos::ucode::ExportRegister::kVSPointSizeEdgeFlagKillVertex) {
    if (value_mask & 0b0001) {
      point_size_ = value[0];
    }
    if (value_mask & 0b0100) {
      vertex_kill_ = std::bit_cast<u32>(value[2]);
    }
  } else if (const u32 index = std::to_underlying(export_register);
             index < interpolators_.size()) {
    for (u32 i = 0; i < 4; ++i) {
      if (value_mask & (1u << i)) {
        interpolators_[index][i] = std::bit_cast<u32>(value[i]);
      }
    }
  }
}

std::optional<std::array<f32, 4>> DrawExtentEstimator::GetLastRectangleColor(
    const Shader& pixel_shader) {
  if (!last_rectangle_ || !last_rectangle_->is_flat ||
      !ShaderInterpreter::CanInterpretShader(pixel_shader) ||
      register_file_.Get<xenos::reg::SQ_PROGRAM_CNTL>().param_gen) {
    return std::nullopt;
  }
  class ColorExportSink : public ShaderInterpreter::ExportSink {
   public:
    void Export(xenos::ucode::ExportRegister export_register, const f32* value,
                u32 value_mask) override {
      if (export_register != xenos::ucode::ExportRegister::kPSColor0) {
        return;
      }
      for (u32 i = 0; i < 4; ++i) {
        if (value_mask & (1u << i)) {
          color[i] = value[i];
        }
      }
      written |= value_mask;
    }
    std::array<f32, 4> color = {};
    u32 written = 0;
  } color_export_sink;
  shader_interpreter_.SetShader(pixel_shader);
  shader_interpreter_.SetExportSink(&color_export_sink);
  std::memcpy(shader_interpreter_.GetTempRegisters(), last_interpolators_.data(),
              sizeof(last_interpolators_));
  shader_interpreter_.Execute();
  shader_interpreter_.SetExportSink(nullptr);
  if ((color_export_sink.written & 0b1111) != 0b1111) {
    return std::nullopt;
  }
  return color_export_sink.color;
}

u32 DrawExtentEstimator::EstimateVertexMaxY(const Shader& vertex_shader) {
  REX_PROFILE_SCOPE("gpu");

  const xenos::RegisterFile& regs = register_file_;

  auto vgt_draw_initiator = regs.Get<xenos::reg::VGT_DRAW_INITIATOR>();
  if (!vgt_draw_initiator.num_indices) {
    return 0;
  }
  if (vgt_draw_initiator.source_select != xenos::SourceSelect::kDMA &&
      vgt_draw_initiator.source_select != xenos::SourceSelect::kAutoIndex) {
    return xenos::kTexture2DCubeMaxWidthHeight;
  }

  if (xenos::IsMajorModeExplicit(vgt_draw_initiator.major_mode, vgt_draw_initiator.prim_type) &&
      regs.Get<xenos::reg::VGT_OUTPUT_PATH_CNTL>().path_select ==
          xenos::VGTOutputPath::kTessellationEnable) {
    return xenos::kTexture2DCubeMaxWidthHeight;
  }

  REX_ASSERT(vertex_shader.GetType() == xenos::ShaderType::kVertex);
  REX_ASSERT(vertex_shader.IsUcodeAnalyzed());
  if (!ShaderInterpreter::CanInterpretShader(vertex_shader)) {
    return xenos::kTexture2DCubeMaxWidthHeight;
  }

  auto vgt_dma_size = regs.Get<xenos::reg::VGT_DMA_SIZE>();
  union {
    const void* index_buffer;
    const u16* index_buffer_16;
    const u32* index_buffer_32;
  };
  xenos::Endian index_endian = vgt_dma_size.swap_mode;
  if (vgt_draw_initiator.source_select == xenos::SourceSelect::kDMA) {
    xenos::IndexFormat index_format = vgt_draw_initiator.index_size;
    u32 index_buffer_base = regs[std::to_underlying(xenos::Register::VGT_DMA_BASE)];
    if (index_format == xenos::IndexFormat::kInt16) {
      // Index endianness is handled as in the PrimitiveProcessor.
      if (index_endian == xenos::Endian::k8in32) {
        index_endian = xenos::Endian::k8in16;
      } else if (index_endian == xenos::Endian::k16in32) {
        index_endian = xenos::Endian::kNone;
      }
      index_buffer_base &= ~static_cast<u32>(sizeof(u16) - 1);
    } else {
      REX_ASSERT(index_format == xenos::IndexFormat::kInt32);
      index_buffer_base &= ~static_cast<u32>(sizeof(u32) - 1);
    }
    index_buffer = GetPhysicalToEndForRead(physical_memory_, index_buffer_base);
    if (!index_buffer) {
      return xenos::kTexture2DCubeMaxWidthHeight;
    }
  }
  auto pa_su_sc_mode_cntl = regs.Get<xenos::reg::PA_SU_SC_MODE_CNTL>();
  u32 reset_index = regs.Get<xenos::reg::VGT_MULTI_PRIM_IB_RESET_INDX>().reset_indx;
  u32 index_offset = regs.Get<xenos::reg::VGT_INDX_OFFSET>().indx_offset;
  u32 min_index = regs.Get<xenos::reg::VGT_MIN_VTX_INDX>().min_indx;
  u32 max_index = regs.Get<xenos::reg::VGT_MAX_VTX_INDX>().max_indx;

  auto pa_cl_vte_cntl = regs.Get<xenos::reg::PA_CL_VTE_CNTL>();
  f32 viewport_y_scale =
      pa_cl_vte_cntl.vport_y_scale_ena ? regs.Get<f32>(xenos::Register::PA_CL_VPORT_YSCALE) : 1.0f;
  f32 viewport_y_offset = pa_cl_vte_cntl.vport_y_offset_ena
                              ? regs.Get<f32>(xenos::Register::PA_CL_VPORT_YOFFSET)
                              : 0.0f;

  i32 point_vertex_min_diameter_float = 0;
  i32 point_vertex_max_diameter_float = 0;
  f32 point_constant_radius_y = 0.0f;
  if (vgt_draw_initiator.prim_type == xenos::PrimitiveType::kPointList) {
    auto pa_su_point_minmax = regs.Get<xenos::reg::PA_SU_POINT_MINMAX>();
    point_vertex_min_diameter_float =
        std::bit_cast<i32>(static_cast<f32>(pa_su_point_minmax.min_size) * (2.0f / 16.0f));
    point_vertex_max_diameter_float =
        std::bit_cast<i32>(static_cast<f32>(pa_su_point_minmax.max_size) * (2.0f / 16.0f));
    point_constant_radius_y =
        static_cast<f32>(regs.Get<xenos::reg::PA_SU_POINT_SIZE>().height) * (1.0f / 16.0f);
  }

  // A rectangle list primitive is axis-aligned if its 3 vertices are at distinct corners.
  const bool may_be_rectangle =
      vgt_draw_initiator.prim_type == xenos::PrimitiveType::kRectangleList &&
      vgt_draw_initiator.num_indices == 3 && pa_cl_vte_cntl.vtx_xy_fmt &&
      !pa_cl_vte_cntl.vport_x_scale_ena && !pa_cl_vte_cntl.vport_x_offset_ena;
  const bool may_be_triangle =
      vgt_draw_initiator.prim_type == xenos::PrimitiveType::kTriangleList &&
      vgt_draw_initiator.num_indices == 3;
  triangle_vertex_count_ = 0;
  f32 corners[3][2];
  u32 corner_count = 0;
  bool is_depth_zero = !pa_cl_vte_cntl.vport_z_offset_ena;
  bool is_flat = true;

  f32 max_y = -FLT_MAX;

  shader_interpreter_.SetShader(vertex_shader);

  PositionYExportSink position_y_export_sink;
  shader_interpreter_.SetExportSink(&position_y_export_sink);
  [[maybe_unused]] i64 index_count = 0;
  [[maybe_unused]] i64 executed_vertex_count = 0;
  if (executed_index_bits_.empty()) {
    executed_index_bits_.resize((size_t{1} << 24) / 64);
  }
  for (u32 i = 0; i < vgt_draw_initiator.num_indices; ++i) {
    u32 vertex_index;
    if (vgt_draw_initiator.source_select == xenos::SourceSelect::kDMA) {
      if (i < vgt_dma_size.num_words) {
        if (vgt_draw_initiator.index_size == xenos::IndexFormat::kInt16) {
          vertex_index = index_buffer_16[i];
        } else {
          vertex_index = index_buffer_32[i];
        }
        // The Xenos uses 24 bits of the index, as reset_indx is 24 bit.
        vertex_index = xenos::GPUSwap(vertex_index, index_endian) & 0xFFFFFF;
      } else {
        vertex_index = 0;
      }
      if (pa_su_sc_mode_cntl.multi_prim_ib_ena && vertex_index == reset_index) {
        continue;
      }
    } else {
      REX_ASSERT(vgt_draw_initiator.source_select == xenos::SourceSelect::kAutoIndex);
      vertex_index = i;
    }
    vertex_index =
        std::min(max_index, std::max(min_index, (vertex_index + index_offset) & 0xFFFFFF));

    ++index_count;

    // The result depends only on the clamped index.
    u64& index_bits = executed_index_bits_[vertex_index >> 6];
    const u64 index_bit = u64{1} << (vertex_index & 63);
    if (index_bits & index_bit) {
      continue;
    }
    index_bits |= index_bit;
    executed_indices_.push_back(vertex_index);

    position_y_export_sink.Reset();

    shader_interpreter_.GetTempRegisters()[0] = static_cast<f32>(vertex_index);
    shader_interpreter_.Execute();
    ++executed_vertex_count;

    if (position_y_export_sink.GetVertexKill().has_value() &&
        (position_y_export_sink.GetVertexKill().value() & ~(UINT32_C(1) << 31))) {
      continue;
    }
    if (!position_y_export_sink.GetPositionY().has_value()) {
      continue;
    }
    f32 vertex_y = position_y_export_sink.GetPositionY().value();
    if (may_be_triangle && position_y_export_sink.GetPositionX() &&
        position_y_export_sink.GetPositionZ() && position_y_export_sink.GetPositionW()) {
      triangle_[triangle_vertex_count_++] = {
          *position_y_export_sink.GetPositionX(), vertex_y, *position_y_export_sink.GetPositionZ(),
          *position_y_export_sink.GetPositionW()};
    }
    if (!pa_cl_vte_cntl.vtx_xy_fmt) {
      if (!position_y_export_sink.GetPositionW().has_value()) {
        continue;
      }
      vertex_y /= position_y_export_sink.GetPositionW().value();
    }

    vertex_y = vertex_y * viewport_y_scale + viewport_y_offset;

    if (vgt_draw_initiator.prim_type == xenos::PrimitiveType::kPointList) {
      f32 point_radius_y;
      if (position_y_export_sink.GetPointSize().has_value()) {
        point_radius_y =
            0.5f *
            std::bit_cast<f32>(std::min(
                point_vertex_max_diameter_float,
                std::max(point_vertex_min_diameter_float,
                         std::bit_cast<i32>(position_y_export_sink.GetPointSize().value()))));
      } else {
        point_radius_y = point_constant_radius_y;
      }
      vertex_y += point_radius_y;
    }

    max_y = std::max(max_y, vertex_y);

    if (may_be_rectangle && position_y_export_sink.GetPositionX().has_value()) {
      corners[corner_count][0] = position_y_export_sink.GetPositionX().value();
      corners[corner_count++][1] = vertex_y;
      is_depth_zero &= position_y_export_sink.GetPositionZ() == 0.0f;
      if (corner_count == 1) {
        last_interpolators_ = position_y_export_sink.GetInterpolators();
      }
      is_flat &= last_interpolators_ == position_y_export_sink.GetInterpolators();
    }
  }
  for (u32 index : executed_indices_) {
    executed_index_bits_[index >> 6] = 0;
  }
  executed_indices_.clear();
  shader_interpreter_.SetExportSink(nullptr);
  REX_PERF_ADD("extent_estimator_vs_indices", index_count);
  REX_PERF_ADD("extent_estimator_vs_executions", executed_vertex_count);

  if (corner_count == 3) {
    Rectangle rectangle;
    rectangle.is_depth_zero = is_depth_zero;
    rectangle.is_flat = is_flat;
    rectangle.left = std::min({corners[0][0], corners[1][0], corners[2][0]});
    rectangle.right = std::max({corners[0][0], corners[1][0], corners[2][0]});
    rectangle.top = std::min({corners[0][1], corners[1][1], corners[2][1]});
    rectangle.bottom = std::max({corners[0][1], corners[1][1], corners[2][1]});
    u32 corners_used = 0;
    for (const auto& corner : corners) {
      if ((corner[0] == rectangle.left || corner[0] == rectangle.right) &&
          (corner[1] == rectangle.top || corner[1] == rectangle.bottom)) {
        corners_used |= 1u << (u32{corner[0] == rectangle.right} * 2 +
                               u32{corner[1] == rectangle.bottom});
      }
    }
    if (rectangle.left < rectangle.right && rectangle.top < rectangle.bottom &&
        std::popcount(corners_used) == 3) {
      const auto [offset_x, offset_y] = GetPixelOffset();
      rectangle.left += offset_x;
      rectangle.right += offset_x;
      rectangle.top += offset_y;
      rectangle.bottom += offset_y;
      last_rectangle_ = rectangle;
    }
  }

  i32 max_y_24p8 = gpu::FloatToD3D11Fixed16p8(max_y);
  if (regs.Get<xenos::reg::PA_SU_VTX_CNTL>().pix_center == xenos::PixelCenter::kD3DZero) {
    max_y_24p8 += 128;
  }
  if (pa_su_sc_mode_cntl.vtx_window_offset_enable) {
    max_y_24p8 += regs.Get<xenos::reg::PA_SC_WINDOW_OFFSET>().window_y_offset * 256;
  }
  // Top left rule, so the 0.5 sample is exclusive without MSAA and the 1.0 sample with MSAA.
  auto rb_surface_info = regs.Get<xenos::reg::RB_SURFACE_INFO>();
  return (static_cast<u32>(std::max(static_cast<i32>(0), max_y_24p8)) +
          ((rb_surface_info.msaa_samples == xenos::MSAASamples::k1X) ? 127 : 255)) >>
         8;
}

std::array<f32, 2> DrawExtentEstimator::GetPixelOffset() const {
  std::array<f32, 2> offset = {};
  if (settings_.half_pixel_offset.Get() &&
      register_file_.Get<xenos::reg::PA_SU_VTX_CNTL>().pix_center == xenos::PixelCenter::kD3DZero) {
    offset = {0.5f, 0.5f};
  }
  if (register_file_.Get<xenos::reg::PA_SU_SC_MODE_CNTL>().vtx_window_offset_enable) {
    const auto window_offset = register_file_.Get<xenos::reg::PA_SC_WINDOW_OFFSET>();
    offset[0] += static_cast<f32>(window_offset.window_x_offset);
    offset[1] += static_cast<f32>(window_offset.window_y_offset);
  }
  return offset;
}

void DrawExtentEstimator::FindFullViewportTriangle(const Shader& vertex_shader) {
  const xenos::RegisterFile& regs = register_file_;
  const auto vgt_draw_initiator = regs.Get<xenos::reg::VGT_DRAW_INITIATOR>();
  const auto pa_cl_vte_cntl = regs.Get<xenos::reg::PA_CL_VTE_CNTL>();
  if (vgt_draw_initiator.prim_type != xenos::PrimitiveType::kTriangleList ||
      vgt_draw_initiator.num_indices != 3 || pa_cl_vte_cntl.vtx_xy_fmt ||
      pa_cl_vte_cntl.vtx_z_fmt || !pa_cl_vte_cntl.vport_x_scale_ena ||
      !pa_cl_vte_cntl.vport_x_offset_ena || !pa_cl_vte_cntl.vport_y_scale_ena ||
      !pa_cl_vte_cntl.vport_y_offset_ena || regs.Get<xenos::reg::PA_CL_CLIP_CNTL>().ucp_ena) {
    return;
  }
  EstimateVertexMaxY(vertex_shader);
  if (triangle_vertex_count_ != 3) {
    return;
  }
  bool is_depth_zero = !pa_cl_vte_cntl.vport_z_offset_ena ||
                       regs.Get<f32>(xenos::Register::PA_CL_VPORT_ZOFFSET) == 0.0f;
  for (const auto& vertex : triangle_) {
    // Not clipped by the near and far planes.
    if (vertex[3] != 1.0f || !(vertex[2] >= 0.0f && vertex[2] <= 1.0f)) {
      return;
    }
    is_depth_zero &= vertex[2] == 0.0f;
  }
  // The corners of the viewport must be on the same side of all edges, or on them.
  bool is_covered[2] = {true, true};
  for (u32 i = 0; i < 3; ++i) {
    const auto& start = triangle_[i];
    const auto& end = triangle_[(i + 1) % 3];
    const auto& opposite = triangle_[(i + 2) % 3];
    const auto get_side = [&](f32 x, f32 y) {
      return (end[0] - start[0]) * (y - start[1]) - (end[1] - start[1]) * (x - start[0]);
    };
    for (u32 side = 0; side < 2; ++side) {
      const f32 sign = side ? -1.0f : 1.0f;
      is_covered[side] &= sign * get_side(opposite[0], opposite[1]) > 0.0f;
      for (u32 corner = 0; corner < 4; ++corner) {
        is_covered[side] &=
            sign * get_side(corner & 1 ? 1.0f : -1.0f, corner & 2 ? 1.0f : -1.0f) >= 0.0f;
      }
    }
  }
  if (!is_covered[0] && !is_covered[1]) {
    return;
  }
  const auto [offset_x, offset_y] = GetPixelOffset();
  const f32 center_x = regs.Get<f32>(xenos::Register::PA_CL_VPORT_XOFFSET) + offset_x;
  const f32 center_y = regs.Get<f32>(xenos::Register::PA_CL_VPORT_YOFFSET) + offset_y;
  const f32 extent_x = std::abs(regs.Get<f32>(xenos::Register::PA_CL_VPORT_XSCALE));
  const f32 extent_y = std::abs(regs.Get<f32>(xenos::Register::PA_CL_VPORT_YSCALE));
  last_rectangle_ = Rectangle{.left = center_x - extent_x,
                              .top = center_y - extent_y,
                              .right = center_x + extent_x,
                              .bottom = center_y + extent_y,
                              .is_depth_zero = is_depth_zero,
                              .is_flat = false};
}

u32 DrawExtentEstimator::EstimateMaxY(bool try_to_estimate_vertex_max_y,
                                      const Shader& vertex_shader) {
  REX_PROFILE_SCOPE("gpu");

  last_rectangle_.reset();

  const xenos::RegisterFile& regs = register_file_;

  auto pa_sc_window_offset = regs.Get<xenos::reg::PA_SC_WINDOW_OFFSET>();
  i32 window_y_offset = pa_sc_window_offset.window_y_offset;

  auto pa_sc_window_scissor_br = regs.Get<xenos::reg::PA_SC_WINDOW_SCISSOR_BR>();
  i32 scissor_bottom = static_cast<i32>(pa_sc_window_scissor_br.br_y);
  bool scissor_window_offset =
      !regs.Get<xenos::reg::PA_SC_WINDOW_SCISSOR_TL>().window_offset_disable;
  if (scissor_window_offset) {
    scissor_bottom += window_y_offset;
  }
  auto pa_sc_screen_scissor_br = regs.Get<xenos::reg::PA_SC_SCREEN_SCISSOR_BR>();
  scissor_bottom = std::min(scissor_bottom, static_cast<i32>(pa_sc_screen_scissor_br.br_y));
  u32 max_y = static_cast<u32>(std::max(scissor_bottom, static_cast<i32>(0)));

  if (regs.Get<xenos::reg::PA_CL_CLIP_CNTL>().clip_disable) {
    if (try_to_estimate_vertex_max_y && settings_.execute_unclipped_draw_vs_on_cpu.Get()) {
      bool estimate_vertex_max_y;
      if (settings_.execute_unclipped_draw_vs_on_cpu_with_scissor.Get()) {
        estimate_vertex_max_y = true;
      } else {
        estimate_vertex_max_y = false;
        if (scissor_bottom >= static_cast<i32>(xenos::kTexture2DCubeMaxWidthHeight)) {
          i32 scissor_right = static_cast<i32>(pa_sc_window_scissor_br.br_x);
          if (scissor_window_offset) {
            scissor_right += pa_sc_window_offset.window_x_offset;
          }
          scissor_right = std::min(scissor_right, static_cast<i32>(pa_sc_screen_scissor_br.br_x));
          if (scissor_right >= static_cast<i32>(xenos::kTexture2DCubeMaxWidthHeight)) {
            estimate_vertex_max_y = true;
          }
        }
      }
      if (estimate_vertex_max_y) {
        max_y = std::min(max_y, EstimateVertexMaxY(vertex_shader));
      }
    }
  } else {
    if (try_to_estimate_vertex_max_y && settings_.skip_overwritten_transfers.Get()) {
      FindFullViewportTriangle(vertex_shader);
    }
    auto pa_cl_vte_cntl = regs.Get<xenos::reg::PA_CL_VTE_CNTL>();
    f32 viewport_bottom = 0.0f;
    if (regs.Get<xenos::reg::PA_SU_SC_MODE_CNTL>().vtx_window_offset_enable) {
      viewport_bottom += static_cast<f32>(window_y_offset);
    }
    if (regs.Get<xenos::reg::PA_SU_VTX_CNTL>().pix_center == xenos::PixelCenter::kD3DZero) {
      viewport_bottom += 0.5f;
    }
    if (pa_cl_vte_cntl.vport_y_offset_ena) {
      viewport_bottom += regs.Get<f32>(xenos::Register::PA_CL_VPORT_YOFFSET);
    }
    viewport_bottom += pa_cl_vte_cntl.vport_y_scale_ena
                           ? std::abs(regs.Get<f32>(xenos::Register::PA_CL_VPORT_YSCALE))
                           : 1.0f;
    max_y = static_cast<u32>(std::min(static_cast<f32>(max_y), std::max(0.0f, viewport_bottom)));
  }

  return max_y;
}

}  // namespace rex::gpu
