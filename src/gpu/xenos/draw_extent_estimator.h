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

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include "gpu/xenos/pipeline/shader/interpreter.h"
#include "gpu/xenos/pipeline/shader/shader.h"
#include "gpu/xenos/xenos_settings.h"
#include <rex/xenos/register.h>
#include <rex/memory.h>
#include <rex/guest.h>

namespace rex::gpu {

class DrawExtentEstimator {
 public:
  /** Pixel edges of a rectangle, relative to the render target origin. */
  struct Rectangle {
    f32 left;
    f32 top;
    f32 right;
    f32 bottom;
    /** Whether the depth is 0 at all vertices, before any polygon offset. */
    bool is_depth_zero;
    /** Whether all vertices export the same interpolators. */
    bool is_flat;
  };

  DrawExtentEstimator(const xenos::RegisterFile& register_file, const XenosSettings& settings,
                      IPhysicalMemory& memory)
      : register_file_(register_file),
        settings_(settings),
        physical_memory_(memory),
        shader_interpreter_(register_file, memory) {}

  /**
   * Returns the maximum Y in pixels covered by the vertices of the current draw. The bound is
   * exclusive, 0 without indices and 8192 when not estimable.
   *
   * @param vertex_shader Vertex shader with analyzed ucode.
   */
  u32 EstimateVertexMaxY(const Shader& vertex_shader);

  /**
   * Returns the maximum Y in pixels of the EDRAM extent involved in the draw.
   *
   * @param try_to_estimate_vertex_max_y True to allow processing vertices on the CPU.
   * @param vertex_shader Vertex shader with analyzed ucode.
   */
  u32 EstimateMaxY(bool try_to_estimate_vertex_max_y, const Shader& vertex_shader);

  /**
   * Returns the area of the draw in the last EstimateMaxY call, if it executed the vertices and
   * they are a single axis-aligned rectangle of a rectangle list, or a single triangle over the
   * whole viewport it is clipped to.
   */
  const std::optional<Rectangle>& GetLastRectangle() const { return last_rectangle_; }

  /**
   * Returns the first color output of the pixel shader for all of GetLastRectangle, if it does not
   * depend on the pixel.
   *
   * @param pixel_shader Pixel shader with analyzed ucode, which discards no pixels.
   */
  std::optional<std::array<f32, 4>> GetLastRectangleColor(const Shader& pixel_shader);

 private:
  /** As bits, so NaN is equal to itself. */
  using Interpolators = std::array<std::array<u32, 4>, xenos::kMaxInterpolators>;

  class PositionYExportSink : public ShaderInterpreter::ExportSink {
   public:
    void Export(xenos::ucode::ExportRegister export_register, const f32* value,
                u32 value_mask) override;

    void Reset() {
      position_x_.reset();
      position_y_.reset();
      position_z_.reset();
      position_w_.reset();
      point_size_.reset();
      vertex_kill_.reset();
      interpolators_ = {};
    }

    const std::optional<f32>& GetPositionX() const { return position_x_; }
    const std::optional<f32>& GetPositionY() const { return position_y_; }
    const std::optional<f32>& GetPositionZ() const { return position_z_; }
    const std::optional<f32>& GetPositionW() const { return position_w_; }
    const std::optional<f32>& GetPointSize() const { return point_size_; }
    const std::optional<u32>& GetVertexKill() const { return vertex_kill_; }
    const Interpolators& GetInterpolators() const { return interpolators_; }

   private:
    std::optional<f32> position_x_;
    std::optional<f32> position_y_;
    std::optional<f32> position_z_;
    std::optional<f32> position_w_;
    std::optional<f32> point_size_;
    std::optional<u32> vertex_kill_;
    Interpolators interpolators_ = {};
  };

  /** Returns the offset from the guest viewport to pixels, relative to the render target origin. */
  std::array<f32, 2> GetPixelOffset() const;

  /** Sets last_rectangle_ to the viewport if the draw is one triangle that covers it. */
  void FindFullViewportTriangle(const Shader& vertex_shader);

  const xenos::RegisterFile& register_file_;
  const XenosSettings& settings_;
  IPhysicalMemory& physical_memory_;

  ShaderInterpreter shader_interpreter_;

  std::optional<Rectangle> last_rectangle_;
  /** Clip space X, Y, Z and W of a single triangle. */
  std::array<std::array<f32, 4>, 3> triangle_ = {};
  u32 triangle_vertex_count_ = 0;
  /** Of all vertices of last_rectangle_ if it is flat. */
  Interpolators last_interpolators_ = {};

  /** One bit per 24-bit vertex index, allocated on first use. */
  std::vector<u64> executed_index_bits_;
  /** Indices with a set bit, to clear after the draw. */
  std::vector<u32> executed_indices_;
};

}  // namespace rex::gpu
