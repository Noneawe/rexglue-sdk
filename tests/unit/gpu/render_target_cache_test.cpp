/**
 * @file        tests/unit/gpu/render_target_cache_test.cpp
 * @brief       Host render target creation, memory accounting and reuse across EDRAM bases.
 *
 * @copyright   Copyright (c) 2026 Rien Gupta <rgupta9@scu.edu>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "rex_test.h"

#include <algorithm>
#include <array>
#include <bit>
#include <memory>
#include <utility>
#include <vector>

#include <rex/settings_registry.h>
#include <rex/string/text.h>
#include <rex/xenos/fetch.h>
#include <rex/xenos/format.h>
#include <rex/xenos/register.h>
#include <rex/xenos/state.h>
#include <rex/xenos/ucode.h>

#include "gpu/xenos/pipeline/render_target/cache.h"
#include "gpu/xenos/pipeline/shader/shader.h"
#include "gpu/xenos/xenos_settings.h"
#include "fake_title_context.h"
#include "test_memory.h"
#include "ucode_corpus.h"

namespace {

using rex::u32;
using rex::u64;
using rex::xenos::ColorRenderTargetFormat;
using rex::xenos::RegisterFile;
namespace reg = rex::xenos::reg;

class AnalyzedShader final : public rex::gpu::Shader {
 public:
  using Shader::Shader;

 protected:
  std::unique_ptr<Translation> CreateTranslationInstance(u64 modification) override {
    return std::make_unique<Translation>(*this, modification);
  }
};

struct XenosOwner : rex::gpu::XenosSettings {
  XenosOwner() { REQUIRE(REX_SETTINGS().Register(*this)); }
  ~XenosOwner() { REX_SETTINGS().Unregister(*this); }
};

template <typename T>
void Write(RegisterFile& regs, const T& value) {
  regs[T::kRegisterIndex] = value.value;
}

/** Sets color render target index to a base and format. */
void SetColor(RegisterFile& regs, u32 index, u32 base_tiles, ColorRenderTargetFormat format) {
  reg::RB_COLOR_INFO color_info{};
  color_info.color_base = base_tiles;
  color_info.color_format = format;
  regs[reg::RB_COLOR_INFO::kRTRegisterIndices[index]] = color_info.value;
}

constexpr std::array<u32, 6> kUcode{0, 0, 0, 0, 0, 0};
constexpr u64 kRenderTargetBytes = 4096;

/** Base render target cache with device-free render targets that only count themselves. */
class TestRenderTargetCache final : public rex::gpu::RenderTargetCache {
 public:
  TestRenderTargetCache(const RegisterFile& regs, const rex::gpu::XenosSettings& settings,
                        rex::IPhysicalMemory& memory)
      : RenderTargetCache(regs, settings, memory, 1, 1) {
    InitializeCommon();
  }
  ~TestRenderTargetCache() override { ShutdownCommon(); }

  using RenderTargetCache::GetLastUpdateAccumulatedRenderTargets;
  using RenderTargetCache::GetDrawClear;
  using RenderTargetCache::GetLastUpdateTransfers;
  using RenderTargetCache::GetRenderTargetsHostMemoryUsage;
  using RenderTargetCache::DrawClear;
  using RenderTargetCache::IsDepthZeroTransfer;
  using RenderTargetCache::MergeDrawClear;
  using RenderTargetCache::RenderTarget;
  using RenderTargetCache::StartDrawClear;

  Path GetPath() const override { return Path::kHostRenderTargets; }

  u32 created = 0;
  u32 live = 0;
  /** When false, the frame is left to the base class, which does not track it. */
  bool track_frames = true;
  bool float_depth_differs = false;
  u64 frame = 1;
  /** Old and new EDRAM base of each reused render target. */
  std::vector<std::pair<u32, u32>> reused;

 protected:
  bool IsGammaFormatHostStorageSeparate() const override { return false; }
  u32 GetMaxRenderTargetWidth() const override { return 16384; }
  u32 GetMaxRenderTargetHeight() const override { return 16384; }
  std::unique_ptr<RenderTarget> CreateRenderTarget(RenderTargetKey key) override {
    auto render_target = std::make_unique<TestRenderTarget>(key, live);
    render_target->SetHostMemoryUsage(kRenderTargetBytes);
    ++created;
    return render_target;
  }
  bool IsHostDepthEncodingDifferent(rex::xenos::DepthRenderTargetFormat format) const override {
    return float_depth_differs && format == rex::xenos::DepthRenderTargetFormat::kD24FS8;
  }
  u64 GetRenderTargetUseFrame() const override {
    return track_frames ? frame : RenderTargetCache::GetRenderTargetUseFrame();
  }
  void RenderTargetReused(RenderTarget& render_target, RenderTargetKey old_key) override {
    reused.emplace_back(u32{old_key.base_tiles}, u32{render_target.GetKey().base_tiles});
  }

 private:
  class TestRenderTarget final : public RenderTarget {
   public:
    TestRenderTarget(RenderTargetKey key, u32& live) : RenderTarget(key), live_(live) { ++live_; }
    ~TestRenderTarget() override { --live_; }

   private:
    u32& live_;
  };
};

/** Owns the registers, settings and memory a TestRenderTargetCache reads. */
struct CacheFixture {
  XenosOwner settings;
  rex::test::FakeTitleContext memory{rex::test::GetTestMemory()};
  std::unique_ptr<RegisterFile> regs = std::make_unique<RegisterFile>();
  AnalyzedShader shader{rex::xenos::ShaderType::kVertex, 1, kUcode.data(), kUcode.size()};
  TestRenderTargetCache cache{*regs, settings, memory};

  /**
   * Draws to the color render targets in color_mask with a 1280 pixel pitch, 16 tiles. Clipping
   * is disabled so the extent of the draw is the scissor, height pixels tall.
   */
  bool Draw(u32 height, u32 color_mask, u32 scissor_width = 1280,
            reg::RB_DEPTHCONTROL depth_control = {}, const rex::gpu::Shader* draw_shader = nullptr,
            bool may_discard_pixels = true, u32 pitch = 1280) {
    reg::RB_SURFACE_INFO surface{};
    surface.surface_pitch = pitch;
    Write(*regs, surface);
    reg::PA_SC_WINDOW_SCISSOR_TL window_tl{};
    window_tl.window_offset_disable = 1;
    Write(*regs, window_tl);
    reg::PA_SC_WINDOW_SCISSOR_BR window_br{};
    window_br.br_x = scissor_width;
    window_br.br_y = height;
    Write(*regs, window_br);
    reg::PA_SC_SCREEN_SCISSOR_BR screen_br{};
    screen_br.br_x = 8192;
    screen_br.br_y = 8192;
    Write(*regs, screen_br);
    reg::PA_CL_CLIP_CNTL clip{};
    clip.clip_disable = 1;
    Write(*regs, clip);
    return cache.Update(true, depth_control, color_mask, draw_shader ? *draw_shader : shader,
                        may_discard_pixels);
  }

  /** Draws one color render target at a base and returns it. */
  TestRenderTargetCache::RenderTarget* DrawColor(u32 base_tiles, ColorRenderTargetFormat format,
                                                 u32 height) {
    SetColor(*regs, 0, base_tiles, format);
    REQUIRE(Draw(height, 0xF));
    return cache.GetLastUpdateAccumulatedRenderTargets()[1];
  }

  /** Draws a 2_10_10_10 render target over all of EDRAM, so no other one owns tiles. */
  void DrawCovering() { REQUIRE(DrawColor(0, ColorRenderTargetFormat::k_2_10_10_10, 2048)); }

  /** Moves an 8888 surface 16 tiles further each frame for 32 frames, covering EDRAM after it. */
  void MoveSurfaceEachFrame() {
    for (u32 f = 0; f < 32; ++f) {
      cache.frame = f + 1;
      REQUIRE(DrawColor(16 * (f + 1), ColorRenderTargetFormat::k_8_8_8_8, 720));
      DrawCovering();
    }
  }
};

}  // namespace

REX_TEST_CASE("The render target memory follows creation and ClearCache", "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;

  // At 16 tiles a row, 720 rows take 720 tiles, and 2048 rows take all of EDRAM.
  REQUIRE(fixture.DrawColor(0, ColorRenderTargetFormat::k_8_8_8_8, 720) != nullptr);
  REQUIRE(fixture.DrawColor(720, ColorRenderTargetFormat::k_8_8_8_8, 720) != nullptr);
  REQUIRE(fixture.DrawColor(0, ColorRenderTargetFormat::k_2_10_10_10, 2048) != nullptr);
  CHECK(cache.created == 3);
  CHECK(cache.live == 3);
  CHECK(cache.GetRenderTargetsHostMemoryUsage() == 3 * kRenderTargetBytes);

  // Only the last render target owns EDRAM tiles.
  cache.ClearCache();
  CHECK(cache.live == 1);
  CHECK(cache.GetRenderTargetsHostMemoryUsage() == kRenderTargetBytes);
}

REX_TEST_CASE("A surface moved to a new EDRAM base each frame reuses an idle render target",
              "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  fixture.MoveSurfaceEachFrame();
  // Four 8888 render targets cover the frames in which one is too recent to reuse.
  CHECK(cache.created == 5);
  CHECK(cache.live == 5);
  CHECK(cache.reused.size() == 28);
  CHECK(cache.GetRenderTargetsHostMemoryUsage() == 5 * kRenderTargetBytes);
  cache.ClearCache();
  CHECK(cache.live == 1);
}

REX_TEST_CASE("A render target that owns EDRAM tiles is not reused", "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  cache.frame = 1;
  TestRenderTargetCache::RenderTarget* owner =
      fixture.DrawColor(0, ColorRenderTargetFormat::k_8_8_8_8, 720);
  REQUIRE(owner != nullptr);
  // Replaces the last bound render targets, so only the ownership of tiles 0-719 keeps it.
  cache.frame = 6;
  REQUIRE(fixture.DrawColor(1900, ColorRenderTargetFormat::k_2_10_10_10, 16) != nullptr);
  cache.frame = 11;
  REQUIRE(fixture.DrawColor(1024, ColorRenderTargetFormat::k_8_8_8_8, 720) != owner);
  CHECK(cache.created == 3);
  CHECK(cache.reused.empty());
  cache.frame = 12;
  CHECK(fixture.DrawColor(0, ColorRenderTargetFormat::k_8_8_8_8, 720) == owner);
}

REX_TEST_CASE("Surfaces alternating between two bases keep a render target each",
              "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  std::array<TestRenderTargetCache::RenderTarget*, 2> render_targets{};
  constexpr std::array<u32, 2> kBases{16, 1024};
  for (u32 f = 0; f < 16; ++f) {
    cache.frame = f + 1;
    TestRenderTargetCache::RenderTarget* render_target =
        fixture.DrawColor(kBases[f & 1], ColorRenderTargetFormat::k_8_8_8_8, 720);
    REQUIRE(render_target != nullptr);
    if (f < 2) {
      render_targets[f] = render_target;
    } else {
      CHECK(render_target == render_targets[f & 1]);
    }
    fixture.DrawCovering();
  }
  CHECK(render_targets[0] != render_targets[1]);
  CHECK(cache.created == 3);
  CHECK(cache.reused.empty());
}

REX_TEST_CASE("One draw never gets the same reused target twice", "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  for (u32 f = 0; f < 8; ++f) {
    cache.frame = f + 1;
    u32 base = 16 * (f + 1);
    SetColor(*fixture.regs, 0, base, ColorRenderTargetFormat::k_8_8_8_8);
    SetColor(*fixture.regs, 1, base + 720, ColorRenderTargetFormat::k_8_8_8_8);
    REQUIRE(fixture.Draw(720, 0xFF));
    TestRenderTargetCache::RenderTarget* const* bound =
        cache.GetLastUpdateAccumulatedRenderTargets();
    REQUIRE(bound[1] != nullptr);
    REQUIRE(bound[2] != nullptr);
    CHECK(bound[1] != bound[2]);
    CHECK(bound[1]->GetKey().base_tiles == base);
    CHECK(bound[2]->GetKey().base_tiles == base + 720);
    fixture.DrawCovering();
  }
  // Frames 1 to 4 create two render targets each, frames 5 to 8 reuse two each.
  CHECK(cache.created == 9);
  CHECK(cache.reused.size() == 8);
}

REX_TEST_CASE("Without frame tracking no render target is reused", "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  cache.track_frames = false;
  fixture.MoveSurfaceEachFrame();
  CHECK(cache.created == 33);
  CHECK(cache.reused.empty());
}

REX_TEST_CASE("A reused render target takes the key of the new EDRAM base",
              "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  cache.frame = 1;
  TestRenderTargetCache::RenderTarget* first =
      fixture.DrawColor(16, ColorRenderTargetFormat::k_8_8_8_8, 720);
  REQUIRE(first != nullptr);
  fixture.DrawCovering();
  cache.frame = 5;
  CHECK(fixture.DrawColor(32, ColorRenderTargetFormat::k_8_8_8_8, 720) == first);
  CHECK(first->GetKey().base_tiles == 32);
  REQUIRE(cache.reused.size() == 1);
  CHECK(cache.reused[0] == std::pair<u32, u32>(16, 32));
  fixture.DrawCovering();
  cache.frame = 6;
  TestRenderTargetCache::RenderTarget* second =
      fixture.DrawColor(16, ColorRenderTargetFormat::k_8_8_8_8, 720);
  REQUIRE(second != nullptr);
  CHECK(second != first);
  CHECK(second->GetKey().base_tiles == 16);
  CHECK(cache.created == 3);
}

REX_TEST_CASE("A render target hit every frame is not reused", "[gpu][render_target]") {
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  TestRenderTargetCache::RenderTarget* fixed = nullptr;
  for (u32 f = 0; f < 10; ++f) {
    cache.frame = f + 1;
    // Covering leaves the fixed target unbound and owning no tiles when the moved one misses.
    TestRenderTargetCache::RenderTarget* render_target =
        fixture.DrawColor(16, ColorRenderTargetFormat::k_8_8_8_8, 720);
    REQUIRE(render_target != nullptr);
    if (!f) {
      fixed = render_target;
    } else {
      CHECK(render_target == fixed);
    }
    fixture.DrawCovering();
    REQUIRE(fixture.DrawColor(736 + 16 * f, ColorRenderTargetFormat::k_8_8_8_8, 720) != nullptr);
    fixture.DrawCovering();
  }
  CHECK(fixed->GetKey().base_tiles == 16);
  CHECK(!cache.reused.empty());
  for (const std::pair<u32, u32>& reused : cache.reused) {
    CHECK(reused.first != 16);
  }
}

REX_TEST_CASE("The render target idle the longest is reused first", "[gpu][render_target]") {
  // Both creation orders, each with and without a later hit on the first, so neither the order of
  // the map nor the order of creation decides.
  constexpr std::array<std::array<u32, 2>, 2> kBases{{{16, 32}, {32, 16}}};
  for (const std::array<u32, 2>& bases : kBases) {
    for (bool hit_first : {false, true}) {
      CAPTURE(bases[0], hit_first);
      CacheFixture fixture;
      TestRenderTargetCache& cache = fixture.cache;
      for (u32 f = 0; f < (hit_first ? 3u : 2u); ++f) {
        cache.frame = f + 1;
        REQUIRE(fixture.DrawColor(bases[f & 1], ColorRenderTargetFormat::k_8_8_8_8, 720) !=
                nullptr);
        fixture.DrawCovering();
      }
      // Both are idle at frame 8.
      cache.frame = 8;
      REQUIRE(fixture.DrawColor(48, ColorRenderTargetFormat::k_8_8_8_8, 720) != nullptr);
      REQUIRE(cache.reused.size() == 1);
      CHECK(cache.reused[0] == std::pair<u32, u32>(bases[hit_first ? 1 : 0], 48));
      CHECK(cache.created == 3);
    }
  }
}

REX_TEST_CASE("A rectangle that overwrites the render targets needs no transfers",
              "[gpu][render_target]") {
  namespace detail = rex::test::ucode_corpus_detail;
  CacheFixture fixture;
  fixture.cache.float_depth_differs = true;
  RegisterFile& regs = *fixture.regs;
  const std::vector<u32> ucode = detail::AssembleExecs(
      {detail::VertexFetchPosition(1, 0),
       detail::Export(std::to_underlying(rex::xenos::ucode::ExportRegister::kVSPosition), 1)});
  AnalyzedShader shader(rex::xenos::ShaderType::kVertex, 2, ucode.data(), ucode.size(),
                        std::endian::native);
  rex::string::StringBuffer disasm;
  shader.AnalyzeUcode(disasm, {});

  constexpr u32 kVertexBase = 0x200000;
  rex::xenos::VertexFetch fetch{};
  fetch.type = rex::xenos::FetchConstantType::kVertex;
  fetch.address = kVertexBase >> 2;
  fetch.size = 12;
  const auto fetch_base = std::to_underlying(rex::xenos::Register::SHADER_CONSTANT_FETCH_00_0);
  regs[fetch_base + 95 * 2] = fetch.dword_0;
  regs[fetch_base + 95 * 2 + 1] = fetch.dword_1;
  reg::VGT_DRAW_INITIATOR initiator{};
  initiator.prim_type = rex::xenos::PrimitiveType::kRectangleList;
  initiator.source_select = rex::xenos::SourceSelect::kAutoIndex;
  initiator.num_indices = 3;
  Write(regs, initiator);
  reg::VGT_MAX_VTX_INDX max_index{};
  max_index.max_indx = 0xFFFFFF;
  Write(regs, max_index);
  reg::PA_CL_VTE_CNTL vte{};
  vte.vtx_xy_fmt = 1;
  Write(regs, vte);
  reg::PA_SU_VTX_CNTL vtx{};
  vtx.pix_center = rex::xenos::PixelCenter::kOGLHalf;
  Write(regs, vtx);
  reg::RB_DEPTH_INFO depth_info{};
  depth_info.depth_base = 720;
  Write(regs, depth_info);
  reg::RB_STENCILREFMASK stencil_mask{};
  stencil_mask.stencilwritemask = 0xFF;
  Write(regs, stencil_mask);

  struct Options {
    rex::f32 width = 1280.0f;
    rex::f32 skew = 0.0f;
    bool blend = false;
    bool discard = false;
    bool stencil = true;
    bool depth_test = false;
  };
  bool host_depth_kept = false;
  // Draws color and depth in alternating formats, so each draw takes the tiles of the previous one.
  bool alternate = false;
  const auto draw = [&](Options options) {
    alternate = !alternate;
    auto* vertices = rex::test::GetTestMemory().TranslatePhysical<rex::f32*>(kVertexBase);
    const std::array<rex::f32, 12> positions{0.0f, 0.0f,   0.0f, 1.0f, options.width, options.skew,
                                             0.0f, 1.0f,   0.0f, 720.0f, 0.0f, 1.0f};
    std::ranges::copy(positions, vertices);
    SetColor(regs, 0, 0,
             alternate ? ColorRenderTargetFormat::k_8_8_8_8 : ColorRenderTargetFormat::k_16_16);
    depth_info.depth_format = alternate ? rex::xenos::DepthRenderTargetFormat::kD24S8
                                        : rex::xenos::DepthRenderTargetFormat::kD24FS8;
    Write(regs, depth_info);
    reg::RB_BLENDCONTROL blend{};
    blend.color_srcblend = blend.alpha_srcblend = rex::xenos::BlendFactor::kOne;
    blend.color_destblend = blend.alpha_destblend =
        options.blend ? rex::xenos::BlendFactor::kOne : rex::xenos::BlendFactor::kZero;
    Write(regs, blend);
    reg::RB_DEPTHCONTROL depth{};
    depth.z_enable = depth.z_write_enable = 1;
    depth.zfunc = depth.stencilfunc = rex::xenos::CompareFunction::kAlways;
    if (options.depth_test) {
      depth.zfunc = rex::xenos::CompareFunction::kGreater;
    }
    depth.stencil_enable = options.stencil;
    depth.stencilzpass = rex::xenos::StencilOp::kReplace;
    REQUIRE(fixture.Draw(8192, 0xF, 8192, depth, &shader, options.discard));
    const auto* transfers = fixture.cache.GetLastUpdateTransfers();
    host_depth_kept = std::ranges::any_of(
        transfers[0], [](const auto& transfer) { return transfer.host_depth_source != nullptr; });
    return std::make_pair(!transfers[0].empty(), !transfers[1].empty());
  };
  using Transferred = std::pair<bool, bool>;  // Depth, color.
  draw({});
  CHECK(draw({}) == Transferred{false, false});
  CHECK(draw({.blend = true}) == Transferred{false, true});
  CHECK(draw({.stencil = false}) == Transferred{true, false});
  // Even though float depth has a different host encoding, which only the draw below needs.
  CHECK_FALSE(host_depth_kept);
  CHECK(draw({.depth_test = true}) == Transferred{true, true});
  CHECK(draw({.discard = true}) == Transferred{true, true});
  CHECK(host_depth_kept);
  CHECK(draw({.width = 1279.0f}) == Transferred{true, true});
  CHECK(draw({.skew = 1.0f}) == Transferred{true, true});
  CHECK(draw({}) == Transferred{false, false});

  // The depth of the last draw is known to be 0, so using it with another pitch needs no copy.
  const auto is_depth_transfer_zero = [&](u32 pitch) {
    reg::RB_DEPTHCONTROL depth{};
    depth.z_enable = depth.z_write_enable = 1;
    depth.zfunc = rex::xenos::CompareFunction::kGreater;
    REQUIRE(fixture.Draw(720, 0, 1280, depth, nullptr, true, pitch));
    const auto& transfers = fixture.cache.GetLastUpdateTransfers()[0];
    REQUIRE(transfers.size() == 1);
    return TestRenderTargetCache::IsDepthZeroTransfer(
        transfers[0], fixture.cache.GetLastUpdateAccumulatedRenderTargets()[0]->GetKey());
  };
  CHECK(is_depth_transfer_zero(640));
  // Unlike the depth of that draw.
  CHECK_FALSE(is_depth_transfer_zero(1280));
}

REX_TEST_CASE("A rectangle of a constant value clears the surface as it is drawn",
              "[gpu][render_target]") {
  namespace detail = rex::test::ucode_corpus_detail;
  using rex::xenos::ucode::ExportRegister;
  CacheFixture fixture;
  TestRenderTargetCache& cache = fixture.cache;
  RegisterFile& regs = *fixture.regs;
  rex::string::StringBuffer disasm;
  constexpr auto kPosition = std::to_underlying(ExportRegister::kVSPosition);
  constexpr auto kInterpolator = std::to_underlying(ExportRegister::kVSInterpolator0);
  // Passes c0, the same for all vertices, or the position to the pixel shader.
  const std::vector<u32> flat_ucode = detail::AssembleExecs(
      {detail::VertexFetchPosition(1, 0), detail::Export(kPosition, 1),
       detail::Alu(rex::xenos::ucode::AluVectorOpcode::kMax, kInterpolator, true, 0b1111,
                   {0, false}, {0, false}, {0, true})});
  const std::vector<u32> varying_ucode =
      detail::AssembleExecs({detail::VertexFetchPosition(1, 0), detail::Export(kPosition, 1),
                             detail::Export(kInterpolator, 1)});
  const std::vector<u32> pixel_ucode = rex::test::BuildTrivialPixelUcode();
  const std::vector<u32> texture_ucode = rex::test::BuildPixelUcode(1, 0);
  AnalyzedShader flat(rex::xenos::ShaderType::kVertex, 1, flat_ucode.data(), flat_ucode.size(),
                      std::endian::native);
  AnalyzedShader varying(rex::xenos::ShaderType::kVertex, 2, varying_ucode.data(),
                         varying_ucode.size(), std::endian::native);
  AnalyzedShader pixel(rex::xenos::ShaderType::kPixel, 3, pixel_ucode.data(), pixel_ucode.size(),
                       std::endian::native);
  AnalyzedShader texture(rex::xenos::ShaderType::kPixel, 4, texture_ucode.data(),
                         texture_ucode.size(), std::endian::native);
  for (AnalyzedShader* shader : {&flat, &varying, &pixel, &texture}) {
    shader->AnalyzeUcode(disasm, {});
  }
  reg::SQ_VS_CONST constants{};
  constants.size = 255;
  regs[std::to_underlying(rex::xenos::Register::SQ_VS_CONST)] = constants.value;
  const std::array<rex::f32, 4> color{1.0f, 0.0f, 0.5f, 2.0f};
  std::ranges::transform(
      color, &regs[std::to_underlying(rex::xenos::Register::SHADER_CONSTANT_000_X)],
      [](rex::f32 value) { return std::bit_cast<u32>(value); });

  constexpr u32 kVertexBase = 0x200000;
  rex::xenos::VertexFetch fetch{};
  fetch.type = rex::xenos::FetchConstantType::kVertex;
  fetch.address = kVertexBase >> 2;
  fetch.size = 12;
  const auto fetch_base = std::to_underlying(rex::xenos::Register::SHADER_CONSTANT_FETCH_00_0);
  regs[fetch_base + 95 * 2] = fetch.dword_0;
  regs[fetch_base + 95 * 2 + 1] = fetch.dword_1;
  reg::VGT_MAX_VTX_INDX max_index{};
  max_index.max_indx = 0xFFFFFF;
  Write(regs, max_index);
  reg::PA_CL_VTE_CNTL vte{};
  vte.vtx_xy_fmt = 1;
  Write(regs, vte);
  reg::PA_SU_VTX_CNTL vtx{};
  vtx.pix_center = rex::xenos::PixelCenter::kOGLHalf;
  Write(regs, vtx);
  reg::RB_DEPTH_INFO depth_info{};
  depth_info.depth_base = 720;
  Write(regs, depth_info);
  reg::RB_BLENDCONTROL blend{};
  blend.color_srcblend = blend.alpha_srcblend = rex::xenos::BlendFactor::kOne;
  Write(regs, blend);
  SetColor(regs, 0, 0, ColorRenderTargetFormat::k_8_8_8_8);

  // The surface is drawn with one sample per pixel.
  reg::RB_DEPTHCONTROL drawn_depth{};
  drawn_depth.z_enable = drawn_depth.z_write_enable = 1;
  drawn_depth.zfunc = rex::xenos::CompareFunction::kGreater;
  REQUIRE(fixture.Draw(720, 0xF, 1280, drawn_depth));
  auto* const depth_target = cache.GetLastUpdateAccumulatedRenderTargets()[0];
  auto* const color_target = cache.GetLastUpdateAccumulatedRenderTargets()[1];

  reg::VGT_DRAW_INITIATOR initiator{};
  initiator.prim_type = rex::xenos::PrimitiveType::kRectangleList;
  initiator.source_select = rex::xenos::SourceSelect::kAutoIndex;
  initiator.num_indices = 3;
  Write(regs, initiator);
  reg::PA_SC_WINDOW_SCISSOR_BR window_br{};
  window_br.br_x = window_br.br_y = 8192;
  Write(regs, window_br);

  struct Options {
    rex::f32 left = 0.0f;
    rex::f32 right = 640.0f;
    rex::f32 bottom = 360.0f;
    bool z_enable = true;
    u32 color_mask = 0xF;
    u32 stencil_write_mask = 0xFF;
    u32 stencil = 5;
    bool blend = false;
    u32 pitch = 640;
    rex::xenos::MSAASamples samples = rex::xenos::MSAASamples::k4X;
  };
  TestRenderTargetCache::DrawClear pending;
  TestRenderTargetCache::DrawClear clear;
  const auto is_clear = [&](Options options, const rex::gpu::Shader& vertex_shader,
                            const rex::gpu::Shader* pixel_shader) {
    auto* vertices = rex::test::GetTestMemory().TranslatePhysical<rex::f32*>(kVertexBase);
    const std::array<rex::f32, 12> positions{options.left,  0.0f,           0.0f, 1.0f,
                                             options.right, 0.0f,           0.0f, 1.0f,
                                             options.left,  options.bottom, 0.0f, 1.0f};
    std::ranges::copy(positions, vertices);
    reg::RB_SURFACE_INFO surface{};
    surface.surface_pitch = options.pitch;
    surface.msaa_samples = options.samples;
    Write(regs, surface);
    blend.color_destblend = blend.alpha_destblend =
        options.blend ? rex::xenos::BlendFactor::kOne : rex::xenos::BlendFactor::kZero;
    Write(regs, blend);
    reg::RB_STENCILREFMASK stencil_mask{};
    stencil_mask.stencilref = options.stencil;
    stencil_mask.stencilwritemask = options.stencil_write_mask;
    Write(regs, stencil_mask);
    reg::RB_DEPTHCONTROL depth{};
    depth.z_enable = depth.z_write_enable = options.z_enable;
    depth.zfunc = depth.stencilfunc = rex::xenos::CompareFunction::kAlways;
    depth.stencil_enable = 1;
    depth.stencilzpass = rex::xenos::StencilOp::kReplace;
    return cache.GetDrawClear(depth, options.color_mask, vertex_shader, pixel_shader, false,
                              pending, clear);
  };

  // A 4x MSAA rectangle clears the single sampled render targets, which needs no transfers.
  REQUIRE(is_clear({}, flat, &pixel));
  CHECK(clear.rectangle.x_pixels == 0);
  CHECK(clear.rectangle.y_pixels == 0);
  CHECK(clear.rectangle.width_pixels == 1280);
  CHECK(clear.rectangle.height_pixels == 720);
  CHECK(clear.clear_depth);
  CHECK(clear.values[0] == 5);
  CHECK(clear.values[1] == 0xFF8000FF);
  REQUIRE(cache.StartDrawClear(clear));
  CHECK(clear.render_targets[0] == depth_target);
  CHECK(clear.render_targets[1] == color_target);
  CHECK(clear.transfers[0].empty());
  CHECK(clear.transfers[1].empty());

  CHECK_FALSE(is_clear({}, varying, &pixel));
  CHECK_FALSE(is_clear({}, flat, &texture));
  CHECK_FALSE(is_clear({}, flat, nullptr));
  CHECK_FALSE(is_clear({.color_mask = 0x7}, flat, &pixel));
  CHECK_FALSE(is_clear({.blend = true}, flat, &pixel));
  CHECK_FALSE(is_clear({.stencil_write_mask = 0x7F}, flat, &pixel));
  CHECK_FALSE(is_clear({.right = 639.5f}, flat, &pixel));
  // The color is not needed without a color render target.
  CHECK(is_clear({.color_mask = 0}, varying, nullptr));
  CHECK(clear.keys[1].IsEmpty());
  // Clearing only the stencil keeps the depth, so the render target must have it already.
  REQUIRE(is_clear({.z_enable = false, .color_mask = 0}, flat, nullptr));
  CHECK_FALSE(clear.clear_depth);
  CHECK_FALSE(is_clear({.right = 480.0f, .z_enable = false, .color_mask = 0, .pitch = 520}, flat,
                       nullptr));

  // A 1024 pixel wide surface of 13 tiles, cleared as a 1x column and a 4x rectangle for the rest.
  constexpr auto k1x = rex::xenos::MSAASamples::k1X;
  const Options column{.left = 960.0f, .right = 1024.0f, .bottom = 512.0f, .pitch = 1040,
                       .samples = k1x};
  const Options rest{.right = 480.0f, .bottom = 256.0f, .pitch = 520};
  REQUIRE(is_clear(column, flat, &pixel));
  CHECK_FALSE(cache.MergeDrawClear(pending, clear));
  REQUIRE(cache.StartDrawClear(clear));
  CHECK_FALSE(clear.transfers[0].empty());
  CHECK_FALSE(clear.transfers[1].empty());
  pending = clear;
  Options other_stencil = rest;
  other_stencil.stencil = 6;
  REQUIRE(is_clear(other_stencil, flat, &pixel));
  CHECK_FALSE(cache.MergeDrawClear(pending, clear));
  Options gap = rest;
  gap.right = 472.0f;
  REQUIRE(is_clear(gap, flat, &pixel));
  CHECK_FALSE(cache.MergeDrawClear(pending, clear));
  REQUIRE(is_clear(rest, flat, &pixel));
  REQUIRE(cache.MergeDrawClear(pending, clear));
  CHECK(pending.rectangle.x_pixels == 0);
  CHECK(pending.rectangle.y_pixels == 0);
  CHECK(pending.rectangle.width_pixels == 1024);
  CHECK(pending.rectangle.height_pixels == 512);

  // The color surface ends where the depth begins: 720 of the 832 tiles of 1024 lines.
  Options tall = column;
  tall.bottom = 1024.0f;
  REQUIRE(is_clear(tall, flat, &pixel));
  CHECK(clear.lengths_tiles[0] == 832 - 12);
  CHECK(clear.lengths_tiles[1] == 720 - 12);
}
