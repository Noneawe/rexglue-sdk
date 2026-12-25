#include "gpu/xenos/pipeline/coarse_shading.h"

#include <catch2/catch_test_macros.hpp>

using rex::gpu::FindCoarseShadingRate;

TEST_CASE("Coarse shading rate list", "[gpu]") {
  constexpr std::string_view kList = "955AE0DFF83575B8:2x1,junk,1:2x2,2:4x4,3:1x2";
  auto rate = [&](rex::u64 hash) {
    const auto found = FindCoarseShadingRate(kList, hash);
    return found.width * 10 + found.height;
  };
  CHECK(rate(0x955AE0DFF83575B8) == 21);
  CHECK(rate(1) == 22);
  CHECK(rate(2) == 11);
  CHECK(rate(3) == 12);
  CHECK(rate(4) == 11);
  CHECK(FindCoarseShadingRate("", 0).width == 1);
}
