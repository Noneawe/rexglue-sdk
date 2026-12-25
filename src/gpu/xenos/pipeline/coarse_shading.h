#pragma once

#include <charconv>
#include <string_view>

#include <rex/types.h>

namespace rex::gpu {

struct CoarseShadingRate {
  u32 width = 1;
  u32 height = 1;
};

/**
 * Finds the shading rate of a pixel shader in a list such as "955AE0DFF83575B8:2x1,1C81...:2x2".
 *
 * @return 1x1 if the shader is not listed or its rate is not 1x2, 2x1 or 2x2.
 */
inline CoarseShadingRate FindCoarseShadingRate(std::string_view list, u64 ucode_hash) {
  while (!list.empty()) {
    const size_t end = list.find(',');
    const std::string_view entry = list.substr(0, end);
    list = end == std::string_view::npos ? std::string_view() : list.substr(end + 1);
    u64 hash = 0;
    const char* const entry_end = entry.data() + entry.size();
    const auto [hash_end, error] = std::from_chars(entry.data(), entry_end, hash, 16);
    if (error != std::errc() || hash != ucode_hash) {
      continue;
    }
    const std::string_view rate(hash_end, static_cast<size_t>(entry_end - hash_end));
    if (rate == ":2x2") {
      return {2, 2};
    }
    if (rate == ":2x1") {
      return {2, 1};
    }
    if (rate == ":1x2") {
      return {1, 2};
    }
  }
  return {};
}

}  // namespace rex::gpu
