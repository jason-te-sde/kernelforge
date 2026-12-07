#include "runtime/inputs.h"

#include <cmath>
#include <cstddef>

namespace kf {

uint64_t splitmix64(uint64_t& state) {
  state += 0x9E3779B97F4A7C15ull;
  uint64_t z = state;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

void fill_normal(std::span<float> out, uint64_t seed, uint64_t stream, double stddev) {
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  constexpr double kScale = 1.0 / 9007199254740992.0;  // 2^-53
  uint64_t state = seed ^ (stream * 0x9E3779B97F4A7C15ull);
  for (size_t i = 0; i < out.size(); i += 2) {
    // u1 is in (0, 1] so that the logarithm is finite; u2 is in [0, 1).
    const double u1 = static_cast<double>((splitmix64(state) >> 11) + 1) * kScale;
    const double u2 = static_cast<double>(splitmix64(state) >> 11) * kScale;
    const double radius = stddev * std::sqrt(-2.0 * std::log(u1));
    out[i] = static_cast<float>(radius * std::cos(kTwoPi * u2));
    if (i + 1 < out.size()) out[i + 1] = static_cast<float>(radius * std::sin(kTwoPi * u2));
  }
}

}  // namespace kf
