#ifndef KF_RUNTIME_INPUTS_H
#define KF_RUNTIME_INPUTS_H

#include <cstdint>
#include <span>

namespace kf {

// The SplitMix64 generator of Vigna's reference implementation: advances `state` and returns the
// next 64 random bits.
uint64_t splitmix64(uint64_t& state);

// Fills `out` with N(0, stddev^2) samples. The generator is in-house (SplitMix64 and Box-Muller in
// double) because std::normal_distribution gives different values on libc++ and libstdc++. The
// start state is seed ^ (stream * 0x9E3779B97F4A7C15), so each (seed, stream) pair is an
// independent, reproducible sequence.
void fill_normal(std::span<float> out, uint64_t seed, uint64_t stream, double stddev);

}  // namespace kf

#endif  // KF_RUNTIME_INPUTS_H
