#include "runtime/timer.h"

#include <algorithm>
#include <chrono>
#include <cmath>

#include "runtime/error.h"

namespace kf {

int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

namespace {

// Nearest rank: the value at 1-based rank ceil(percent / 100 * n), in integer arithmetic.
int64_t nearest_rank(const std::vector<int64_t>& sorted, size_t percent) {
  const size_t n = sorted.size();
  const size_t rank = std::max<size_t>(1, (percent * n + 99) / 100);
  return sorted[rank - 1];
}

}  // namespace

TimingStats summarize(std::vector<int64_t> samples, bool truncated) {
  if (samples.empty()) throw Error("summarize: no timing samples");
  TimingStats stats;
  stats.samples_ns = samples;
  stats.truncated = truncated;
  stats.repeats = static_cast<int>(samples.size());

  std::sort(samples.begin(), samples.end());
  stats.min_ns = samples.front();
  stats.p25_ns = nearest_rank(samples, 25);
  stats.median_ns = nearest_rank(samples, 50);
  stats.p75_ns = nearest_rank(samples, 75);

  const double n = static_cast<double>(samples.size());
  double sum = 0.0;
  for (int64_t s : samples) sum += static_cast<double>(s);
  const double mean = sum / n;
  double squares = 0.0;
  for (int64_t s : samples) {
    const double d = static_cast<double>(s) - mean;
    squares += d * d;
  }
  stats.cv = mean == 0.0 ? 0.0 : std::sqrt(squares / n) / mean;
  return stats;
}

}  // namespace kf
