#ifndef KF_RUNTIME_TIMER_H
#define KF_RUNTIME_TIMER_H

#include <cstdint>
#include <vector>

namespace kf {

// Nanoseconds on the steady clock.
int64_t now_ns();

struct TimingStats {
  std::vector<int64_t> samples_ns;  // in the order they were taken
  int64_t median_ns = 0;
  int64_t p25_ns = 0;
  int64_t p75_ns = 0;
  int64_t min_ns = 0;
  double cv = 0.0;  // population standard deviation over the mean
  int repeats = 0;
  bool truncated = false;  // the timing block stopped early, at its time limit
};

// Percentiles use the nearest-rank method on the sorted samples. Throws kf::Error when `samples`
// is empty.
TimingStats summarize(std::vector<int64_t> samples, bool truncated);

}  // namespace kf

#endif  // KF_RUNTIME_TIMER_H
