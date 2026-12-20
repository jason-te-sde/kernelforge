#ifndef KF_TOOLS_COUNTERS_KPERF_H
#define KF_TOOLS_COUNTERS_KPERF_H

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace kf {

// Hardware performance counters on macOS, through the private kperf and kperfdata frameworks
// (the interface that the public M1/M2 PMU examples use). The frameworks are opened with dlopen,
// so nothing links against them, and configuring the counters needs root.
//
// Events are named as in the kpep database of the machine, for example FIXED_CYCLES,
// FIXED_INSTRUCTIONS and L1D_CACHE_MISS_LD. Counting covers the calling thread only.
class Counters {
 public:
  // Returns nullopt when the frameworks cannot be opened, an event name is unknown, or the
  // process may not use the counters (not root). `reason`, when given, then says why.
  static std::optional<Counters> open(const std::vector<std::string>& event_names,
                                      std::string* reason = nullptr);

  Counters(Counters&&) noexcept;
  Counters& operator=(Counters&&) noexcept;
  Counters(const Counters&) = delete;
  Counters& operator=(const Counters&) = delete;
  ~Counters();  // NOLINT(performance-trivially-destructible): Impl is incomplete here

  // Starts counting on the calling thread, and stop() reports the counts since start() by event
  // name. Both must be called from the same thread.
  void start();
  std::map<std::string, uint64_t> stop();

 private:
  struct Impl;
  explicit Counters(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace kf

#endif  // KF_TOOLS_COUNTERS_KPERF_H
