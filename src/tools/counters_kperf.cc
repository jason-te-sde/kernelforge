#include "tools/counters_kperf.h"

#include <dlfcn.h>

#include <cstddef>
#include <utility>

#include "runtime/error.h"

namespace kf {

namespace {

constexpr uint32_t kMaxCounters = 32;
constexpr uint32_t kClassConfigurable = 2;

constexpr const char* kKperfPath = "/System/Library/PrivateFrameworks/kperf.framework/kperf";
constexpr const char* kKperfDataPath =
    "/System/Library/PrivateFrameworks/kperfdata.framework/kperfdata";

struct KpepDb;
struct KpepConfig;
struct KpepEvent;

struct Api {
  int (*kpc_force_all_ctrs_set)(int) = nullptr;
  int (*kpc_set_counting)(uint32_t) = nullptr;
  int (*kpc_set_thread_counting)(uint32_t) = nullptr;
  int (*kpc_set_config)(uint32_t, void*) = nullptr;
  int (*kpc_get_thread_counters)(uint32_t, uint32_t, void*) = nullptr;
  int (*kpep_db_create)(const char*, KpepDb**) = nullptr;
  void (*kpep_db_free)(KpepDb*) = nullptr;
  int (*kpep_db_event)(KpepDb*, const char*, KpepEvent**) = nullptr;
  int (*kpep_config_create)(KpepDb*, KpepConfig**) = nullptr;
  void (*kpep_config_free)(KpepConfig*) = nullptr;
  int (*kpep_config_add_event)(KpepConfig*, KpepEvent**, uint32_t, uint32_t*) = nullptr;
  int (*kpep_config_force_counters)(KpepConfig*) = nullptr;
  int (*kpep_config_kpc)(KpepConfig*, uint64_t*, size_t) = nullptr;
  int (*kpep_config_kpc_count)(KpepConfig*, size_t*) = nullptr;
  int (*kpep_config_kpc_classes)(KpepConfig*, uint32_t*) = nullptr;
  int (*kpep_config_kpc_map)(KpepConfig*, size_t*, size_t) = nullptr;
};

template <typename Fn>
bool bind(void* library, const char* name, Fn& slot) {
  void* symbol = dlsym(library, name);
  if (symbol == nullptr) {
    return false;
  }
  slot = reinterpret_cast<Fn>(symbol);
  return true;
}

bool load_api(Api& api, std::string& reason) {
  void* kperf = dlopen(kKperfPath, RTLD_LAZY);
  if (kperf == nullptr) {
    reason = std::string("cannot open kperf.framework: ") + dlerror();
    return false;
  }
  void* kperfdata = dlopen(kKperfDataPath, RTLD_LAZY);
  if (kperfdata == nullptr) {
    reason = std::string("cannot open kperfdata.framework: ") + dlerror();
    return false;
  }
  const bool ok = bind(kperf, "kpc_force_all_ctrs_set", api.kpc_force_all_ctrs_set) &&
                  bind(kperf, "kpc_set_counting", api.kpc_set_counting) &&
                  bind(kperf, "kpc_set_thread_counting", api.kpc_set_thread_counting) &&
                  bind(kperf, "kpc_set_config", api.kpc_set_config) &&
                  bind(kperf, "kpc_get_thread_counters", api.kpc_get_thread_counters) &&
                  bind(kperfdata, "kpep_db_create", api.kpep_db_create) &&
                  bind(kperfdata, "kpep_db_free", api.kpep_db_free) &&
                  bind(kperfdata, "kpep_db_event", api.kpep_db_event) &&
                  bind(kperfdata, "kpep_config_create", api.kpep_config_create) &&
                  bind(kperfdata, "kpep_config_free", api.kpep_config_free) &&
                  bind(kperfdata, "kpep_config_add_event", api.kpep_config_add_event) &&
                  bind(kperfdata, "kpep_config_force_counters", api.kpep_config_force_counters) &&
                  bind(kperfdata, "kpep_config_kpc", api.kpep_config_kpc) &&
                  bind(kperfdata, "kpep_config_kpc_count", api.kpep_config_kpc_count) &&
                  bind(kperfdata, "kpep_config_kpc_classes", api.kpep_config_kpc_classes) &&
                  bind(kperfdata, "kpep_config_kpc_map", api.kpep_config_kpc_map);
  if (!ok) {
    reason = "the kperf frameworks do not export the expected symbols";
  }
  return ok;
}

}  // namespace

struct Counters::Impl {
  Api api;
  KpepDb* db = nullptr;
  KpepConfig* config = nullptr;
  std::vector<std::string> names;
  size_t counter_map[kMaxCounters] = {};
  uint32_t classes = 0;
  bool counting = false;
  uint64_t before[kMaxCounters] = {};

  ~Impl() {
    if (counting) {
      api.kpc_set_thread_counting(0);
      api.kpc_set_counting(0);
      api.kpc_force_all_ctrs_set(0);
    }
    if (config != nullptr) {
      api.kpep_config_free(config);
    }
    if (db != nullptr) {
      api.kpep_db_free(db);
    }
  }
};

Counters::Counters(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Counters::Counters(Counters&&) noexcept = default;
Counters& Counters::operator=(Counters&&) noexcept = default;
Counters::~Counters() = default;

std::optional<Counters> Counters::open(const std::vector<std::string>& event_names,
                                       std::string* reason) {
  std::string why;
  auto fail = [&](const std::string& message) -> std::optional<Counters> {
    if (reason != nullptr) {
      *reason = message;
    }
    return std::nullopt;
  };
  if (event_names.empty() || event_names.size() > kMaxCounters) {
    return fail("event_names must hold between 1 and 32 names");
  }
  auto impl = std::make_unique<Impl>();
  if (!load_api(impl->api, why)) {
    return fail(why);
  }
  const Api& api = impl->api;
  if (api.kpep_db_create(nullptr, &impl->db) != 0) {
    return fail("kpep_db_create failed: no event database for this CPU");
  }
  if (api.kpep_config_create(impl->db, &impl->config) != 0) {
    return fail("kpep_config_create failed");
  }
  if (api.kpep_config_force_counters(impl->config) != 0) {
    return fail("kpep_config_force_counters failed");
  }
  for (const std::string& name : event_names) {
    KpepEvent* event = nullptr;
    if (api.kpep_db_event(impl->db, name.c_str(), &event) != 0 || event == nullptr) {
      return fail("unknown event name in the kpep database: " + name);
    }
    if (api.kpep_config_add_event(impl->config, &event, 0, nullptr) != 0) {
      return fail("cannot add event to the counter configuration: " + name);
    }
  }
  size_t register_count = 0;
  uint64_t registers[kMaxCounters] = {};
  if (api.kpep_config_kpc_classes(impl->config, &impl->classes) != 0 ||
      api.kpep_config_kpc_count(impl->config, &register_count) != 0 ||
      api.kpep_config_kpc_map(impl->config, impl->counter_map, sizeof(impl->counter_map)) != 0 ||
      api.kpep_config_kpc(impl->config, registers, sizeof(registers)) != 0) {
    return fail("cannot read back the counter configuration");
  }
  // Taking over the counters is the step that needs root.
  if (api.kpc_force_all_ctrs_set(1) != 0) {
    return fail("kpc_force_all_ctrs_set failed: the counters need root (run with sudo)");
  }
  impl->counting = true;
  if ((impl->classes & kClassConfigurable) != 0 && register_count > 0 &&
      api.kpc_set_config(impl->classes, registers) != 0) {
    return fail("kpc_set_config failed");
  }
  if (api.kpc_set_counting(impl->classes) != 0 || api.kpc_set_thread_counting(impl->classes) != 0) {
    return fail("cannot switch the counters on");
  }
  impl->names = event_names;
  return Counters(std::move(impl));
}

void Counters::start() {
  if (impl_->api.kpc_get_thread_counters(0, kMaxCounters, impl_->before) != 0) {
    throw Error("kpc_get_thread_counters failed");
  }
}

std::map<std::string, uint64_t> Counters::stop() {
  uint64_t after[kMaxCounters] = {};
  if (impl_->api.kpc_get_thread_counters(0, kMaxCounters, after) != 0) {
    throw Error("kpc_get_thread_counters failed");
  }
  std::map<std::string, uint64_t> counts;
  for (size_t i = 0; i < impl_->names.size(); ++i) {
    const size_t counter = impl_->counter_map[i];
    if (counter >= kMaxCounters) {
      throw Error("counter map points outside the counter file for " + impl_->names[i]);
    }
    counts[impl_->names[i]] = after[counter] - impl_->before[counter];
  }
  return counts;
}

}  // namespace kf
