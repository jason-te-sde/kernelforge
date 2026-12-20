# Header-only NEON building blocks: they live under include/ and have no sources of their own.
add_library(kf_kernels INTERFACE)
target_compile_features(kf_kernels INTERFACE cxx_std_20)
target_include_directories(kf_kernels INTERFACE "${PROJECT_SOURCE_DIR}/include")

kf_add_library(kf_runtime
  SOURCES
    runtime/thread_pool.cc
    runtime/qos.cc
    runtime/timer.cc
    runtime/inputs.cc
    runtime/npy.cc
    runtime/reference.cc
    runtime/validate.cc
    runtime/loader.cc
    runtime/problem_json.cc
    runtime/validation_run.cc)
find_package(Threads REQUIRED)
target_link_libraries(kf_runtime PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

# Microbenchmarks that measure the machine itself.
add_executable(kf-peak tools/kf_peak_main.cc)
target_link_libraries(kf-peak PRIVATE kf_runtime)
kf_set_warnings(kf-peak)

add_executable(kf-stream tools/kf_stream_main.cc)
target_link_libraries(kf-stream PRIVATE kf_runtime)
kf_set_warnings(kf-stream)

add_executable(kf-microkernel tools/kf_microkernel_main.cc)
target_link_libraries(kf-microkernel PRIVATE kf_runtime kf_kernels)
kf_set_warnings(kf-microkernel)

# Seeded inputs and fp64 references for the Python tests.
add_executable(kf-ref-dump tools/kf_ref_dump_main.cc)
target_link_libraries(kf-ref-dump PRIVATE kf_runtime)
kf_set_warnings(kf-ref-dump)

# The harness: loads a generated kernel, validates it against the fp64 reference and times it.
add_executable(kf-bench tools/kf_bench_main.cc tools/bench_json.cc)
target_link_libraries(kf-bench PRIVATE kf_runtime)
kf_set_warnings(kf-bench)

# Hardware counters go through macOS's private kperf frameworks, so they exist on macOS only.
if(APPLE)
  kf_add_library(kf_counters SOURCES tools/counters_kperf.cc LIBS kf_runtime ${CMAKE_DL_LIBS})
  add_executable(kf-counters-probe tools/kf_counters_probe_main.cc)
  target_link_libraries(kf-counters-probe PRIVATE kf_counters)
  kf_set_warnings(kf-counters-probe)
  target_link_libraries(kf-bench PRIVATE kf_counters)
  target_compile_definitions(kf-bench PRIVATE KF_HAVE_COUNTERS=1)
endif()
