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
    runtime/npy.cc)
find_package(Threads REQUIRED)
target_link_libraries(kf_runtime PUBLIC Threads::Threads)
