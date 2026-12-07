# Build options, the platform check, toolchain floors, and the flags that must reach every target
# (sanitizers, coverage). Included once from the top-level CMakeLists.txt, so everything below
# applies to every target created afterwards, fetched dependencies included.

option(KF_BUILD_TESTS "Build the unit tests" ${PROJECT_IS_TOP_LEVEL})
option(KF_COVERAGE "Instrument the build for coverage" OFF)
option(KF_BUILD_TORCH_EXT "Build the PyTorch custom-op extension" OFF)

set(KF_SANITIZE "" CACHE STRING "Sanitizers to enable: empty, \"address,undefined\" or \"thread\"")
set_property(CACHE KF_SANITIZE PROPERTY STRINGS "" "address,undefined" "thread")

# One deliberate flaw can be compiled in so that the test suite can prove it would notice the bug.
# The name is lower-case; it becomes the compile definition KF_FLAW_<UPPER_NAME>=1, which only
# include/kf/kernels/flaws.h reads.
set(KF_FLAW "" CACHE STRING "Compile in one deliberate flaw: empty or a lower-case flaw name")

# The kernels are NEON kernels: any other processor is rejected.
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
  message(FATAL_ERROR
    "kernelforge builds only on arm64 (NEON kernels): got ${CMAKE_SYSTEM_PROCESSOR}")
endif()

# Compiler floors: GCC 14, Clang 18, AppleClang 15.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set(_kf_compiler_floor 14)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  set(_kf_compiler_floor 18)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
  set(_kf_compiler_floor 15)
else()
  message(FATAL_ERROR
    "Unsupported compiler '${CMAKE_CXX_COMPILER_ID}'; kernelforge needs GCC, Clang or AppleClang")
endif()
if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS _kf_compiler_floor)
  message(FATAL_ERROR
    "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} is too old; "
    "kernelforge needs ${CMAKE_CXX_COMPILER_ID} ${_kf_compiler_floor} or newer")
endif()

# Sanitizers and coverage change the runtime, so they apply to fetched dependencies too.
if(NOT KF_SANITIZE STREQUAL "")
  if(NOT KF_SANITIZE STREQUAL "address,undefined" AND NOT KF_SANITIZE STREQUAL "thread")
    message(FATAL_ERROR
      "KF_SANITIZE='${KF_SANITIZE}' is not one of: '', 'address,undefined', 'thread'")
  endif()
  add_compile_options(-fsanitize=${KF_SANITIZE} -fno-omit-frame-pointer
    -fno-sanitize-recover=all)
  add_link_options(-fsanitize=${KF_SANITIZE} -fno-sanitize-recover=all)
endif()

if(KF_COVERAGE)
  add_compile_options(--coverage -fprofile-update=atomic)
  add_link_options(--coverage)
endif()

if(NOT KF_FLAW STREQUAL "")
  if(NOT KF_FLAW MATCHES "^[a-z0-9_]+$")
    message(FATAL_ERROR "KF_FLAW='${KF_FLAW}' must be lower-case letters, digits and '_'")
  endif()
  string(TOUPPER "${KF_FLAW}" _kf_flaw_upper)
  set(KF_FLAW_DEFINITION "KF_FLAW_${_kf_flaw_upper}=1")
endif()
