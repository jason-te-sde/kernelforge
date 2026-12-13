cmake_minimum_required(VERSION 3.25)

project(kernelforge
  VERSION 0.1.0
  DESCRIPTION "A NEON kernel generator and autotuner for Apple M2, with Python tooling"
  LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(KfOptions)
include(KfWarnings)
include(KfTargets)

if(KF_BUILD_TESTS)
  enable_testing()
endif()

add_subdirectory(src)

if(KF_BUILD_TORCH_EXT)
  add_subdirectory(python/native)
endif()

if(KF_BUILD_TESTS)
  add_subdirectory(tests)
endif()
