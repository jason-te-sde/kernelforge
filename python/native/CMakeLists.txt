# kernelforge._native and the kernel libraries behind it (option KF_BUILD_TORCH_EXT).
#
# Every generated/*.cc is built as its own library, kf_gen_<problem id>.so, with the flags a kernel
# is compiled with everywhere else, so the module always runs whatever `kf export-best` last wrote
# and never a schedule written down here. The module and the libraries land in python/kernelforge/,
# where `import kernelforge._native` finds them.

find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
  OUTPUT_VARIABLE KF_PYBIND11_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE _kf_pybind_status)
if(NOT _kf_pybind_status EQUAL 0)
  message(FATAL_ERROR
    "KF_BUILD_TORCH_EXT needs pybind11 in ${Python3_EXECUTABLE} (run `uv sync`, then pass "
    "-DPython3_EXECUTABLE=<repo>/.venv/bin/python)")
endif()
# pybind11 quotes the directory when its path holds a space.
string(REGEX REPLACE "^['\"](.*)['\"]$" "\\1" KF_PYBIND11_DIR "${KF_PYBIND11_DIR}")
set(pybind11_DIR "${KF_PYBIND11_DIR}")
find_package(pybind11 CONFIG REQUIRED)

set(KF_NATIVE_DIR "${PROJECT_SOURCE_DIR}/python/kernelforge")

file(GLOB KF_GENERATED_SOURCES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/generated/*.cc")
if(NOT KF_GENERATED_SOURCES)
  message(FATAL_ERROR "generated/ holds no kernel: run `uv run kf export-best` first")
endif()

foreach(source IN LISTS KF_GENERATED_SOURCES)
  get_filename_component(problem "${source}" NAME_WE)
  # NAME_WE stops at the first dot; problem ids hold none.
  set(target "kf_gen_${problem}")
  add_library(${target} MODULE "${source}")
  target_compile_features(${target} PRIVATE cxx_std_20)
  target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/include")
  target_compile_options(${target} PRIVATE -fno-exceptions -fvisibility=hidden)
  set_target_properties(${target} PROPERTIES
    PREFIX "" SUFFIX ".so" CXX_VISIBILITY_PRESET hidden
    LIBRARY_OUTPUT_DIRECTORY "${KF_NATIVE_DIR}")
  kf_set_warnings(${target})
  list(APPEND KF_GENERATED_TARGETS ${target})
endforeach()

# The runtime is a static library of this project; the module embeds a copy of it.
set_target_properties(kf_runtime PROPERTIES POSITION_INDEPENDENT_CODE ON)

pybind11_add_module(_native MODULE kf_native.cc)
target_link_libraries(_native PRIVATE kf_runtime)
target_compile_options(_native PRIVATE -fvisibility=hidden)
set_target_properties(_native PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${KF_NATIVE_DIR}")
kf_set_warnings(_native)
add_dependencies(_native ${KF_GENERATED_TARGETS})
