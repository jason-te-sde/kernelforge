# The functions every kernelforge target is created through, so that src/ and tests/ get the same
# warnings, flaw definition and include paths.

# kf_set_warnings(<target>)
function(kf_set_warnings target)
  get_target_property(_type ${target} TYPE)
  if(_type STREQUAL "INTERFACE_LIBRARY")
    return()
  endif()
  target_compile_options(${target} PRIVATE ${KF_WARNING_FLAGS})
  if(KF_FLAW_DEFINITION)
    target_compile_definitions(${target} PRIVATE ${KF_FLAW_DEFINITION})
  endif()
endfunction()

# kf_add_library(<name> SOURCES <files...> [LIBS <targets...>])
#
# A static library whose sources include internal headers as "runtime/foo.h": those live under src/
# and are visible to the library, to the libraries that link it and to tests.
function(kf_add_library name)
  cmake_parse_arguments(ARG "" "" "SOURCES;LIBS" ${ARGN})
  if(NOT ARG_SOURCES OR ARG_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "usage: kf_add_library(<name> SOURCES <files...> [LIBS <targets...>])")
  endif()
  add_library(${name} STATIC ${ARG_SOURCES})
  target_compile_features(${name} PUBLIC cxx_std_20)
  target_include_directories(${name} PUBLIC
    "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/src")
  if(ARG_LIBS)
    target_link_libraries(${name} PUBLIC ${ARG_LIBS})
  endif()
  kf_set_warnings(${name})
endfunction()

# kf_add_test(<name> SOURCES <files...> LIBS <targets...>)
#
# Builds <name>_test into <build>/tests/ and registers it with CTest.
function(kf_add_test name)
  cmake_parse_arguments(ARG "" "" "SOURCES;LIBS" ${ARGN})
  if(NOT ARG_SOURCES OR ARG_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "usage: kf_add_test(<name> SOURCES <files...> LIBS <targets...>)")
  endif()
  if(NOT TARGET GTest::gtest_main)
    message(FATAL_ERROR "kf_add_test(${name}) needs GoogleTest; configure with KF_BUILD_TESTS=ON")
  endif()
  set(target ${name}_test)
  add_executable(${target} ${ARG_SOURCES})
  target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(${target} PRIVATE ${ARG_LIBS} GTest::gtest_main)
  set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/tests")
  kf_set_warnings(${target})
  add_test(NAME ${target} COMMAND ${target} WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
  set_tests_properties(${target} PROPERTIES TIMEOUT 300)
endfunction()
