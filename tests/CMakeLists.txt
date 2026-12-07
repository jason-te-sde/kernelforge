include(FetchContent)

find_program(KF_BASH bash REQUIRED)
find_program(KF_GIT git REQUIRED)

FetchContent_Declare(googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.15.2
  GIT_SHALLOW TRUE
  SYSTEM)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

# GoogleTest compiles with its own warning flags, and newer compilers have opinions about its
# sources. That is not our code to fix.
foreach(dependency gtest gtest_main gmock gmock_main)
  if(TARGET ${dependency})
    target_compile_options(${dependency} PRIVATE -w)
  endif()
endforeach()

kf_add_test(ThreadPool SOURCES cpp/thread_pool_test.cc LIBS kf_runtime)
kf_add_test(Timer SOURCES cpp/timer_test.cc LIBS kf_runtime)
kf_add_test(Inputs SOURCES cpp/inputs_test.cc LIBS kf_runtime)
kf_add_test(GemmMicro SOURCES cpp/gemm_micro_test.cc LIBS kf_runtime kf_kernels)
kf_add_test(Pack SOURCES cpp/pack_test.cc LIBS kf_runtime kf_kernels)
kf_add_test(Epilogue SOURCES cpp/epilogue_test.cc LIBS kf_runtime kf_kernels)
kf_add_test(Exp SOURCES cpp/exp_test.cc LIBS kf_kernels)
kf_add_test(Reference SOURCES cpp/reference_test.cc LIBS kf_runtime)
kf_add_test(Validate SOURCES cpp/validate_test.cc LIBS kf_runtime kf_kernels)

# The smoke test runs the built tools, so it depends on them and learns their paths from the
# environment.
kf_add_test(ToolsSmoke SOURCES cpp/tools_smoke_test.cc LIBS kf_runtime)
add_dependencies(ToolsSmoke_test kf-peak kf-stream)
set(KF_SMOKE_ENV "KF_PEAK_BIN=$<TARGET_FILE:kf-peak>" "KF_STREAM_BIN=$<TARGET_FILE:kf-stream>")
if(APPLE)
  add_dependencies(ToolsSmoke_test kf-counters-probe)
  list(APPEND KF_SMOKE_ENV "KF_COUNTERS_PROBE_BIN=$<TARGET_FILE:kf-counters-probe>")
endif()
set_tests_properties(ToolsSmoke_test PROPERTIES ENVIRONMENT "${KF_SMOKE_ENV}")

foreach(script hygiene layering objects)
  add_test(NAME ${script}_script
    COMMAND ${KF_BASH} "${PROJECT_SOURCE_DIR}/tests/scripts/${script}_test.sh"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
  set_tests_properties(${script}_script PROPERTIES TIMEOUT 120)
endforeach()
