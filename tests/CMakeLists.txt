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

foreach(script hygiene layering objects)
  add_test(NAME ${script}_script
    COMMAND ${KF_BASH} "${PROJECT_SOURCE_DIR}/tests/scripts/${script}_test.sh"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
  set_tests_properties(${script}_script PROPERTIES TIMEOUT 120)
endforeach()
