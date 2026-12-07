# The warning set for every kernelforge target. It is applied per target, by kf_set_warnings() in
# KfTargets.cmake, and deliberately not with a directory-wide add_compile_options(): that would
# also reach the GoogleTest sources fetched later, and -Werror must never apply to them.

set(KF_WARNING_FLAGS
  -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
  -Wnon-virtual-dtor -Wold-style-cast -Werror)
