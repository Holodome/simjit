find_package(benchmark REQUIRED)

add_executable(dispatch-bench dispatch_overhead.cpp)
target_link_libraries(dispatch-bench PRIVATE
  simjit
  benchmark::benchmark)
target_compile_features(dispatch-bench PRIVATE cxx_std_20)
set_target_properties(dispatch-bench PROPERTIES
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
