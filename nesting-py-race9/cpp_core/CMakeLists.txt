# Lõi C++ cho nesting-py: core_solver (v6, Overlap Minimization / GLS) và nfp_solver (v7, NFP chính xác).
# Build:
#   cmake -S cpp_core -B cpp_core/build -DCMAKE_BUILD_TYPE=Release
#   cmake --build cpp_core/build --config Release -j
# -> cpp_core/build/{core_solver,nfp_solver} (Linux) hoặc cpp_core/build/Release/*.exe (Windows, MSVC)
cmake_minimum_required(VERSION 3.16)
project(core_solver CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

include(FetchContent)
# Clipper2 (Boost Software License 1.0)
set(CLIPPER2_UTILS OFF CACHE BOOL "" FORCE)
set(CLIPPER2_EXAMPLES OFF CACHE BOOL "" FORCE)
set(CLIPPER2_TESTS OFF CACHE BOOL "" FORCE)
set(CLIPPER2_USINGZ OFF CACHE STRING "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(Clipper2
  GIT_REPOSITORY https://github.com/AngusJohnson/Clipper2.git
  GIT_TAG Clipper2_1.5.4
  GIT_SHALLOW TRUE
  SOURCE_SUBDIR CPP)
# nlohmann/json (MIT)
FetchContent_Declare(json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz)
FetchContent_MakeAvailable(Clipper2 json)

find_package(OpenMP REQUIRED)
add_executable(core_solver main.cpp)
target_link_libraries(core_solver PRIVATE Clipper2 nlohmann_json::nlohmann_json OpenMP::OpenMP_CXX)
if(MSVC)
  target_compile_options(core_solver PRIVATE /O2 /openmp:llvm)
else()
  target_compile_options(core_solver PRIVATE -O3 -march=native)
endif()

# v7: lõi NFP chính xác (Clipper2 MinkowskiSum) + tìm kiếm đa luồng
add_executable(nfp_solver nfp_solver.cpp)
target_link_libraries(nfp_solver PRIVATE Clipper2 nlohmann_json::nlohmann_json OpenMP::OpenMP_CXX)
if(MSVC)
  target_compile_options(nfp_solver PRIVATE /O2 /openmp:llvm)
else()
  target_compile_options(nfp_solver PRIVATE -O3 -march=native)
endif()

# v29: lõi cột/cặp/dải + Sparrow overlap-separation đa luồng (không sửa solver.cpp gốc)
add_executable(v29 third_party/v29/solver.cpp)
if(MSVC)
  target_include_directories(v29 PRIVATE third_party/v29)
  target_compile_options(v29 PRIVATE /O2 /EHsc /arch:AVX2 /FI msvc_shim29.h)
else()
  find_package(Threads REQUIRED)
  target_link_libraries(v29 PRIVATE Threads::Threads)
  target_compile_options(v29 PRIVATE -O3 -march=native)
endif()
