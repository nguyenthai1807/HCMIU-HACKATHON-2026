cmake_minimum_required(VERSION 3.16)
project(tesserax_engines CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

include(FetchContent)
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
FetchContent_Declare(json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz)
FetchContent_MakeAvailable(Clipper2 json)

find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)

add_executable(core_solver main.cpp)
target_link_libraries(core_solver PRIVATE Clipper2 nlohmann_json::nlohmann_json OpenMP::OpenMP_CXX)

add_executable(nfp_solver nfp_solver.cpp)
target_link_libraries(nfp_solver PRIVATE Clipper2 nlohmann_json::nlohmann_json OpenMP::OpenMP_CXX)

add_executable(solver_v29x ../solver_v29x.cpp)
target_link_libraries(solver_v29x PRIVATE Threads::Threads)

add_executable(solver_v35 ../../solver.cpp)
target_link_libraries(solver_v35 PRIVATE Threads::Threads)

if(MSVC)
  foreach(t core_solver nfp_solver solver_v29x solver_v35)
    target_compile_options(${t} PRIVATE /O2 /EHsc)
  endforeach()
else()
  foreach(t core_solver nfp_solver solver_v29x solver_v35)
    target_compile_options(${t} PRIVATE -O3 -march=native)
  endforeach()
endif()
