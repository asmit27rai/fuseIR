cmake_minimum_required(VERSION 3.20)
project(fuseir VERSION 1.0.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
option(FUSEIR_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
find_package(OpenMP)
add_library(fuseir_core STATIC
    src/tensor.cpp
    src/ops.cpp
    src/ir.cpp
    src/ir_printer.cpp
    src/ir_verifier.cpp
    src/graph_builder.cpp
    src/executor.cpp
    src/pass.cpp
    src/fusion_analysis.cpp
    src/dot_exporter.cpp
    src/liveness.cpp
    src/memory_planner.cpp
    src/jit_codegen.cpp
    src/profiler.cpp
    src/passes/dce.cpp
    src/passes/constant_folding.cpp
    src/passes/algebraic_simplify.cpp
    src/passes/rmsnorm_fusion.cpp
    src/passes/attention_fusion.cpp
    src/passes/elementwise_fusion.cpp
    src/passes/matmul_epilogue_fusion.cpp
)
target_include_directories(fuseir_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(fuseir_core PRIVATE -Wall -Wextra -Wpedantic)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(fuseir_core PRIVATE -mavx2 -mfma)
endif()
target_link_libraries(fuseir_core PUBLIC ${CMAKE_DL_LIBS})
if(OpenMP_CXX_FOUND)
    target_link_libraries(fuseir_core PUBLIC OpenMP::OpenMP_CXX)
endif()
if(FUSEIR_ENABLE_SANITIZERS)
    target_compile_options(fuseir_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    target_link_options(fuseir_core PUBLIC -fsanitize=address,undefined)
endif()
add_library(fuseir_c SHARED src/c_api.cpp)
target_link_libraries(fuseir_c PRIVATE fuseir_core)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(fuseir_c PRIVATE -mavx2 -mfma)
endif()
add_executable(fuseir_cli src/main_cli.cpp)
target_link_libraries(fuseir_cli PRIVATE fuseir_core)
add_executable(fuseir_fuzz src/fuzzer.cpp)
target_link_libraries(fuseir_fuzz PRIVATE fuseir_core)