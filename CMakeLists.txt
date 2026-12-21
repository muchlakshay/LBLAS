cmake_minimum_required(VERSION 3.31)
project(LBLAS CUDA CXX)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 86)

add_library(LBLAS STATIC "src/Kernels/sgemm/sgemm.cu")
find_package(CUDAToolkit REQUIRED)
target_link_libraries(LBLAS PUBLIC CUDA::cublas)

add_executable(main tests/main.cu)

target_link_libraries(main PRIVATE LBLAS)

set_target_properties(LBLAS PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON)
