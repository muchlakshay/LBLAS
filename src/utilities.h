#pragma once
#include <iostream>
#include <string>
#include <iomanip>

#define CUDA_CHECK(expr) do { \
    cudaError_t err {expr}; \
    if (err!=cudaSuccess) \
    std::cout<<std::format("CUDA ERROR OCCURED: in file ({}) at line {}\n Error: {}\n", \
    __FILE__, __LINE__, cudaGetErrorString(err)); \
} while (0) \

void init(float* A, int size) {for (int i {}; i<size; ++i) A[i]=1;}
void print(float* A, int rows, int cols){
    auto max_elem_len {std::to_string(rows*cols-1).size()};

    for (int row{}; row<rows; ++row){
        for (int col{}; col<cols; ++col){
            std::cout<<std::setw(max_elem_len)<<A[row*cols+col]<<"  ";
        }
        std::cout<<"\n";
    }
}