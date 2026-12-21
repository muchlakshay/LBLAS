#include "../src/Kernels/sgemm/sgemm.cuh"
#include <iostream>
#include <string>
#include <iomanip>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <format>

#define CUDA_CHECK(expr) do { \
cudaError_t err {expr}; \
    if (err!=cudaSuccess) \
        std::cout<<std::format("CUDA ERROR OCCURED: in file ({}) at line {}\n Error: {}\n", \
             __FILE__, __LINE__, cudaGetErrorString(err)); \
} while (0) \

__global__ void naiveSgemm(float* A, float* B, float* C, int M, int N, int K) {
    auto col {threadIdx.x + blockIdx.x * blockDim.x};
    auto row {threadIdx.y + blockIdx.y * blockDim.y};

    if (row < M && col < N) {
        float sum {};
        for (int i {}; i<K; ++i) sum += A[row * K + i] * B[i * N + col];
        C[row * N + col] = sum;
    }

}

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

int main(){
    static constexpr int M{2048}, N {2048}, K {2048};
    static constexpr auto sf {sizeof(float)};
    float alpha {1.f}, beta {};

    float* A {}, *B {};
    float* dA {}, *dB {}, *dC {}, *dC_{};

    CUDA_CHECK(cudaMallocHost(&A, sf*M*K));
    CUDA_CHECK(cudaMallocHost(&B, sf*K*N));

    // float *C {}, *C_{};
    // CUDA_CHECK(cudaMallocHost(&C, sf*M*N));
    // CUDA_CHECK(cudaMallocHost(&C_, sf*M*N));

    CUDA_CHECK(cudaMalloc(&dA, sf*M*K));
    CUDA_CHECK(cudaMalloc(&dB, sf*K*N));
    CUDA_CHECK(cudaMalloc(&dC, sf*M*N));
    CUDA_CHECK(cudaMalloc(&dC_, sf*M*N));

    init(A, M*K); init(B, K*N);

    CUDA_CHECK(cudaMemcpy(dA, A, sf*M*K, cudaMemcpyDefault));
    CUDA_CHECK(cudaMemcpy(dB, B, sf*K*N, cudaMemcpyDefault));



    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);

    dim3 BLOCK (32, 32);
    dim3 GRID ((N + BLOCK.x-1)/BLOCK.x, (M + BLOCK.y - 1)/BLOCK.y);

    cudaEventRecord(start);
    naiveSgemm<<<GRID, BLOCK>>>(dA, dB, dC, M, N, K);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    CUDA_CHECK(cudaGetLastError());

    float elapsed_time_naive {};
    cudaEventElapsedTime(&elapsed_time_naive, start, stop);
    std::cout<<"\n\nelapsed time naive: "<<elapsed_time_naive<<"ms";

    cublasHandle_t handle;
    cublasCreate(&handle);

    for (int i{}; i<3; ++i) {
        cudaEventRecord(start);
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, dB, N, dA, K, &beta, dC_, N);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        CUDA_CHECK(cudaGetLastError());

        float elapsed_time_cublas {};
        cudaEventElapsedTime(&elapsed_time_cublas, start, stop);
        std::cout<<"\n\nelapsed time cuBLAS: iter: "<<i<<"\n"<<elapsed_time_cublas<<"ms";
    }

    // std::cout<<"A:\n";
    // print(A, M, K);
    // std::cout<<"\n\nB:\n";
    // print(B, K, N);
    // std::cout<<"\n\nC (Naive):\n";
    // print(C, M, N);
    // std::cout<<"\n\nC (cuBLAS):\n";
    // print(C_, M, N);
    // cudaFreeHost(C); cudaFreeHost(C_);

    cudaEventDestroy(start); cudaEventDestroy(stop);
    cudaFreeHost(A); cudaFreeHost(B);
    cudaFree(dA), cudaFree(dB); cudaFree(dC); cudaFree(dC_);
    cublasDestroy(handle);

    return 0;
}