#include <cuda_runtime.h>
#include "../src/Kernels/sgemm/sgemm.cuh"
#include "../src/utilities.h"
#include <iostream>
#include <format>

int main() {
    constexpr int M {2048}, N{2048}, K{2048};
    float* A{}, *B {}, *outA{}, *outB {};

    CUDA_CHECK(cudaMallocManaged(&A, M*N*sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&B, N*K*sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&outA, 132*8*sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&outB, 128*8*sizeof(float)));

    init(A, M*K); init(B, N*K);
    int THREADS {256};
    dim3 BLOCKS ((M+127)/128, (N+127)/128);

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    float time_elapsed{};

    for (int i{}; i<10; ++i) {
        cudaEventRecord(start, 0);
        LBLAS::kernel__::lblasSgemm__128x128x8<<<BLOCKS, THREADS>>>(A, B, nullptr, outA, outB, M, N, K);
        cudaEventRecord(stop, 0);
        CUDA_CHECK(cudaEventSynchronize(stop));

        cudaEventElapsedTime(&time_elapsed, start, stop);

        std::cout<<"Time to load first tile: "<<time_elapsed<<"ms"<<std::endl;
    }

    // std::cout<<"A block Smem:\n\n";
    // print(outA, 8, 132);
    // std::cout<<"\n\nB block Smem:\n\n";
    // print(outB, 8, 128);

    return 0;
}