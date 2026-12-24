#include <cstdint>
#include "sgemm.cuh"
#include "../helper_macros.h"
#include <cstdio>

// #define SMEM_A_SIZE_Y_PADDED 134
// #define SMEM_A_SIZE_X 8
// #define SMEM_B_SIZE_X 128
// #define SMEM_B_SIZE_Y 8
// #define C_BLOCK_SIZE_X 128
// #define C_BLOCK_SIZE_Y 128
// #define

#define M_ 128
#define N_ 128
#define K_ 8
#define SMEM_A_PADDING 4

using uint = std::uint32_t;

__global__ void LBLAS::kernel__::lblasSgemm__128x128x8(const float* __restrict__ A, const float* __restrict__ B,
    float* __restrict__ C, float* __restrict__ out_A, float* __restrict__ out_B, int M, int N, int K) {

    constexpr int block_a_size {(M_+SMEM_A_PADDING) * K_};
    constexpr int block_b_size {N_ * K_};
    __shared__ __align__(16) float smem_block_a[2*block_a_size];
    __shared__ __align__(16) float smem_block_b[2*block_b_size];

    const std::size_t block_a_y_offset {blockIdx.y*M_};
    const uint t_idx_x {threadIdx.x%K_};
    const uint t_idx_y {(threadIdx.x/K_)*4};
    const float* t_work_a_idx {A+(block_a_y_offset*K)+(t_idx_y*K+t_idx_x)};
    float t_buffer[4];
    float* t_smem_a_ptr {smem_block_a+t_idx_x*(M_+SMEM_A_PADDING)+t_idx_y};

    #pragma unroll
    for (int i {}; i<4; ++i) {
        const std::size_t g_y {block_a_y_offset+i+t_idx_y}, g_x{t_idx_x};
        LDG_GUARDED_MOV0_PTX(t_work_a_idx+(i*K), t_buffer[i], g_x<K && g_y<M);
    }
    STS_VEC4_PTX(t_buffer[0], t_buffer[1], t_buffer[2], t_buffer[3], __cvta_generic_to_shared(t_smem_a_ptr));
    STG_VEC4_PTX(out_A+t_idx_x*(M_+SMEM_A_PADDING)+t_idx_y, t_buffer[0], t_buffer[1], t_buffer[2], t_buffer[3]);

    const std::size_t block_b_x_offset {blockIdx.x*N_};
    const float* t_work_b_idx {B+block_b_x_offset+t_idx_x*N+t_idx_y};
    float* t_smem_b_ptr {smem_block_b+t_idx_x*N_+t_idx_y};

    const bool valid_for_b {(t_idx_x < K) && (block_b_x_offset + t_idx_y + 3 < N)};

    if (const bool aligned = {((reinterpret_cast<std::uintptr_t>(t_work_b_idx) & 0xF) == 0)}; valid_for_b && aligned) {
        LDG_VEC4_PTX(t_work_b_idx, t_buffer[0], t_buffer[1], t_buffer[2], t_buffer[3]);
    } else {
        const std::size_t g_x {block_b_x_offset+t_idx_y}, g_y {t_idx_x};
        #pragma unroll
        for (int i {}; i<4; ++i) {
            LDG_GUARDED_MOV0_PTX(t_work_b_idx+i, t_buffer[i], g_x+i<N && g_y<K);
        }
    }
    STS_VEC4_PTX(t_buffer[0], t_buffer[1], t_buffer[2], t_buffer[3], __cvta_generic_to_shared(t_smem_b_ptr));
    STG_VEC4_PTX(out_B+t_idx_x*N_+t_idx_y, t_buffer[0], t_buffer[1], t_buffer[2], t_buffer[3]);

    __syncthreads();

}
