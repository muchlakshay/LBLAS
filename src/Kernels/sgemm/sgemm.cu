#include <cstdint>
#include "sgemm.cuh"
#include "../helper_macros.h"
#include <cstdio>
#include <cuda/std/utility>
#include <cuda/std/cmath>

#define M_ 128
#define N_ 128
#define K_ 8
#define SMEM_A_PADDING 4

using uint = std::uint32_t;

__device__ __forceinline__ bool is_16byte_aligned(const float* adrr) {
    return (reinterpret_cast<std::uintptr_t>(adrr)&0xF) == 0;
}

__global__ void LBLAS::kernel__::lblasSgemm__128x128x8(const float* __restrict__ A, const float* __restrict__ B,
    float* __restrict__ C, float* __restrict__ out_A, float* __restrict__ out_B, int M, int N, int K) {

    constexpr int block_a_size {(M_+SMEM_A_PADDING) * K_};
    constexpr int block_b_size {N_ * K_};
    __shared__ __align__(16) float smem_block_a[2*block_a_size];
    __shared__ __align__(16) float smem_block_b[2*block_b_size];

    const std::size_t block_a_y_offset {blockIdx.y*M_};
    uint t_idx_x {threadIdx.x%K_};
    uint t_idx_y {(threadIdx.x/K_)*4};
    const float* t_work_a_idx {A+(block_a_y_offset*K)+(t_idx_y*K+t_idx_x)};
    float t_a_buffer[4];
    float* t_smem_a_ptr {smem_block_a+t_idx_x*(M_+SMEM_A_PADDING)+t_idx_y};
    float* t_smem_a_ptr2 {t_smem_a_ptr+block_a_size};

    #pragma unroll
    for (int i {}; i<4; ++i) {
        const std::size_t g_y {block_a_y_offset+i+t_idx_y}, g_x{t_idx_x};
        LDG_GUARDED_MOV0_PTX(t_work_a_idx+(i*K), t_a_buffer[i], g_x<K && g_y<M);
    }
    STS_VEC4_PTX(t_a_buffer[0], t_a_buffer[1], t_a_buffer[2], t_a_buffer[3], __cvta_generic_to_shared(t_smem_a_ptr));
    STG_VEC4_PTX(out_A+t_idx_x*(M_+SMEM_A_PADDING)+t_idx_y, t_a_buffer[0], t_a_buffer[1], t_a_buffer[2], t_a_buffer[3]);

    const std::size_t block_b_x_offset {blockIdx.x*N_};
    const float* t_work_b_idx {B+block_b_x_offset+t_idx_x*N+t_idx_y};
    float* t_smem_b_ptr {smem_block_b+t_idx_x*N_+t_idx_y};
    float* t_smem_b_ptr2 {t_smem_b_ptr+block_b_size};
    float t_b_buffer[4];

    bool valid_for_b {(t_idx_x < K) && (block_b_x_offset + t_idx_y + 3 < N)};
    bool aligned {is_16byte_aligned(t_work_b_idx)};

    const std::size_t g_x_b {block_b_x_offset+t_idx_y};
    if (valid_for_b && aligned) {
        LDG_VEC4_PTX(t_work_b_idx, t_b_buffer[0], t_b_buffer[1], t_b_buffer[2], t_b_buffer[3]);
    } else {
        const std::size_t g_y {t_idx_x};
        #pragma unroll
        for (int i {}; i<4; ++i) {
            LDG_GUARDED_MOV0_PTX(t_work_b_idx+i, t_b_buffer[i], g_x_b+i<N && g_y<K);
        }
    }
    STS_VEC4_PTX(t_b_buffer[0], t_b_buffer[1], t_b_buffer[2], t_b_buffer[3], __cvta_generic_to_shared(t_smem_b_ptr));
    STG_VEC4_PTX(out_B+t_idx_x*N_+t_idx_y, t_b_buffer[0], t_b_buffer[1], t_b_buffer[2], t_b_buffer[3]);

    __syncthreads();

    for (int block {1}; block<cuda::std::ceil(K/K_); ++block) {
        t_work_a_idx += K_;
        t_work_b_idx += N*K_;

        #pragma unroll
        for (int i {}; i<4; ++i) {
            const std::size_t g_y {block_a_y_offset+i+t_idx_y}, g_x{t_idx_x+block*K_};
            LDG_GUARDED_MOV0_PTX(t_work_a_idx+(i*K), t_a_buffer[i], g_x<K && g_y<M);
        }
        STS_VEC4_PTX(t_a_buffer[0], t_a_buffer[1], t_a_buffer[2], t_a_buffer[3], __cvta_generic_to_shared(t_smem_a_ptr2));
        // STG_VEC4_PTX(out_A+t_idx_x*(M_+SMEM_A_PADDING)+t_idx_y, t_a_buffer[0], t_a_buffer[1], t_a_buffer[2], t_a_buffer[3]);

        valid_for_b = (t_idx_x+K_*block < K) && (block_b_x_offset + t_idx_y + 3 < N );
        aligned = is_16byte_aligned(t_work_b_idx);

        if (valid_for_b && aligned) LDG_VEC4_PTX(t_work_b_idx, t_b_buffer[0], t_b_buffer[1], t_b_buffer[2], t_b_buffer[3]);
        else {
            const std::size_t g_y {t_idx_x+block*K_};
            #pragma unroll
            for (int i {}; i<4; ++i) {
                LDG_GUARDED_MOV0_PTX(t_work_b_idx+i, t_b_buffer[i], g_x_b+i<N && g_y<K);
            }
        }

        STS_VEC4_PTX(t_b_buffer[0], t_b_buffer[1], t_b_buffer[2], t_b_buffer[3], __cvta_generic_to_shared(t_smem_b_ptr2));
        // STG_VEC4_PTX(out_B+t_idx_x*N_+t_idx_y, t_b_buffer[0], t_b_buffer[1], t_b_buffer[2], t_b_buffer[3]);

        cuda::std::swap(t_smem_a_ptr, t_smem_a_ptr2);
        cuda::std::swap(t_smem_b_ptr, t_smem_b_ptr2);
    }
}