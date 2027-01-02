#include <cstdint>
#include "sgemm.cuh"
#include "../helper_macros.cuh"
#include <cstdio>
#include <cuda/std/utility>
#include <cuda/std/cmath>

using uint = std::uint32_t;

__device__ __forceinline__ bool is_16byte_aligned(const float* adrr) {
    return (reinterpret_cast<std::uintptr_t>(adrr)&0xF) == 0;
}

__global__ __launch_bounds__(256, 2) void LBLAS::kernel__::lblasSgemm__128x128x8(const float* __restrict__ A, const float* __restrict__ B,
    float* __restrict__ C, float* __restrict__ out_A, float* __restrict__ out_B, int M, int N, int K) {

    constexpr uint M_ {128};
    constexpr uint N_ {128};
    constexpr uint K_ {8};
    constexpr uint SMEM_A_PADDING {4};

    constexpr uint  block_a_ld {M_+SMEM_A_PADDING};
    constexpr uint block_a_size {block_a_ld * K_};
    constexpr uint block_b_size {N_ * K_};

    __shared__ __align__(16) float smem[2*(block_a_size+block_b_size)];
    float* smem_block_a {smem};
    float* smem_block_b {smem+2*block_a_size};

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
    STS_VEC4_PTX(__cvta_generic_to_shared(t_smem_a_ptr), t_a_buffer[0], t_a_buffer[1], t_a_buffer[2], t_a_buffer[3]);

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
    STS_VEC4_PTX(__cvta_generic_to_shared(t_smem_b_ptr), t_b_buffer[0], t_b_buffer[1], t_b_buffer[2], t_b_buffer[3]);

    __syncthreads();

    float accumulator[8][8]={};
    float frag_a[2][8]={};
    float frag_b[2][8]={};

    uint lane {threadIdx.x%32};
    uint lane_x {2 * (lane / 8) + (lane % 2)}; uint lane_y {(lane / 2) % 4};

    uint warp_id {threadIdx.x/32};
    uint warp_x {(warp_id%2)*64}; uint warp_y {(warp_id/2)*32};

    uint row_base {warp_y+4*lane_y}; uint col_base {warp_x+4*lane_x};
    uint block_a_start {4*lane_y+warp_y}; uint block_b_start {4*lane_x+warp_x};

    float* block_a_ptr {smem_block_a+block_a_start}; float* block_a_ptr2 {smem_block_a+block_a_size+block_a_start};
    float* block_b_ptr {smem_block_b+block_b_start}; float* block_b_ptr2 {smem_block_b+block_b_size+block_b_start};

    LDS_VEC4_PTX(__cvta_generic_to_shared(block_a_ptr),    frag_a[0][0], frag_a[0][1], frag_a[0][2], frag_a[0][3]);
    LDS_VEC4_PTX(__cvta_generic_to_shared(block_a_ptr+16), frag_a[0][4], frag_a[0][5], frag_a[0][6], frag_a[0][7]);

    LDS_VEC4_PTX(__cvta_generic_to_shared(block_b_ptr),    frag_b[0][0], frag_b[0][1], frag_b[0][2], frag_b[0][3]);
    LDS_VEC4_PTX(__cvta_generic_to_shared(block_b_ptr+32), frag_b[0][4], frag_b[0][5], frag_b[0][6], frag_b[0][7]);

    for (int block {1}; block<(K+K_-1)/K_; ++block) {
        t_work_a_idx += K_;
        t_work_b_idx += N*K_;

        #pragma unroll
        for (int i {}; i<4; ++i) {
            const std::size_t g_y {block_a_y_offset+i+t_idx_y}, g_x{t_idx_x+block*K_};
            LDG_GUARDED_MOV0_PTX(t_work_a_idx+(i*K), t_a_buffer[i], g_x<K && g_y<M);
        }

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

        #pragma unroll
        for (uint warp_k{1}; warp_k<K_; ++warp_k) {
            uint frag_idx {(warp_k-1)&1};
            uint prefetch_frag_idx {(warp_k)&1};

            LDS_VEC4_PTX(__cvta_generic_to_shared(block_a_ptr+warp_k*block_a_ld),
                frag_a[prefetch_frag_idx][0], frag_a[prefetch_frag_idx][1], frag_a[prefetch_frag_idx][2], frag_a[prefetch_frag_idx][3]);

            LDS_VEC4_PTX(__cvta_generic_to_shared(block_a_ptr+(16+warp_k*block_a_ld)),
                frag_a[prefetch_frag_idx][4], frag_a[prefetch_frag_idx][5], frag_a[prefetch_frag_idx][6], frag_a[prefetch_frag_idx][7]);

            LDS_VEC4_PTX(__cvta_generic_to_shared(block_b_ptr+warp_k*N_),
                frag_b[prefetch_frag_idx][0], frag_b[prefetch_frag_idx][1], frag_b[prefetch_frag_idx][2], frag_b[prefetch_frag_idx][3]);

            LDS_VEC4_PTX(__cvta_generic_to_shared(block_b_ptr+(32+warp_k*N_)),
                frag_b[prefetch_frag_idx][4], frag_b[prefetch_frag_idx][5], frag_b[prefetch_frag_idx][6], frag_b[prefetch_frag_idx][7]);

            #pragma unroll
            for (int i {}; i<K_; ++i) {
                #pragma unroll
                for (int j {}; j<K_; ++j) accumulator[i][j]+=frag_a[frag_idx][i]*frag_b[frag_idx][j];
            }
        }
        #pragma unroll
        for (int i {}; i<K_; ++i) {
        #pragma unroll
            for (int j {}; j<K_; ++j) accumulator[i][j]+=frag_a[1][i]*frag_b[1][j];
        }

        STS_VEC4_PTX(__cvta_generic_to_shared(t_smem_a_ptr2), t_a_buffer[0], t_a_buffer[1], t_a_buffer[2], t_a_buffer[3]);
        STS_VEC4_PTX( __cvta_generic_to_shared(t_smem_b_ptr2), t_b_buffer[0], t_b_buffer[1], t_b_buffer[2], t_b_buffer[3]);

        cuda::std::swap(t_smem_a_ptr, t_smem_a_ptr2); cuda::std::swap(t_smem_b_ptr, t_smem_b_ptr2);
        cuda::std::swap(block_a_ptr, block_a_ptr2);   cuda::std::swap(block_b_ptr, block_b_ptr2);

        __syncthreads();

        LDS_VEC4_PTX(__cvta_generic_to_shared(block_a_ptr),    frag_a[0][0], frag_a[0][1], frag_a[0][2], frag_a[0][3]);
        LDS_VEC4_PTX(__cvta_generic_to_shared(block_a_ptr+16), frag_a[0][4], frag_a[0][5], frag_a[0][6], frag_a[0][7]);

        LDS_VEC4_PTX(__cvta_generic_to_shared(block_b_ptr),    frag_b[0][0], frag_b[0][1], frag_b[0][2], frag_b[0][3]);
        LDS_VEC4_PTX(__cvta_generic_to_shared(block_b_ptr+32), frag_b[0][4], frag_b[0][5], frag_b[0][6], frag_b[0][7]);
    }

    #pragma unroll
    for (uint warp_k{1}; warp_k<K_; ++warp_k) {
        uint frag_idx {(warp_k-1)&1};
        uint prefetch_frag_idx {warp_k&1};

        LDS_VEC4_PTX(__cvta_generic_to_shared(block_a_ptr+warp_k*block_a_ld),
            frag_a[prefetch_frag_idx][0], frag_a[prefetch_frag_idx][1], frag_a[prefetch_frag_idx][2], frag_a[prefetch_frag_idx][3]);

        LDS_VEC4_PTX(__cvta_generic_to_shared(block_a_ptr+(16+warp_k*block_a_ld)),
            frag_a[prefetch_frag_idx][4], frag_a[prefetch_frag_idx][5], frag_a[prefetch_frag_idx][6], frag_a[prefetch_frag_idx][7]);

        LDS_VEC4_PTX(__cvta_generic_to_shared(block_b_ptr+warp_k*N_),
            frag_b[prefetch_frag_idx][0], frag_b[prefetch_frag_idx][1], frag_b[prefetch_frag_idx][2], frag_b[prefetch_frag_idx][3]);

        LDS_VEC4_PTX(__cvta_generic_to_shared(block_b_ptr+(32+warp_k*N_)),
            frag_b[prefetch_frag_idx][4], frag_b[prefetch_frag_idx][5], frag_b[prefetch_frag_idx][6], frag_b[prefetch_frag_idx][7]);

        #pragma unroll
        for (uint i {}; i<K_; ++i) {
        #pragma unroll
            for (uint j {}; j<K_; ++j) accumulator[i][j]+=frag_a[frag_idx][i]*frag_b[frag_idx][j];
        }
    }
    #pragma unroll
    for (uint i {}; i<K_; ++i) {
    #pragma unroll
        for (uint j {}; j<K_; ++j) accumulator[i][j]+=frag_a[1][i]*frag_b[1][j];
    }

    uint warp_smem_c_idx {warp_id*512};
    uint t_smem_c_idx {warp_smem_c_idx+lane_y*4*32+lane_x*4};
    uint warp_c_x {blockIdx.x*N_+warp_x};
    uint warp_c_y {blockIdx.y*M_+warp_y};

    #pragma unroll
    for (uint i {}; i<2; ++i) {
        uint sub_block_idx_y {warp_c_y+i*16};
        #pragma unroll
        for (uint j {}; j<2; ++j) {
            __syncthreads();
            #pragma unroll
            for (uint m {}; m<4; ++m) {
                float a = 1;
                STS_VEC4_PTX(__cvta_generic_to_shared(smem+(t_smem_c_idx+m*32)),
                accumulator[i*4+m][j*4], accumulator[i*4+m][j*4+1], accumulator[i*4+m][j*4+2], accumulator[i*4+m][j*4+3]);
            }
            __syncthreads();

            uint sub_block_idx_x {warp_c_x+lane+j*32};

            #pragma unroll
            for (uint m{}; m<16; ++m) {
                bool guard {sub_block_idx_y+m<M && sub_block_idx_x<N};
                STG_SCALAR_GUARDED_PTX(C+(sub_block_idx_y+m)*N+sub_block_idx_x, smem[warp_smem_c_idx+lane+m*32], guard);
            }
        }
    }
}