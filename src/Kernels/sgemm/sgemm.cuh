#pragma once

namespace LBLAS {
    namespace kernel__ {
        __global__ void lblasSgemm__128x128x8(const float* __restrict__ A,
                                      const float* __restrict__ B,
                                      float* __restrict__ C,
                                      float* __restrict__ out_A, float* __restrict__ out_B,
                                      int M, int N, int K);
    }
}