#pragma once
#include <cstdint>

#define LDS_VEC4_PTX(smem_ptr, reg1, reg2, reg3, reg4) \
do {         \
  std::uint32_t __addr {static_cast<std::uint32_t>(smem_ptr)};\
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" \
        :"=f"(reg1), "=f"(reg2), "=f"(reg3), "=f"(reg4):"r"(__addr)); \
} while (0)

#define LDG_GUARDED_MOV0_PTX(global_ptr, reg, guard) \
do{              \
    std::uint32_t __g {static_cast<std::uint32_t>(guard)}; \
    asm volatile (       \
      "{\n\t" \
      ".reg .pred p;\n\t"    \
      "setp.ne.u32 p, %1, 0;\n\t" \
      "@!p mov.b32 %0, 0;\n\t" \
      "@p ld.global.f32 %0, [%2];\n\t" \
      "}\n\t" \
      :"=f"(reg):"r"(__g), "l"(global_ptr) \
    );    \
} while(0)

#define LDG_VEC4_PTX(global_ptr, reg1, reg2, reg3, reg4) \
do {            \
     asm volatile( \
        "ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" \
        :"=f"(reg1), "=f"(reg2), "=f"(reg3), "=f"(reg4) : "l"(global_ptr) \
    );\
} while (0)

#define STG_VEC4_PTX(global_ptr, reg1, reg2, reg3, reg4) \
do {            \
    asm volatile( \
    "st.global.v4.f32 [%0], {%1, %2, %3, %4};" \
    :: "l"(global_ptr), "f"(reg1), "f"(reg2), "f"(reg3), "f"(reg4) : "memory" \
    );\
} while (0)

#define STS_VEC4_PTX(smem_ptr, reg1, reg2, reg3, reg4) \
do {              \
    std::uint32_t __addr {static_cast<std::uint32_t>(smem_ptr)};   \
    asm volatile(   \
        "st.shared.v4.f32 [%0], {%1, %2, %3, %4};" \
        ::"r"(__addr), "f"(reg1), "f"(reg2), "f"(reg3), "f"(reg4)\
        : "memory" \
    );  \
}  while(0)

#define STS_SCALAR4_ORDERED_PTX(smem_ptr, reg1, reg2, reg3, reg4) \
do {        \
    std::uint32_t __addr {static_cast<std::uint32_t>(smem_ptr)}; \
    asm volatile("st.shared.f32 [%0],  %1;\n\t" \
                "st.shared.f32 [%0+4], %2;\n\t"  \
                "st.shared.f32 [%0+8], %3;\n\t"  \
                "st.shared.f32 [%0+12], %4;\n\t" : \
                :"r"(__addr), "f"(reg1), "f"(reg2), "f"(reg3), "f"(reg4) \
                :"memory"); \
            \
} while (0)

#define STG_SCALAR_GUARDED_PTX(global_ptr, reg, guard)   \
do {              \
    std::uint32_t __g {static_cast<std::uint32_t>(guard)};\
    asm volatile(   \
        "{\n\t" \
        ".reg .pred p;\n\t"\
        "setp.eq.u32 p, %2, 1;\n\t"\
        "@p st.global.f32 [%0], %1;\n\t" \
        "}\n\t" \
        ::"l"(global_ptr), "f"(reg), "r"(__g)\
        : "memory" \
    );  \
}  while(0)
