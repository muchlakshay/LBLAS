#pragma once
#include <cstdint>

#define LDG_GUARDED_MOV0_PTX(ptr, reg, guard) \
do{              \
    std::uint32_t __g {static_cast<std::uint32_t>(guard)}; \
    asm volatile (       \
      "{\n\t" \
      ".reg .pred p;\n\t"    \
      "setp.ne.u32 p, %1, 0;\n\t" \
      "@!p mov.b32 %0, 0;\n\t" \
      "@p ld.global.f32 %0, [%2];\n\t" \
      "}\n\t" \
      :"=f"(reg):"r"(__g), "l"(ptr) \
    );    \
} while(0)



