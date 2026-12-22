#pragma once

#define LDG_GUARDED_MOV0_PTX(ptr, reg, guard) \
{              \
    asm volatile (       \
      ".reg .pred p;\n\t"    \
      "setp.ne.u32 p, %1, 0;\n\t" \
      "@!p mov.b32 %0, 0;\n\t" \
      "@p ld.global.f32 %0, [%2];\n\t" \
      :"=f"(reg):"r"(guard), "l"(ptr) \
    );    \
}

