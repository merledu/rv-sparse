/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only
 * Explicit standard-RVV schedule. Independent experiment, not a replacement
 * for the intrinsics implementation. Requires GCC/Clang GNU extended asm. */
#include "../../core/kernel_registry.h"
#if !defined(__riscv_vector) || !defined(__riscv_xlen) || __riscv_xlen != 64
#error "Window asm kernel requires RV64 with standard V"
#endif
/* Keep the asm in a real ABI call. VL/vtype and vector registers are caller
 * saved: the compiler must re-establish vector state in the driver after the
 * call. Mixing unmodelled vtype changes into an inlined intrinsic loop would
 * otherwise let compiler vsetvli elimination rely on stale state. There are no
 * compiler intrinsics or vector operations on this helper's asm path. */
static __attribute__((noinline)) void window_span(float scale, int32_t begin, int32_t end,
    const int32_t *columns, const float *values, int32_t base, float *acc)
{
    if (end - begin < 8) {
        for (int32_t p = begin; p < end; ++p) acc[columns[p] - base] += scale * values[p];
        return;
    }
    const int contiguous = columns[end - 1] - columns[begin] == end - begin - 1;
    for (int32_t p = begin; p < end;) {
        size_t vl;
        const size_t remaining = (size_t)(end - p);
        if (contiguous) {
            float *dst = acc + (columns[p] - base);
            __asm__ volatile(
                "vsetvli %[vl], %[n], e32, m1, ta, ma\n\t"
                "vle32.v v8, (%[src])\n\t"
                "vle32.v v9, (%[dst])\n\t"
                "vfmacc.vf v9, %[scale], v8\n\t"
                "vse32.v v9, (%[dst])"
                : [vl] "=&r" (vl)
                : [n] "r" (remaining), [src] "r" (values + p), [dst] "r" (dst), [scale] "f" (scale)
                : "v8", "v9", "memory");
        } else {
            /* B indices in this span are unique; all rebased offsets are
             * within 4096 FP32 slots. v10 is distinct from data v8/v9. */
            __asm__ volatile(
                "vsetvli %[vl], %[n], e32, m1, ta, ma\n\t"
                "vle32.v v8, (%[src])\n\t"
                "vle32.v v10, (%[idx])\n\t"
                "vsub.vx v10, v10, %[base]\n\t"
                "vsll.vi v10, v10, 2\n\t"
                "vluxei32.v v9, (%[acc]), v10\n\t"
                "vfmacc.vf v9, %[scale], v8\n\t"
                "vsuxei32.v v9, (%[acc]), v10"
                : [vl] "=&r" (vl)
                : [n] "r" (remaining), [src] "r" (values + p), [idx] "r" (columns + p),
                  [base] "r" ((size_t)base), [acc] "r" (acc), [scale] "f" (scale)
                : "v8", "v9", "v10", "memory");
        }
        p += (int32_t)vl;
    }
}
#define RVSP_WINDOW_NAME rvsp_window_asm_numeric_f32
#include "window_core_f32.inc"
