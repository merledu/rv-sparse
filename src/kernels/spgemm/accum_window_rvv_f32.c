/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only
 * Independent bounded-offset RVV window executor; no imported source. */
#include "../../core/kernel_registry.h"
#if !defined(__riscv_vector)
#error "Window RVV kernel requires standard V"
#endif
#include <riscv_vector.h>
static inline void window_span(float scale, int32_t begin, int32_t end,
    const int32_t *columns, const float *values, int32_t base, float *acc)
{
    if (end - begin < 8) {
        for (int32_t p = begin; p < end; ++p) acc[columns[p] - base] += scale * values[p];
        return;
    }
    int contiguous = columns[end - 1] - columns[begin] == end - begin - 1;
    for (int32_t p = begin; p < end;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(end - p));
        vfloat32m1_t vb = __riscv_vle32_v_f32m1(values + p, vl);
        if (contiguous) {
            float *dst = acc + (columns[p] - base);
            vfloat32m1_t vc = __riscv_vle32_v_f32m1(dst, vl);
            vc = __riscv_vfmacc_vf_f32m1(vc, scale, vb, vl);
            __riscv_vse32_v_f32m1(dst, vc, vl);
        } else {
            /* Canonical B spans have distinct indices. Rebase BEFORE shifting:
             * the local offset is <=4095*4 even for global columns near INT32_MAX.
             * No ei64 vector or large global accumulator is required here. */
            vuint32m1_t offset = __riscv_vle32_v_u32m1((const uint32_t *)(columns + p), vl);
            offset = __riscv_vsub_vx_u32m1(offset, (uint32_t)base, vl);
            offset = __riscv_vsll_vx_u32m1(offset, 2, vl);
            vfloat32m1_t vc = __riscv_vluxei32_v_f32m1(acc, offset, vl);
            vc = __riscv_vfmacc_vf_f32m1(vc, scale, vb, vl);
            __riscv_vsuxei32_v_f32m1(acc, offset, vc, vl);
        }
        p += (int32_t)vl;
    }
}
#define RVSP_WINDOW_NAME rvsp_window_rvv_numeric_f32
#include "window_core_f32.inc"
