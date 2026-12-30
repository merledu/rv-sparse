/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only
 * Additive VLA hybrid: full contiguous rows, scalar short rows, indexed others.
 * Each source instantiates one fixed LMUL so a span never changes vtype. */
#include "rvsp_common.h"
#if !defined(__riscv_vector)
#error "VLA kernels require the standard RISC-V V extension"
#endif
#include <riscv_vector.h>

#define VLA_CAT_(a,b) a##b
#define VLA_CAT(a,b) VLA_CAT_(a,b)
#define VLA_INTR_(op,type) __riscv_##op##_##type
#define VLA_INTR(op,type) VLA_INTR_(op,type)
#define VLA_F VLA_CAT(f32m,RVSP_VLA_LMUL)
#define VLA_U VLA_CAT(u32m,RVSP_VLA_LMUL)
#define VLA_W VLA_CAT(u64m,RVSP_VLA_WIDE_LMUL)
#define VLA_FT VLA_CAT(VLA_CAT(vfloat32m,RVSP_VLA_LMUL),_t)
#define VLA_UT VLA_CAT(VLA_CAT(vuint32m,RVSP_VLA_LMUL),_t)
#define VLA_WT VLA_CAT(VLA_CAT(vuint64m,RVSP_VLA_WIDE_LMUL),_t)
#define VLA_VL_ __riscv_vsetvl_e32m
#define VLA_VL VLA_CAT(VLA_VL_,RVSP_VLA_LMUL)

#ifndef RVSP_VLA_MIN
#define RVSP_VLA_MIN 8
#endif
#if RVSP_VLA_MIN < 1
#error "RVSP_VLA_MIN must be positive"
#endif

static inline void rvsp_accum_row(float a, int32_t n,
    const int32_t *RVSP_RESTRICT idx, const float *RVSP_RESTRICT val,
    float *RVSP_RESTRICT acc)
{
    if (n < RVSP_VLA_MIN) {
        for (int32_t p = 0; p < n; ++p)
            acc[idx[p]] += a * val[p];
        return;
    }

    /* In canonical CSR, distinct sorted integer endpoints prove that ALL
     * columns in the row are contiguous. No per-element run scan is needed. */
    const int contiguous = idx[n - 1] - idx[0] == n - 1;
    const int wide = (uint32_t)idx[n - 1] > UINT32_MAX / sizeof(float);
    for (int32_t p = 0; p < n;) {
        const size_t vl = VLA_VL((size_t)(n - p));
        const VLA_FT vb = VLA_INTR(vle32_v,VLA_F)(val + p, vl);
        if (contiguous) {
            float *dst = acc + (size_t)idx[0] + (size_t)p;
            VLA_FT vc = VLA_INTR(vle32_v,VLA_F)(dst, vl);
            vc = VLA_INTR(vfmacc_vf,VLA_F)(vc, a, vb, vl);
            VLA_INTR(vse32_v,VLA_F)(dst, vc, vl);
        } else {
            /* Unique canonical columns make lane updates independent. Byte
             * offsets are unsigned; ei64 preserves the full int32 index range
             * on RV64 instead of wrapping at a 4 GiB accumulator boundary. */
            const VLA_UT vi = VLA_INTR(vle32_v,VLA_U)((const uint32_t *)(idx + p), vl);
            if (!wide) {
                const VLA_UT off = VLA_INTR(vsll_vx,VLA_U)(vi, 2, vl);
                VLA_FT vc = VLA_INTR(vluxei32_v,VLA_F)(acc, off, vl);
                vc = VLA_INTR(vfmacc_vf,VLA_F)(vc, a, vb, vl);
                VLA_INTR(vsuxei32_v,VLA_F)(acc, off, vc, vl);
            } else {
                VLA_WT off = VLA_INTR(vzext_vf2,VLA_W)(vi, vl);
                off = VLA_INTR(vsll_vx,VLA_W)(off, 2, vl);
                VLA_FT vc = VLA_INTR(vluxei64_v,VLA_F)(acc, off, vl);
                vc = VLA_INTR(vfmacc_vf,VLA_F)(vc, a, vb, vl);
                VLA_INTR(vsuxei64_v,VLA_F)(acc, off, vc, vl);
            }
        }
        p += (int32_t)vl; /* Always advance by actual VL, including tails. */
    }
}
#include "gustavson_core_f32.inc"
