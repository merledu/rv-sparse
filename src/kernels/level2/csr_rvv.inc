/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only
 * VLA CSR SpMV and register-resident dense RHS tiles for SpMM. */
#include "ops_internal.h"
#if !defined(__riscv_vector)
#error "RVV operations require the V extension"
#endif
#include <riscv_vector.h>
#define VOP_(op,type) __riscv_##op##_##type
#define VOP(op,type) VOP_(op,type)

void RVSP_MV_FN(const rvsp_csr_matrix_t *a, const RVSP_VALUE *x, RVSP_VALUE *y)
{
    const RVSP_VALUE *values = a->values;
    const int wide = (uint32_t)(a->cols > 0 ? a->cols - 1 : 0) > (UINT32_MAX >> RVSP_SHIFT);
    for (int32_t r = 0; r < a->rows; ++r) {
        RVSP_VALUE sum = 0;
        for (int32_t p = a->row_ptr[r]; p < a->row_ptr[r + 1];) {
            size_t vl = RVSP_SET_VL((size_t)(a->row_ptr[r + 1] - p));
            RVSP_VEC_T va = VOP(RVSP_LOAD,RVSP_VEC)(values + p, vl);
            RVSP_IDX_T vi = VOP(vle32_v,RVSP_IDX)((const uint32_t *)(a->col_idx + p), vl);
            RVSP_VEC_T vx;
            if (!wide) {
                vi = VOP(vsll_vx,RVSP_IDX)(vi, RVSP_SHIFT, vl);
                vx = VOP(vluxei32_v,RVSP_VEC)(x, vi, vl);
            } else {
                RVSP_WIDE_T off = VOP(vzext_vf2,RVSP_WIDE)(vi, vl);
                off = VOP(vsll_vx,RVSP_WIDE)(off, RVSP_SHIFT, vl);
                vx = VOP(vluxei64_v,RVSP_VEC)(x, off, vl);
            }
            RVSP_VEC_T product = VOP(vfmul_vv,RVSP_VEC)(va, vx, vl);
            RVSP_RED_T seed = VOP(vfmv_v_f,RVSP_RED)(sum, 1);
            RVSP_RED_T reduced = VOP(vfredusum_vs,RVSP_REDUCTION)(product, seed, vl);
            sum = VOP(vfmv_f_s,RVSP_EXTRACT)(reduced);
            p += (int32_t)vl;
        }
        y[r] = sum;
    }
}

void RVSP_MM_FN(const rvsp_csr_matrix_t *a, const RVSP_VALUE *b, size_t ldb,
                int32_t nrhs, RVSP_VALUE *c, size_t ldc)
{
    const RVSP_VALUE *values = a->values;
    for (int32_t r = 0; r < a->rows; ++r)
        for (int32_t j = 0; j < nrhs;) {
            const size_t vl = RVSP_SET_VL((size_t)(nrhs - j));
            RVSP_VEC_T accum = VOP(vfmv_v_f,RVSP_VEC)(0, vl);
            /* Keep the output tile in registers through the entire sparse
             * row. B loads and the single final C store are unit stride. */
            for (int32_t p = a->row_ptr[r]; p < a->row_ptr[r + 1]; ++p) {
                const RVSP_VALUE *row = b + (size_t)a->col_idx[p] * ldb + j;
                RVSP_VEC_T dense = VOP(RVSP_LOAD,RVSP_VEC)(row, vl);
                accum = VOP(vfmacc_vf,RVSP_VEC)(accum, values[p], dense, vl);
            }
            VOP(RVSP_STORE,RVSP_VEC)(c + (size_t)r * ldc + j, accum, vl);
            j += (int32_t)vl;
        }
}
