/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only
 * Independent paired-row sparse-dense experiment; no external source copied. */
#if !defined(__riscv_vector)
#error "Paired-row SpMM requires the V extension"
#endif
#include <riscv_vector.h>
#include "ops_internal.h"
#include "rowpair_internal.h"

void rvsp_spmm_rowpair_rvv_f32(const rvsp_csr_matrix_t *a, const float *b,
    size_t ldb, int32_t nrhs, float *c, size_t ldc)
{
    const float *values = a->values;
    int32_t r = 0;
    while (r < a->rows) {
        const int32_t start = a->row_ptr[r], count = a->row_ptr[r + 1] - start;
        int pair = r < a->rows - 1 && a->row_ptr[r + 2] - a->row_ptr[r + 1] == count;
        const int32_t other = a->row_ptr[r + 1];
        for (int32_t i = 0; pair && i < count; ++i)
            if (a->col_idx[start + i] != a->col_idx[other + i]) pair = 0;
        if (!pair) {
            /* Existing raw executor accepts row pointers with their original
             * absolute offsets into values/indices. This view writes one row. */
            rvsp_csr_matrix_t row = *a;
            row.rows = 1; row.nnz = count; row.row_ptr += r;
            rvsp_spmm_rvv_f32(&row, b, ldb, nrhs, c + (size_t)r * ldc, ldc);
            ++r;
            continue;
        }
        for (int32_t j = 0; j < nrhs;) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(nrhs - j));
            vfloat32m1_t acc0 = __riscv_vfmv_v_f_f32m1(0, vl);
            vfloat32m1_t acc1 = __riscv_vfmv_v_f_f32m1(0, vl);
            /* Same column pattern, independently valued rows. One unit-stride
             * RHS load supplies two accumulator vectors; no cross-row sums. */
            for (int32_t i = 0; i < count; ++i) {
                const float *rhs = b + (size_t)a->col_idx[start + i] * ldb + j;
                const vfloat32m1_t dense = __riscv_vle32_v_f32m1(rhs, vl);
                acc0 = __riscv_vfmacc_vf_f32m1(acc0, values[start + i], dense, vl);
                acc1 = __riscv_vfmacc_vf_f32m1(acc1, values[other + i], dense, vl);
            }
            __riscv_vse32_v_f32m1(c + (size_t)r * ldc + j, acc0, vl);
            __riscv_vse32_v_f32m1(c + ((size_t)r + 1) * ldc + j, acc1, vl);
            j += (int32_t)vl;
        }
        r += 2;
    }
}
