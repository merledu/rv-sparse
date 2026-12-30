/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#ifndef RVSP_SPMM_TILE
#define RVSP_SPMM_TILE 64
#endif
#if RVSP_SPMM_TILE < 1
#error "RVSP_SPMM_TILE must be positive"
#endif
void RVSP_MV_FN(const rvsp_csr_matrix_t *a, const RVSP_VALUE *x, RVSP_VALUE *y)
{
    const RVSP_VALUE *values = a->values;
    for (int32_t r = 0; r < a->rows; ++r) {
        RVSP_VALUE sum = 0;
        for (int32_t p = a->row_ptr[r]; p < a->row_ptr[r + 1]; ++p)
            sum += values[p] * x[a->col_idx[p]];
        y[r] = sum;
    }
}
void RVSP_MM_FN(const rvsp_csr_matrix_t *a, const RVSP_VALUE *b, size_t ldb,
                int32_t nrhs, RVSP_VALUE *c, size_t ldc)
{
    const RVSP_VALUE *values = a->values;
    for (int32_t r = 0; r < a->rows; ++r)
        for (int32_t tile = 0; tile < nrhs;) {
            int32_t end = nrhs - tile > RVSP_SPMM_TILE ? tile + RVSP_SPMM_TILE : nrhs;
            RVSP_VALUE *out = c + (size_t)r * ldc;
            for (int32_t j = tile; j < end; ++j) out[j] = 0;
            for (int32_t p = a->row_ptr[r]; p < a->row_ptr[r + 1]; ++p) {
                const RVSP_VALUE *dense = b + (size_t)a->col_idx[p] * ldb;
                RVSP_VALUE value = values[p];
                for (int32_t j = tile; j < end; ++j) out[j] += value * dense[j];
            }
            tile = end;
        }
}
