/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include <string.h>
#include "rv_sparse_formats.h"
#include "../core/alloc.h"

typedef struct { int32_t row, col, ordinal; } coo_key;
static int compare_key(const void *lhs, const void *rhs)
{
    const coo_key *a = lhs, *b = rhs;
    if (a->row != b->row) return (a->row > b->row) - (a->row < b->row);
    if (a->col != b->col) return (a->col > b->col) - (a->col < b->col);
    return (a->ordinal > b->ordinal) - (a->ordinal < b->ordinal);
}

rvsp_status_t rvsp_coo_to_csr(int32_t rows, int32_t cols, int32_t nnz,
    const int32_t *ri, const int32_t *ci, const void *values,
    rvsp_dtype_t dtype, rvsp_csr_matrix_t *C)
{
    if (!C || (nnz > 0 && (!ri || !ci || !values))) return RVSP_ERROR_NULL_POINTER;
    if (rows < 0 || cols < 0 || nnz < 0) return RVSP_ERROR_INVALID_ARGUMENT;
    if (dtype != RVSP_DTYPE_FP32 && dtype != RVSP_DTYPE_FP64)
        return RVSP_ERROR_UNSUPPORTED_DTYPE;
    for (int32_t p = 0; p < nnz; ++p)
        if (ri[p] < 0 || ri[p] >= rows || ci[p] < 0 || ci[p] >= cols)
            return RVSP_ERROR_INVALID_CSR;
    coo_key *keys = rvsp_alloc_array((size_t)nnz, sizeof(*keys));
    rvsp_csr_matrix_t out = {rows, cols, 0,
        rvsp_alloc_array((size_t)rows + 1, sizeof(int32_t)),
        rvsp_alloc_array((size_t)nnz, sizeof(int32_t)),
        rvsp_alloc_array((size_t)nnz, rvsp_dtype_size(dtype)), dtype, RVSP_FORMAT_CSR, 1};
    if (!keys || !out.row_ptr || !out.col_idx || !out.values) {
        free(keys); rvsp_csr_destroy(&out); return RVSP_ERROR_ALLOCATION_FAILED;
    }
    memset(out.row_ptr, 0, ((size_t)rows + 1) * sizeof(int32_t));
    for (int32_t p = 0; p < nnz; ++p) keys[p] = (coo_key){ri[p], ci[p], p};
    qsort(keys, (size_t)nnz, sizeof(*keys), compare_key);
    for (int32_t p = 0; p < nnz;) {
        int32_t end = p + 1;
        while (end < nnz && keys[end].row == keys[p].row && keys[end].col == keys[p].col) ++end;
        if (dtype == RVSP_DTYPE_FP32) {
            float sum = ((const float *)values)[keys[p].ordinal];
            for (int32_t j = p + 1; j < end; ++j) sum += ((const float *)values)[keys[j].ordinal];
            ((float *)out.values)[out.nnz] = sum;
        } else {
            double sum = ((const double *)values)[keys[p].ordinal];
            for (int32_t j = p + 1; j < end; ++j) sum += ((const double *)values)[keys[j].ordinal];
            ((double *)out.values)[out.nnz] = sum;
        }
        out.col_idx[out.nnz++] = keys[p].col;
        ++out.row_ptr[keys[p].row + 1];
        p = end;
    }
    for (int32_t r = 0; r < rows; ++r) out.row_ptr[r + 1] += out.row_ptr[r];
    free(keys); *C = out;
    return RVSP_SUCCESS;
}

rvsp_status_t rvsp_coo_to_csc(int32_t rows, int32_t cols, int32_t nnz,
    const int32_t *ri, const int32_t *ci, const void *values,
    rvsp_dtype_t dtype, rvsp_csc_matrix_t *C)
{
    if (!C) return RVSP_ERROR_NULL_POINTER;
    rvsp_csr_matrix_t transposed;
    rvsp_status_t status = rvsp_coo_to_csr(cols, rows, nnz, ci, ri, values, dtype, &transposed);
    if (status != RVSP_SUCCESS) return status;
    *C = (rvsp_csc_matrix_t){rows, cols, transposed.nnz, transposed.row_ptr,
        transposed.col_idx, transposed.values, dtype, 1};
    return RVSP_SUCCESS;
}
