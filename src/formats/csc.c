/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include <string.h>
#include "rv_sparse_formats.h"
#include "../core/alloc.h"

rvsp_status_t rvsp_csr_transpose(const rvsp_csr_matrix_t *A, rvsp_csr_matrix_t *T)
{
    if (!A || !T) return RVSP_ERROR_NULL_POINTER;
    if (A == T) return RVSP_ERROR_INVALID_ARGUMENT;
    rvsp_status_t status = rvsp_csr_validate_canonical(A);
    if (status != RVSP_SUCCESS) return status;
    size_t size = rvsp_dtype_size(A->dtype);
    rvsp_csr_matrix_t out = {A->cols, A->rows, A->nnz,
        rvsp_alloc_array((size_t)A->cols + 1, sizeof(int32_t)),
        rvsp_alloc_array((size_t)A->nnz, sizeof(int32_t)),
        rvsp_alloc_array((size_t)A->nnz, size), A->dtype, RVSP_FORMAT_CSR, 1};
    int32_t *next = rvsp_alloc_array((size_t)A->cols, sizeof(int32_t));
    if (!next || !out.row_ptr || !out.col_idx || !out.values) {
        free(next); rvsp_csr_destroy(&out); return RVSP_ERROR_ALLOCATION_FAILED;
    }
    memset(out.row_ptr, 0, ((size_t)A->cols + 1) * sizeof(int32_t));
    for (int32_t p = 0; p < A->nnz; ++p) ++out.row_ptr[A->col_idx[p] + 1];
    for (int32_t c = 0; c < A->cols; ++c) {
        out.row_ptr[c + 1] += out.row_ptr[c]; next[c] = out.row_ptr[c];
    }
    for (int32_t r = 0; r < A->rows; ++r)
        for (int32_t p = A->row_ptr[r]; p < A->row_ptr[r + 1]; ++p) {
            int32_t dst = next[A->col_idx[p]]++;
            out.col_idx[dst] = r;
            memcpy((unsigned char *)out.values + (size_t)dst * size,
                   (const unsigned char *)A->values + (size_t)p * size, size);
        }
    free(next); *T = out;
    return RVSP_SUCCESS;
}
rvsp_status_t rvsp_csr_to_csc(const rvsp_csr_matrix_t *A, rvsp_csc_matrix_t *C)
{
    if (!C) return RVSP_ERROR_NULL_POINTER;
    rvsp_csr_matrix_t t;
    rvsp_status_t status = rvsp_csr_transpose(A, &t);
    if (status != RVSP_SUCCESS) return status;
    *C = (rvsp_csc_matrix_t){A->rows, A->cols, A->nnz,
        t.row_ptr, t.col_idx, t.values, A->dtype, 1};
    return RVSP_SUCCESS;
}
static rvsp_csr_matrix_t transpose_view(const rvsp_csc_matrix_t *A)
{
    return (rvsp_csr_matrix_t){A->cols, A->rows, A->nnz, A->col_ptr,
        A->row_idx, A->values, A->dtype, RVSP_FORMAT_CSR, 0};
}
rvsp_status_t rvsp_csc_validate(const rvsp_csc_matrix_t *A)
{
    if (!A) return RVSP_ERROR_NULL_POINTER;
    rvsp_csr_matrix_t view = transpose_view(A);
    return rvsp_csr_validate_canonical(&view);
}
rvsp_status_t rvsp_csc_to_csr(const rvsp_csc_matrix_t *A, rvsp_csr_matrix_t *C)
{
    if (!A || !C) return RVSP_ERROR_NULL_POINTER;
    rvsp_csr_matrix_t view = transpose_view(A);
    return rvsp_csr_transpose(&view, C);
}
void rvsp_csc_destroy(rvsp_csc_matrix_t *A)
{
    if (!A) return;
    if (A->owns_data) { free(A->col_ptr); free(A->row_idx); free(A->values); }
    memset(A, 0, sizeof(*A));
}
