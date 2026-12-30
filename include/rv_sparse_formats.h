/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#ifndef RV_SPARSE_FORMATS_H
#define RV_SPARSE_FORMATS_H
#include "rv_sparse.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    int32_t rows, cols, nnz;
    int32_t *col_ptr, *row_idx;
    void *values;
    rvsp_dtype_t dtype;
    int owns_data;
} rvsp_csc_matrix_t;

typedef struct {
    int32_t rows, cols, block_rows, block_cols, nnzb;
    int32_t *row_ptr, *col_idx;
    float *values; /* Row-major dense blocks. */
    uint8_t *present; /* Packed structural bits; NULL means all block entries. */
    size_t value_count;
    int owns_data;
} rvsp_bsr_matrix_t;

rvsp_status_t rvsp_csr_to_bsr(const rvsp_csr_matrix_t *A, int32_t block_rows,
                            int32_t block_cols, rvsp_bsr_matrix_t *B);
rvsp_status_t rvsp_bsr_to_csr(const rvsp_bsr_matrix_t *A, rvsp_csr_matrix_t *C);
rvsp_status_t rvsp_bsr_validate(const rvsp_bsr_matrix_t *A);
void rvsp_bsr_destroy(rvsp_bsr_matrix_t *A);

typedef struct {
    int32_t rows, cols, nnz, slice_height, sigma, nslices;
    size_t *slice_ptr; /* nslices + 1, offsets in padded entries. */
    int32_t *slice_width, *row_ids, *row_nnz;
    int32_t *col_idx; /* Column-major per slice, padding = -1. */
    float *values;
    size_t slot_count;
    int owns_data;
} rvsp_sell_matrix_t;
/* ELL is the single-slice, unpermuted instance of this storage layout. */
typedef rvsp_sell_matrix_t rvsp_ell_matrix_t;
rvsp_status_t rvsp_csr_to_sell(const rvsp_csr_matrix_t *A, int32_t slice_height,
                              int32_t sigma, rvsp_sell_matrix_t *S);
rvsp_status_t rvsp_sell_to_csr(const rvsp_sell_matrix_t *S, rvsp_csr_matrix_t *C);
rvsp_status_t rvsp_sell_validate(const rvsp_sell_matrix_t *S);
void rvsp_sell_destroy(rvsp_sell_matrix_t *S);
rvsp_status_t rvsp_csr_to_ell(const rvsp_csr_matrix_t *A, rvsp_ell_matrix_t *E);

/* Stable duplicate summation in original input order. Stored zeros retained.
 * FP32 and FP64; all returned arrays are owned by C. Output must be vacant. */
rvsp_status_t rvsp_coo_to_csr(int32_t rows, int32_t cols, int32_t nnz,
    const int32_t *row_idx, const int32_t *col_idx, const void *values,
    rvsp_dtype_t dtype, rvsp_csr_matrix_t *C);
rvsp_status_t rvsp_coo_to_csc(int32_t rows, int32_t cols, int32_t nnz,
    const int32_t *row_idx, const int32_t *col_idx, const void *values,
    rvsp_dtype_t dtype, rvsp_csc_matrix_t *C);
rvsp_status_t rvsp_csr_transpose(const rvsp_csr_matrix_t *A, rvsp_csr_matrix_t *T);
rvsp_status_t rvsp_csr_to_csc(const rvsp_csr_matrix_t *A, rvsp_csc_matrix_t *C);
rvsp_status_t rvsp_csc_to_csr(const rvsp_csc_matrix_t *A, rvsp_csr_matrix_t *C);
rvsp_status_t rvsp_csc_validate(const rvsp_csc_matrix_t *A);
void rvsp_csc_destroy(rvsp_csc_matrix_t *A);
#ifdef __cplusplus
}
#endif
#endif
