/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include "rv_sparse_ops.h"
#include "../kernels/level2/ops_internal.h"
#include "config.h"
static rvsp_status_t check(const rvsp_csr_matrix_t *a, rvsp_backend_t backend)
{
    rvsp_status_t status = rvsp_csr_validate_canonical(a);
    if (status != RVSP_SUCCESS) return status;
    if (a->dtype != RVSP_DTYPE_FP32 && a->dtype != RVSP_DTYPE_FP64)
        return RVSP_ERROR_UNSUPPORTED_DTYPE;
    if (backend != RVSP_BACKEND_SCALAR && backend != RVSP_BACKEND_AUTO && backend != RVSP_BACKEND_RVV_INTRINSICS)
        return RVSP_ERROR_UNSUPPORTED_BACKEND;
    if (backend == RVSP_BACKEND_RVV_INTRINSICS && !rvsp_rvv_available())
        return RVSP_ERROR_UNSUPPORTED_BACKEND;
    return RVSP_SUCCESS;
}
rvsp_status_t rvsp_spmv_csr(const rvsp_csr_matrix_t *a, const void *x, void *y,
                           rvsp_backend_t backend)
{
    rvsp_status_t status = check(a, backend);
    if (status != RVSP_SUCCESS) return status;
    if ((a->nnz && !x) || (a->rows && !y)) return RVSP_ERROR_NULL_POINTER;
    if (x && x == y) return RVSP_ERROR_INVALID_ARGUMENT;
#if RVSP_HAVE_RVV
    if (backend != RVSP_BACKEND_SCALAR && rvsp_rvv_available()) {
        if (a->dtype == RVSP_DTYPE_FP32) rvsp_spmv_rvv_f32(a, x, y);
        else rvsp_spmv_rvv_f64(a, x, y);
        return RVSP_SUCCESS;
    }
#endif
    if (a->dtype == RVSP_DTYPE_FP32) rvsp_spmv_scalar_f32(a, x, y);
    else rvsp_spmv_scalar_f64(a, x, y);
    return RVSP_SUCCESS;
}
static int extent_fits(int32_t rows, size_t stride, int32_t width, size_t element)
{
    if (!rows || !width) return 1;
    size_t max = SIZE_MAX / element;
    return (size_t)width <= max && (size_t)(rows - 1) <= (max - (size_t)width) / stride;
}
rvsp_status_t rvsp_spmm_csr(const rvsp_csr_matrix_t *a, const void *b, size_t ldb,
                           int32_t nrhs, void *c, size_t ldc, rvsp_backend_t backend)
{
    rvsp_status_t status = check(a, backend);
    if (status != RVSP_SUCCESS) return status;
    if (nrhs < 0 || ldb < (size_t)nrhs || ldc < (size_t)nrhs) return RVSP_ERROR_INVALID_ARGUMENT;
    if (!nrhs) return RVSP_SUCCESS;
    size_t element = a->dtype == RVSP_DTYPE_FP64 ? sizeof(double) : sizeof(float);
    if (!extent_fits(a->cols, ldb, nrhs, element) || !extent_fits(a->rows, ldc, nrhs, element))
        return RVSP_ERROR_INDEX_OVERFLOW;
    if ((a->nnz && !b) || (a->rows && !c)) return RVSP_ERROR_NULL_POINTER;
    if (b && b == c) return RVSP_ERROR_INVALID_ARGUMENT;
#if RVSP_HAVE_RVV
    if (backend != RVSP_BACKEND_SCALAR && rvsp_rvv_available()) {
        if (a->dtype == RVSP_DTYPE_FP32) rvsp_spmm_rvv_f32(a, b, ldb, nrhs, c, ldc);
        else rvsp_spmm_rvv_f64(a, b, ldb, nrhs, c, ldc);
        return RVSP_SUCCESS;
    }
#endif
    if (a->dtype == RVSP_DTYPE_FP32) rvsp_spmm_scalar_f32(a, b, ldb, nrhs, c, ldc);
    else rvsp_spmm_scalar_f64(a, b, ldb, nrhs, c, ldc);
    return RVSP_SUCCESS;
}
rvsp_status_t rvsp_spmv_bsr_f32(const rvsp_bsr_matrix_t *a, const float *x, float *y)
{
    rvsp_status_t status = rvsp_bsr_validate(a);
    if (status != RVSP_SUCCESS) return status;
    if ((a->nnzb && !x) || (a->rows && !y)) return RVSP_ERROR_NULL_POINTER;
    if (x && x == y) return RVSP_ERROR_INVALID_ARGUMENT;
    if (!a->nnzb) {
        for (int32_t r = 0; r < a->rows; ++r) y[r] = 0;
        return RVSP_SUCCESS;
    }
    size_t block = (size_t)a->block_rows * a->block_cols;
    for (int32_t r = 0; r < a->rows; ++r) {
        float sum = 0;
        for (int32_t b = a->row_ptr[r / a->block_rows]; b < a->row_ptr[r / a->block_rows + 1]; ++b)
            for (int32_t j = 0; j < a->block_cols; ++j) {
                int64_t col = (int64_t)a->col_idx[b] * a->block_cols + j;
                size_t p = (size_t)b * block + (size_t)(r % a->block_rows) * a->block_cols + j;
                if (col < a->cols && (!a->present || ((a->present[p / 8] >> (p % 8)) & 1)))
                    sum += a->values[p] * x[col];
            }
        y[r] = sum;
    }
    return RVSP_SUCCESS;
}
rvsp_status_t rvsp_spmv_sell_f32(const rvsp_sell_matrix_t *a, const float *x, float *y)
{
    rvsp_status_t status = rvsp_sell_validate(a);
    if (status != RVSP_SUCCESS) return status;
    if ((a->nnz && !x) || (a->rows && !y)) return RVSP_ERROR_NULL_POINTER;
    if (x && x == y) return RVSP_ERROR_INVALID_ARGUMENT;
    if (!a->nnz) {
        for (int32_t r = 0; r < a->rows; ++r) y[r] = 0;
        return RVSP_SUCCESS;
    }
    for (int32_t r = 0; r < a->rows; ++r) {
        float sum = 0;
        for (int32_t j = 0; j < a->row_nnz[r]; ++j) {
            size_t p = a->slice_ptr[r / a->slice_height] + (size_t)j * a->slice_height + r % a->slice_height;
            sum += a->values[p] * x[a->col_idx[p]];
        }
        y[a->row_ids[r]] = sum;
    }
    return RVSP_SUCCESS;
}
