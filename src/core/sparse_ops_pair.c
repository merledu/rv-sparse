/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include "rv_sparse_ops.h"
#include "config.h"
#include "../kernels/level2/rowpair_internal.h"

static const rvsp_spmm_kernel_info_t spmm_kernels[] = {
    {RVSP_SPMM_ALGO_ROWPAIR_F32, "rvv_spmm_rowpair_f32", "rv64gcv", RVSP_DTYPE_FP32, "rvsp_spmm_rowpair_rvv_f32"},
};
size_t rvsp_spmm_kernel_count(void) { return sizeof(spmm_kernels) / sizeof(spmm_kernels[0]); }
const rvsp_spmm_kernel_info_t *rvsp_spmm_kernel_info(size_t index)
{
    return index < rvsp_spmm_kernel_count() ? &spmm_kernels[index] : NULL;
}
int rvsp_spmm_kernel_available(rvsp_spmm_algo_t algorithm)
{
    return algorithm == RVSP_SPMM_ALGO_ROWPAIR_F32 && rvsp_rvv_available();
}

static int extent_fits(int32_t rows, size_t stride, int32_t width)
{
    if (!rows || !width) return 1;
    const size_t max = (size_t)PTRDIFF_MAX / sizeof(float);
    return (size_t)width <= max &&
        (size_t)(rows - 1) <= (max - (size_t)width) / stride;
}

rvsp_status_t rvsp_spmm_csr_rowpair_f32(const rvsp_csr_matrix_t *a,
    const float *b, size_t ldb, int32_t nrhs, float *c, size_t ldc,
    rvsp_backend_t backend)
{
    rvsp_status_t status = rvsp_csr_validate_canonical(a);
    if (status != RVSP_SUCCESS) return status;
    if (a->dtype != RVSP_DTYPE_FP32) return RVSP_ERROR_UNSUPPORTED_DTYPE;
    if (backend != RVSP_BACKEND_SCALAR && backend != RVSP_BACKEND_AUTO &&
        backend != RVSP_BACKEND_RVV_INTRINSICS) return RVSP_ERROR_UNSUPPORTED_BACKEND;
    const int vector = backend != RVSP_BACKEND_SCALAR && rvsp_rvv_available();
    if (backend == RVSP_BACKEND_RVV_INTRINSICS && !vector)
        return RVSP_ERROR_UNSUPPORTED_BACKEND;
    if (nrhs < 0 || ldb < (size_t)nrhs || ldc < (size_t)nrhs)
        return RVSP_ERROR_INVALID_ARGUMENT;
    if (!nrhs) return RVSP_SUCCESS;
    if (!extent_fits(a->cols, ldb, nrhs) || !extent_fits(a->rows, ldc, nrhs))
        return RVSP_ERROR_INDEX_OVERFLOW;
    if ((a->nnz && !b) || (a->rows && !c)) return RVSP_ERROR_NULL_POINTER;
    if (b && b == c) return RVSP_ERROR_INVALID_ARGUMENT;
#if RVSP_HAVE_RVV
    if (vector) {
        rvsp_spmm_rowpair_rvv_f32(a, b, ldb, nrhs, c, ldc);
        return RVSP_SUCCESS;
    }
#endif
    return rvsp_spmm_csr(a, b, ldb, nrhs, c, ldc, RVSP_BACKEND_SCALAR);
}
