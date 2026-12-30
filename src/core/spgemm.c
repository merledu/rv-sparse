/*
 * Copyright (C) 2026 rv-sparse contributors
 *
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * This file is part of rv-sparse.
 *
 * Backend dispatch for the public SpGEMM API.
 */

#include <stdlib.h>

#include "rv_sparse.h"
#include "../kernels/spgemm/legacy/csr_spgemm_kernels.h"
#include "../kernels/spgemm/rvsp_spgemm.h"
#include "alloc.h"

/*
 * fp32 uses the current kernel family. fp64 and int8 remain on the existing
 * kernels until corresponding implementations are available.
 */

/*
 * The one-shot fp32 path uses the descriptor API so structure analysis and
 * numeric execution share one implementation.
 */
static rvsp_status_t spgemm_csr_v2_oneshot(const rvsp_csr_matrix_t *A,
                                           const rvsp_csr_matrix_t *B,
                                           rvsp_csr_matrix_t *C,
                                           rvsp_spgemm_algo_t algo)
{
    if (A->dtype != B->dtype ||
        (A->dtype != RVSP_DTYPE_FP32 && A->dtype != RVSP_DTYPE_FP64))
    {
        return RVSP_ERROR_UNSUPPORTED_DTYPE;
    }

    if (A->cols != B->rows)
    {
        return RVSP_ERROR_INVALID_ARGUMENT;
    }

    /*
     * The kernel assumes canonical CSR, so validate it once before entering
     * the unchecked hot path.
     */
    if (rvsp_csr_validate_canonical(A) != RVSP_SUCCESS ||
        rvsp_csr_validate_canonical(B) != RVSP_SUCCESS)
    {
        return RVSP_ERROR_INVALID_CSR;
    }

    rvsp_spgemm_descr_t descr = NULL;
    rvsp_status_t status = rvsp_spgemm_descr_create(&descr);

    if (status != RVSP_SUCCESS)
    {
        return status;
    }

    status = rvsp_spgemm_set_algo(descr, algo);

    if (status != RVSP_SUCCESS)
    {
        rvsp_spgemm_descr_destroy(descr);
        return status;
    }

    size_t workspace_bytes = 0;
    int32_t c_nnz = 0;

    status = rvsp_spgemm_work_estimation(descr, A, B,
                                         &workspace_bytes, &c_nnz);

    if (status != RVSP_SUCCESS)
    {
        rvsp_spgemm_descr_destroy(descr);
        return status;
    }

    const size_t alloc_nnz = c_nnz > 0 ? (size_t)c_nnz : 1;

    int32_t *c_row_ptr =
        rvsp_alloc_array((size_t)A->rows + 1, sizeof(int32_t));
    int32_t *c_col_idx =
        rvsp_alloc_array(alloc_nnz, sizeof(int32_t));
    void *c_values = rvsp_alloc_array(alloc_nnz, rvsp_dtype_size(A->dtype));
    void *workspace = rvsp_alloc_array(workspace_bytes, 1);

    if (!c_row_ptr || !c_col_idx || !c_values || !workspace)
    {
        free(c_row_ptr);
        free(c_col_idx);
        free(c_values);
        free(workspace);
        rvsp_spgemm_descr_destroy(descr);
        return RVSP_ERROR_ALLOCATION_FAILED;
    }

    /*
     * Compute writes directly into the caller-owned C buffers.
     */
    C->rows = A->rows;
    C->cols = B->cols;
    C->nnz = c_nnz;
    C->row_ptr = c_row_ptr;
    C->col_idx = c_col_idx;
    C->values = c_values;
    C->dtype = A->dtype;
    C->format = RVSP_FORMAT_CSR;
    C->owns_data = 1;

    status = rvsp_spgemm_compute(descr, A, B, C, workspace);

    free(workspace);
    rvsp_spgemm_descr_destroy(descr);

    if (status != RVSP_SUCCESS)
    {
        free(c_row_ptr);
        free(c_col_idx);
        free(c_values);

        C->row_ptr = NULL;
        C->col_idx = NULL;
        C->values = NULL;
        C->nnz = 0;
        C->owns_data = 0;
    }

    return status;
}

rvsp_status_t rvsp_spgemm_csr(const rvsp_csr_matrix_t *A,
                              const rvsp_csr_matrix_t *B,
                              rvsp_csr_matrix_t *C,
                              const rvsp_spgemm_options_t *options)
{
    rvsp_backend_t backend = RVSP_BACKEND_SCALAR;
    rvsp_dtype_t input_dtype = RVSP_DTYPE_FP32;
    rvsp_dtype_t output_dtype = RVSP_DTYPE_FP32;

    if (!A || !B || !C)
    {
        return RVSP_ERROR_NULL_POINTER;
    }

    if (options)
    {
        backend = options->backend;
        input_dtype = options->input_dtype;
        output_dtype = options->output_dtype;
    }

    if (C == A || C == B)
        return RVSP_ERROR_INVALID_ARGUMENT;

    rvsp_status_t status = rvsp_csr_validate_canonical(A);
    if (status != RVSP_SUCCESS)
        return status;
    status = rvsp_csr_validate_canonical(B);
    if (status != RVSP_SUCCESS)
        return status;
    if (A->cols != B->rows)
        return RVSP_ERROR_INVALID_ARGUMENT;
    if (A->dtype != input_dtype || B->dtype != input_dtype ||
        (input_dtype == RVSP_DTYPE_INT8 ? output_dtype != RVSP_DTYPE_INT32
                                     : output_dtype != input_dtype))
        return RVSP_ERROR_UNSUPPORTED_DTYPE;

    if (backend == RVSP_BACKEND_RVV_INTRINSICS) {
        if (!rvsp_rvv_available()) return RVSP_ERROR_UNSUPPORTED_BACKEND;
#if !defined(__riscv_vector)
        /* Mixed-ISA builds isolate the modern FP32 kernels. Legacy INT8/FP64
         * helpers compiled as scalar fallbacks must not be labeled RVV. Raw
         * prototypes remain available for explicitly vector-compiled studies. */
        if (input_dtype != RVSP_DTYPE_FP32) return RVSP_ERROR_UNSUPPORTED_BACKEND;
#endif
    }

    if (backend == RVSP_BACKEND_AUTO &&
        (input_dtype == RVSP_DTYPE_FP32 || input_dtype == RVSP_DTYPE_FP64))
        return spgemm_csr_v2_oneshot(A, B, C, RVSP_SPGEMM_ALGO_AUTO);
    if (backend == RVSP_BACKEND_HASH &&
        (input_dtype == RVSP_DTYPE_FP32 || input_dtype == RVSP_DTYPE_FP64))
        return spgemm_csr_v2_oneshot(A, B, C, input_dtype == RVSP_DTYPE_FP64
            ? RVSP_SPGEMM_ALGO_HASH_F64 : RVSP_SPGEMM_ALGO_HASH);
    if (backend == RVSP_BACKEND_HEAP && input_dtype == RVSP_DTYPE_FP32)
        return spgemm_csr_v2_oneshot(A, B, C, RVSP_SPGEMM_ALGO_HEAP);

    /*
     * The fp32 scalar backends use the same implementation. The unroll option
     * remains an alias for compatibility since unrolling is a compile-time setting.
     */
    if ((backend == RVSP_BACKEND_SCALAR ||
         backend == RVSP_BACKEND_SCALAR_UNROLL4) &&
        input_dtype == RVSP_DTYPE_FP32 &&
        output_dtype == RVSP_DTYPE_FP32)
    {
        return spgemm_csr_v2_oneshot(A, B, C, RVSP_SPGEMM_ALGO_DEFAULT);
    }

    /*
     * Vector dispatch is resolved by the build. The vector implementation is
     * only available when the binary was compiled with the V extension.
     */
    if (backend == RVSP_BACKEND_RVV_INTRINSICS &&
        A->dtype == RVSP_DTYPE_FP32 &&
        B->dtype == RVSP_DTYPE_FP32)
    {
        return spgemm_csr_v2_oneshot(A, B, C, RVSP_SPGEMM_ALGO_RVV);
    }

    /*
     * fp64 and int8 continue to use the existing implementations.
     */
    if (backend == RVSP_BACKEND_SCALAR &&
        input_dtype == RVSP_DTYPE_INT8 &&
        output_dtype == RVSP_DTYPE_INT32)
    {
        return rvsp_spgemm_csr_scalar_i8(A, B, C);
    }

    if (backend == RVSP_BACKEND_SCALAR &&
        input_dtype == RVSP_DTYPE_FP64 &&
        output_dtype == RVSP_DTYPE_FP64)
    {
        return rvsp_spgemm_csr_scalar_f64(A, B, C);
    }

    if (backend == RVSP_BACKEND_RVV_INTRINSICS &&
        A->dtype == RVSP_DTYPE_INT8 &&
        B->dtype == RVSP_DTYPE_INT8)
    {
        if (B->cols > INT32_C(1073741824)) return RVSP_ERROR_UNSUPPORTED_BACKEND;
        /* Preserved legacy RVV INT8 has int32 accumulators. Only expose it
         * when a conservative per-column bound proves additions cannot wrap. */
        for (int32_t r = 0; r < A->rows; ++r)
            if (A->row_ptr[r + 1] - A->row_ptr[r] > INT32_MAX / 16384)
                return RVSP_ERROR_UNSUPPORTED_BACKEND;
        return rvsp_spgemm_csr_rvv_i8_indexed_marked(A, B, C);
    }

    if (backend == RVSP_BACKEND_RVV_INTRINSICS &&
        A->dtype == RVSP_DTYPE_FP64 &&
        B->dtype == RVSP_DTYPE_FP64)
    {
        if (B->cols > INT32_C(536870912)) return RVSP_ERROR_UNSUPPORTED_BACKEND;
        return rvsp_spgemm_csr_rvv_f64_indexed_marked(A, B, C);
    }

    return RVSP_ERROR_UNSUPPORTED_BACKEND;
}
